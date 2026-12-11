from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageOps
import numpy as np

from .backends import discover_backends
from .config import APP_ROOT
from .pipeline import Cancelled, Job as LegacyJob, pipeline_manager
from .projects import ProjectStore, atomic_json, sha256_file, utc_now


LHM_ROOT = APP_ROOT / "vendor" / "lhm_plusplus"
LHM_SCRIPT = LHM_ROOT / "scripts" / "inference" / "to_gs_ply.py"
LHM_MODEL = LHM_ROOT / "pretrained_models" / "Damo_XR_Lab" / "LHMPP-700M-PixelShuffle"
LHM_PRIORS = LHM_ROOT / "pretrained_models" / "human_model_files"
LHM_DISTRO = os.environ.get("HUMANCREATOR_WSL_DISTRO", "LHM-Ubuntu")
LHM_PYTHON = os.environ.get("HUMANCREATOR_WSL_PYTHON", "/opt/lhmpp/venv/bin/python")
LHM_MODEL_NAME = "LHMPP-700M-PixelShuffle"
LHM_CACHE_ROOT = APP_ROOT / "vendor" / "cache"
LHM_CACHE_PATHS = {
    "TORCH_HOME": LHM_CACHE_ROOT / "torch",
    "HF_HOME": LHM_CACHE_ROOT / "huggingface",
    "HF_HUB_CACHE": LHM_CACHE_ROOT / "huggingface" / "hub",
    "XDG_CACHE_HOME": LHM_CACHE_ROOT / "xdg-flex",
}
LHM_PREPROCESSING_VERSION = "lhmpp-pad-ratio-with-scale-v1"
LHM_PREPROCESSING = {
    "version": LHM_PREPROCESSING_VERSION,
    # PadRatioWithScale uses height / width for this ratio.  The vendor's
    # 840-pixel target height consequently produces a 504 x 840 canvas.
    "target_ratio_height_to_width": 5 / 3,
    "canvas_width": 504,
    "canvas_height": 840,
    "padding": "white_centered",
    "resize": "uniform_fit",
    "exif_orientation": "transpose",
}


class DiagnosticConflict(ValueError):
    """A request would overlap an active reconstruction job for one project."""


def _wsl(path: Path) -> str:
    value = str(path.resolve())
    if len(value) < 3 or value[1:3] != ":\\":
        raise ValueError(f"Expected an absolute Windows drive path, got {value}")
    return f"/mnt/{value[0].lower()}/{value[3:].replace(chr(92), '/')}"


def validate_gaussian_ply(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"valid": False, "path": str(path), "errors": [], "metrics": {}}
    if not path.is_file() or path.stat().st_size == 0:
        result["errors"].append("Gaussian PLY is missing or empty")
        return result
    try:
        with path.open("rb") as handle:
            header_bytes = handle.read(256 * 1024)
        marker = header_bytes.find(b"end_header")
        if marker < 0:
            raise ValueError("PLY end_header marker is missing")
        header = header_bytes[: marker + len(b"end_header")].decode("ascii", errors="strict")
        lines = header.splitlines()
        if not lines or lines[0].strip() != "ply":
            raise ValueError("PLY magic header is missing")
        fmt = next((line.split()[1] for line in lines if line.startswith("format ")), "")
        vertex_props: list[tuple[str, str]] = []
        in_vertex = False
        for line in lines:
            if line.startswith("element "):
                in_vertex = line.startswith("element vertex ")
            elif in_vertex and line.startswith("property list "):
                raise ValueError("List properties in the vertex element are unsupported")
            elif in_vertex and line.startswith("property "):
                _, scalar_type, name = line.split()
                vertex_props.append((name, scalar_type))
        props = {name for name, _ in vertex_props}
        vertex_line = next((line for line in lines if line.startswith("element vertex ")), None)
        vertex_count = int(vertex_line.split()[-1]) if vertex_line else 0
        required = {"x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"}
        color_ok = {"f_dc_0", "f_dc_1", "f_dc_2"}.issubset(props) or {"red", "green", "blue"}.issubset(props)
        missing = sorted(required - props)
        if missing:
            result["errors"].append("Missing 3DGS properties: " + ", ".join(missing))
        if not color_ok:
            result["errors"].append("Missing Gaussian color or spherical-harmonic fields")
        if vertex_count <= 0:
            result["errors"].append("Gaussian count is zero")
        scalar_types = {"char": "i1", "uchar": "u1", "int8": "i1", "uint8": "u1", "short": "i2", "ushort": "u2",
                        "int16": "i2", "uint16": "u2", "int": "i4", "uint": "u4", "int32": "i4", "uint32": "u4",
                        "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}
        if fmt == "binary_little_endian":
            try:
                dtype = np.dtype([(name, "<" + scalar_types[kind]) for name, kind in vertex_props])
            except KeyError as error:
                raise ValueError(f"Unsupported PLY scalar type: {error.args[0]}") from error
            payload_offset = marker + len(b"end_header")
            while payload_offset < path.stat().st_size and header_bytes[payload_offset:payload_offset + 1] in {b"\r", b"\n"}:
                payload_offset += 1
            expected = payload_offset + vertex_count * dtype.itemsize
            if path.stat().st_size < expected:
                raise ValueError(f"Truncated Gaussian payload: expected at least {expected} bytes")
            vertices = np.memmap(path, mode="r", dtype=dtype, offset=payload_offset, shape=(vertex_count,))
            finite_names = [name for name in required | {"f_dc_0", "f_dc_1", "f_dc_2"} if name in props]
            for name in finite_names:
                if not np.isfinite(vertices[name]).all():
                    result["errors"].append(f"Non-finite values in {name}")
        elif fmt == "ascii":
            payload = header_bytes[marker + len(b"end_header"):].strip().splitlines()
            if len(payload) < vertex_count:
                raise ValueError("Truncated ASCII Gaussian payload")
            sample = np.asarray([[float(value) for value in row.split()] for row in payload[:vertex_count]], dtype=np.float64)
            if sample.shape[1] < len(vertex_props) or not np.isfinite(sample).all():
                raise ValueError("Invalid or non-finite ASCII Gaussian payload")
        else:
            raise ValueError(f"Unsupported PLY format: {fmt}")
        result["metrics"] = {"gaussian_count": vertex_count, "size_bytes": path.stat().st_size, "properties": len(props)}
    except (OSError, UnicodeError, ValueError) as error:
        result["errors"].append(str(error))
    result["valid"] = not result["errors"]
    return result


@dataclass
class DiagnosticJob:
    id: str
    project_id: str
    route_id: str
    requested_stage: str
    status: str = "queued"
    stage: str = "queued"
    progress: float = 0.0
    message: str = "Waiting to start"
    error: str | None = None
    started_at: str = field(default_factory=utc_now)
    completed_at: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    process: subprocess.Popen | None = field(default=None, repr=False)
    linux_pid_file: Path | None = field(default=None, repr=False)
    events: list[dict[str, Any]] = field(default_factory=list, repr=False)
    executing_stage: str | None = field(default=None, repr=False)

    def public(self) -> dict[str, Any]:
        return {"id": self.id, "project_id": self.project_id, "route_id": self.route_id, "requested_stage": self.requested_stage,
                "status": self.status, "stage": self.stage, "progress": self.progress, "message": self.message,
                "error": self.error, "started_at": self.started_at, "completed_at": self.completed_at}


class DiagnosticManager:
    LEGACY = ["prepare_images", "estimate_cameras", "estimate_human", "build_texture", "enhance_surface", "rig_character", "validate_rig"]
    # A fixed turntable is produced from the exact saved PLY. It is a viewer
    # fallback, not a second reconstruction or a visual-quality claim.
    LHM = ["lhm_preflight", "lhm_prepare_references", "lhm_reconstruct_gaussian", "lhm_validate_gaussian", "lhm_render_previews", "lhm_ready"]

    def __init__(self, store: ProjectStore):
        self.store = store
        self.jobs: dict[str, DiagnosticJob] = {}
        self.lock = threading.Lock()

    def _state_path(self, project_id: str) -> Path:
        return self.store.path(project_id) / "diagnostics" / "state.json"

    def _load_state(self, project_id: str) -> dict[str, Any]:
        path = self._state_path(project_id)
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
        return {"stages": {}}

    def _save_stage(self, project_id: str, stage: str, payload: dict[str, Any]) -> None:
        state = self._load_state(project_id)
        state.setdefault("stages", {})[stage] = payload
        atomic_json(self._state_path(project_id), state)

    @staticmethod
    def _route_for_stage(stage_id: str) -> str:
        if stage_id in DiagnosticManager.LHM:
            return "lhm_static_gs"
        if stage_id in DiagnosticManager.LEGACY:
            return "legacy_mhr_glb"
        raise ValueError("Unknown route or stage")

    def _active_job(self, project_id: str) -> DiagnosticJob | None:
        return next((job for job in self.jobs.values()
                     if job.project_id == project_id and job.status in {"queued", "running", "cancelling"}), None)

    def _event(self, job: DiagnosticJob, level: str, message: str) -> None:
        job.message = message
        job.events.append({"cursor": len(job.events) + 1, "time": utc_now(), "level": level, "stage": job.stage, "message": message})

    def start(self, project_id: str, route_id: str, stage_id: str) -> dict[str, Any]:
        self.store.load(project_id)
        if route_id not in {"legacy_mhr_glb", "lhm_static_gs"}:
            raise ValueError("Unknown diagnostic route")
        allowed = self.LEGACY if route_id == "legacy_mhr_glb" else self.LHM
        if stage_id not in allowed and stage_id not in {"next", "full"}:
            raise ValueError("Unknown route or stage")
        with self.lock:
            legacy_active = next((j for j in pipeline_manager.jobs.values() if j.project_id == project_id and j.status in {"queued", "running", "cancelling"}), None)
            if legacy_active:
                raise DiagnosticConflict("The legacy pipeline is already active for this project")
            active = self._active_job(project_id)
            if active:
                raise DiagnosticConflict("A diagnostic pipeline is already active for this project")
            job = DiagnosticJob(uuid.uuid4().hex, project_id, route_id, stage_id)
            self.jobs[job.id] = job
        threading.Thread(target=self._run, args=(job,), daemon=True, name=f"diagnostic-{project_id}").start()
        return job.public()

    def retry(self, project_id: str, stage_id: str) -> dict[str, Any]:
        self.store.load(project_id)
        route = self._route_for_stage(stage_id)
        # _run records the new LHM stage as running.  Do not alter persisted
        # state before start() has atomically checked project job exclusion.
        return self.start(project_id, route, stage_id)

    def get(self, job_id: str) -> dict[str, Any]:
        if job_id not in self.jobs:
            raise KeyError(job_id)
        return self.jobs[job_id].public()

    def events(self, job_id: str, after: int = 0) -> dict[str, Any]:
        job = self.jobs.get(job_id)
        if not job:
            raise KeyError(job_id)
        events = [event for event in job.events if event["cursor"] > after]
        return {"events": events, "next_cursor": job.events[-1]["cursor"] if job.events else after, "job": job.public()}

    def cancel(self, job_id: str) -> dict[str, Any]:
        job = self.jobs.get(job_id)
        if not job:
            raise KeyError(job_id)
        if job.status not in {"queued", "running", "cancelling"}:
            raise ValueError("Only an active job can be cancelled")
        job.status = "cancelling"
        job.cancel_event.set()
        self._terminate(job)
        return job.public()

    def _terminate(self, job: DiagnosticJob) -> None:
        pid = None
        if job.linux_pid_file and job.linux_pid_file.is_file():
            try:
                pid = int(job.linux_pid_file.read_text().strip())
            except (OSError, ValueError):
                pass
        owned = False
        try:
            if pid:
                check = subprocess.run(["wsl.exe", "-d", LHM_DISTRO, "--", "sh", "-c", f"tr '\\0' ' ' < /proc/{pid}/cmdline"], capture_output=True, text=True, timeout=5, check=False)
                owned = check.returncode == 0 and any(command in check.stdout for command in ("to_gs_ply.py", "render_lhm_gaussian.py"))
            if owned:
                subprocess.run(["wsl.exe", "-d", LHM_DISTRO, "--", "kill", "-TERM", f"-{pid}"], timeout=5, check=False)
        except (OSError, subprocess.TimeoutExpired):
            # The Windows wrapper is still terminated below; never let a best-effort
            # WSL process-group cleanup turn cancellation into an API failure.
            owned = False
        if job.process and job.process.poll() is None:
            try:
                job.process.terminate()
            except OSError:
                return
            try:
                job.process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                if owned:
                    try:
                        subprocess.run(["wsl.exe", "-d", LHM_DISTRO, "--", "kill", "-KILL", f"-{pid}"], timeout=5, check=False)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                try:
                    job.process.kill()
                except OSError:
                    pass

    def _run(self, job: DiagnosticJob) -> None:
        job.status = "running"
        try:
            stages = self.LHM if job.route_id == "lhm_static_gs" else self.LEGACY
            if job.requested_stage == "full":
                targets = stages
            elif job.requested_stage == "next":
                catalog = self.catalog(job.project_id, ignore_job_id=job.id)["stages"]
                nxt = next((s["id"] for s in catalog if s["route_id"] == job.route_id and s["runnable"]), None)
                if not nxt:
                    raise ValueError("No runnable next stage")
                targets = [nxt]
            else:
                targets = [job.requested_stage]
            for index, stage in enumerate(targets):
                if job.cancel_event.is_set():
                    raise Cancelled("Cancelled before stage start")
                job.stage = stage
                if job.requested_stage not in {"full", "next"}:
                    entry = next(item for item in self.catalog(job.project_id, ignore_job_id=job.id)["stages"] if item["id"] == stage)
                    if not entry["runnable"] and entry["status"] != "complete":
                        raise ValueError(f"Stage prerequisites are not complete: {stage}")
                job.progress = index / max(len(targets), 1)
                job.executing_stage = stage
                if job.route_id == "lhm_static_gs":
                    self._save_stage(job.project_id, stage, {"status": "running", "started_at": utc_now()})
                self._event(job, "info", f"Starting {stage}")
                self._execute(job, stage)
                job.executing_stage = None
                job.progress = (index + 1) / len(targets)
            job.status, job.completed_at = "complete", utc_now()
            self._event(job, "info", "Requested diagnostic work completed")
        except Cancelled as error:
            job.status, job.error, job.completed_at = "cancelled", str(error), utc_now()
            if job.route_id == "lhm_static_gs" and job.executing_stage:
                self._save_stage(job.project_id, job.executing_stage, {"status": "cancelled", "error": str(error), "completed_at": utc_now()})
            self._event(job, "warning", str(error))
        except Exception as error:
            job.status, job.error, job.completed_at = "failed", str(error), utc_now()
            if job.route_id == "lhm_static_gs" and job.executing_stage:
                self._save_stage(job.project_id, job.executing_stage, {"status": "failed", "error": str(error), "completed_at": utc_now()})
            self._event(job, "error", str(error))

    def _execute(self, job: DiagnosticJob, stage: str) -> None:
        if stage.startswith("lhm_"):
            getattr(self, f"_{stage}")(job)
            return
        manifest = self.store.load(job.project_id)
        if stage == "enhance_surface" and manifest.get("surface_mode") not in {"enhanced", "sparse_enhanced"}:
            self._save_stage(job.project_id, stage, {"status": "skipped", "completed_at": utc_now()})
            return
        mapping: dict[str, Callable[[LegacyJob], None]] = {
            "prepare_images": pipeline_manager._prepare, "estimate_cameras": pipeline_manager._estimate_cameras,
            "estimate_human": pipeline_manager._estimate_human, "build_texture": pipeline_manager._build_texture,
            "enhance_surface": pipeline_manager._enhance_surface, "rig_character": pipeline_manager._rig_and_export,
            "validate_rig": pipeline_manager._validate_ready,
        }
        legacy = LegacyJob(job.id, job.project_id, cancel_event=job.cancel_event)
        mapping[stage](legacy)
        current = self.store.load(job.project_id)["stages"].get(stage, {})
        if current.get("status") != "complete":
            raise RuntimeError(f"Legacy stage {stage} did not record completion")

    @staticmethod
    def _fingerprint_outputs(root: Path, outputs: list[dict[str, Any]], *, provenance: dict[str, Any] | None = None) -> str:
        current: list[dict[str, str]] = []
        for output in outputs:
            relative = output.get("path")
            if not isinstance(relative, str):
                raise RuntimeError("Prepared LHM reference metadata is invalid")
            target = (root / relative).resolve()
            if root.resolve() not in target.parents or not target.is_file():
                raise RuntimeError("Prepared LHM references are missing")
            current.append({"path": relative, "sha256": sha256_file(target)})
        return hashlib.sha256(json.dumps({"outputs": current, "provenance": provenance}, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def _lhm_preparation_fingerprint(source_fingerprint: str) -> str:
        return hashlib.sha256(json.dumps({
            "source_fingerprint": source_fingerprint,
            "preprocessing": LHM_PREPROCESSING,
        }, sort_keys=True).encode()).hexdigest()

    def _lhm_sources(self, project_id: str) -> tuple[dict[str, Path], list[dict[str, Any]], list[Path], str]:
        paths = self._lhm_paths(project_id)
        manifest = self.store.load(project_id)
        photos = [photo for photo in manifest.get("photos", [])
                  if photo.get("included", True) and photo.get("kind", "full_body") == "full_body"]
        if not photos:
            raise RuntimeError("No included full-body photographs")
        sources = [paths["root"] / "source_images" / photo["filename"] for photo in photos]
        source_fingerprint = hashlib.sha256(json.dumps(
            [(photo["id"], sha256_file(source)) for photo, source in zip(photos, sources)]
        ).encode()).hexdigest()
        return paths, photos, sources, source_fingerprint

    def _lhm_paths(self, project_id: str) -> dict[str, Path]:
        root = self.store.path(project_id)
        base = root / "reconstruction" / "lhm_static"
        return {"root": root, "refs": root / "processed" / "lhm_references", "base": base,
                "ply": base / "canonical_gaussians.ply", "metadata": base / "canonical_metadata.pt",
                "log": root / "logs" / "lhm-static.log", "preview_log": root / "logs" / "lhm-preview.log",
                "previews": root / "previews" / "saved_model_turntable", "validation": base / "validation.json"}

    @staticmethod
    def _lhm_launch_command(pid_file: Path, args: list[str]) -> str:
        """Start the inference process in an owned session and wait for it.

        ``setsid`` may fork when its caller is already a process-group leader.
        The inner shell therefore writes its own PID (the session/group leader)
        and ``--wait`` keeps the outer WSL process alive until Python exits.
        """
        exports = "; ".join(
            f"export {name}={shlex.quote(_wsl(path))}" for name, path in LHM_CACHE_PATHS.items()
        )
        inner = f"{exports}; echo $$ > {shlex.quote(_wsl(pid_file))}; exec " + " ".join(shlex.quote(arg) for arg in args)
        return "exec setsid --wait sh -c " + shlex.quote(inner)

    def _preflight(self, project_id: str) -> dict[str, Any]:
        manifest = self.store.load(project_id)
        photos = [p for p in manifest.get("photos", []) if p.get("included", True) and p.get("kind", "full_body") == "full_body"]
        checks = {"vendor_script": LHM_SCRIPT.is_file(), "model_checkpoint": LHM_MODEL.is_dir(),
                  "prior_models": LHM_PRIORS.is_dir() and any(LHM_PRIORS.iterdir()), "minimum_photos": len(photos) >= 1}
        try:
            # A stopped WSL2 distribution can take longer than a few seconds to
            # cold-start.  Treating that normal startup cost as a missing Python
            # made the app fail before it reached reconstruction on an otherwise
            # healthy local install.
            probe = subprocess.run(["wsl.exe", "-d", LHM_DISTRO, "--", "test", "-x", LHM_PYTHON], timeout=30, check=False)
            checks["wsl_python"] = probe.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            checks["wsl_python"] = False
        return {"valid": all(checks.values()), "checks": checks, "photo_count": len(photos), "model": str(LHM_MODEL),
                "note": "Preflight never downloads models or starts GPU inference."}

    def _lhm_preflight(self, job: DiagnosticJob) -> None:
        result = self._preflight(job.project_id)
        path = self.store.path(job.project_id) / "diagnostics" / "lhm_preflight.json"
        atomic_json(path, result)
        if not result["valid"]:
            raise RuntimeError("LHM preflight failed: " + ", ".join(k for k, v in result["checks"].items() if not v))
        self._save_stage(job.project_id, job.stage, {"status": "complete", "completed_at": utc_now(), "output": str(path)})

    def _lhm_prepare_references(self, job: DiagnosticJob) -> None:
        paths, photos, sources, source_fingerprint = self._lhm_sources(job.project_id)
        preparation_fingerprint = self._lhm_preparation_fingerprint(source_fingerprint)
        paths["refs"] = paths["refs"] / preparation_fingerprint
        opened = []
        for source in sources:
            if job.cancel_event.is_set():
                raise Cancelled("Cancelled while loading LHM references")
            with Image.open(source) as image:
                opened.append(ImageOps.exif_transpose(image).convert("RGB"))
        paths["refs"].mkdir(parents=True, exist_ok=True)
        outputs = []
        canvas_width = LHM_PREPROCESSING["canvas_width"]
        canvas_height = LHM_PREPROCESSING["canvas_height"]
        for index, (image, source, photo) in enumerate(zip(opened, sources, photos)):
            if job.cancel_event.is_set():
                raise Cancelled("Cancelled while preparing LHM references")
            source_width, source_height = image.size
            scale = min(canvas_width / source_width, canvas_height / source_height)
            resized_width = max(1, round(source_width * scale))
            resized_height = max(1, round(source_height * scale))
            resized = image.resize((resized_width, resized_height), Image.Resampling.LANCZOS)
            offset_x = (canvas_width - resized_width) // 2
            offset_y = (canvas_height - resized_height) // 2
            canvas = Image.new("RGB", (canvas_width, canvas_height), (255, 255, 255))
            canvas.paste(resized, (offset_x, offset_y))
            target = paths["refs"] / f"{index:04d}_{source.stem}.png"
            canvas.save(target)
            outputs.append({
                "path": str(target.relative_to(paths["root"])), "sha256": sha256_file(target),
                "source_photo_id": photo["id"], "source_dimensions": [source_width, source_height],
                "prepared_dimensions": [canvas_width, canvas_height], "resized_dimensions": [resized_width, resized_height],
                "source_to_prepared": [[scale, 0.0, offset_x], [0.0, scale, offset_y], [0.0, 0.0, 1.0]],
                "scale": scale, "offset": [offset_x, offset_y],
                "preprocessing_version": LHM_PREPROCESSING_VERSION,
            })
        provenance = {"source_fingerprint": source_fingerprint, "preprocessing": LHM_PREPROCESSING}
        output_fingerprint = self._fingerprint_outputs(paths["root"], outputs)
        fingerprint = self._fingerprint_outputs(paths["root"], outputs, provenance=provenance)
        self._save_stage(job.project_id, job.stage, {"status": "complete", "completed_at": utc_now(), "fingerprint": fingerprint,
                                                          "source_fingerprint": source_fingerprint, "preparation_fingerprint": preparation_fingerprint,
                                                          "preprocessing": LHM_PREPROCESSING, "refs_dir": str(paths["refs"]),
                                                          "dimensions": [canvas_width, canvas_height], "output_fingerprint": output_fingerprint,
                                                          "outputs": outputs})
        state = self._load_state(job.project_id)
        for downstream in self.LHM[2:]:
            if state.get("stages", {}).get(downstream, {}).get("input_fingerprint") != fingerprint:
                state.setdefault("stages", {})[downstream] = {"status": "pending", "invalidated_at": utc_now()}
        atomic_json(self._state_path(job.project_id), state)

    def _lhm_reconstruct_gaussian(self, job: DiagnosticJob) -> None:
        if not self._preflight(job.project_id)["valid"]:
            raise RuntimeError("LHM preflight is not currently valid")
        paths = self._lhm_paths(job.project_id)
        prepared = self._load_state(job.project_id).get("stages", {}).get("lhm_prepare_references", {})
        if prepared.get("status") != "complete":
            raise RuntimeError("Completed LHM references are required")
        _, _, _, source_fingerprint = self._lhm_sources(job.project_id)
        if prepared.get("source_fingerprint") != source_fingerprint:
            raise RuntimeError("Prepared LHM references are stale for the current source photographs")
        provenance = {"source_fingerprint": source_fingerprint, "preprocessing": LHM_PREPROCESSING}
        if (prepared.get("preprocessing") != LHM_PREPROCESSING
                or prepared.get("preparation_fingerprint") != self._lhm_preparation_fingerprint(source_fingerprint)
                or prepared.get("output_fingerprint") != self._fingerprint_outputs(paths["root"], prepared.get("outputs", []))
                or prepared.get("fingerprint") != self._fingerprint_outputs(paths["root"], prepared.get("outputs", []), provenance=provenance)):
            raise RuntimeError("Prepared LHM reference files are stale or missing")
        paths["refs"] = Path(prepared.get("refs_dir", ""))
        refs = sorted(paths["refs"].glob("*.png")) if paths["refs"].is_dir() else []
        if not refs:
            raise RuntimeError("Prepared LHM references are missing")
        paths["base"].mkdir(parents=True, exist_ok=True)
        paths["log"].parent.mkdir(parents=True, exist_ok=True)
        for cache_path in LHM_CACHE_PATHS.values():
            cache_path.mkdir(parents=True, exist_ok=True)
        pid_file = paths["base"] / f"job-{job.id}.pid"
        pid_file.unlink(missing_ok=True)
        job.linux_pid_file = pid_file
        args = [LHM_PYTHON, "scripts/inference/to_gs_ply.py", "--model_name", LHM_MODEL_NAME,
                "--model_path", _wsl(LHM_MODEL), "--images_dir", _wsl(paths["refs"]), "--ref_view", str(min(len(refs), 8)),
                "--output", _wsl(paths["ply"]), "--work_dir", _wsl(paths["base"] / "work"), "--metadata_output", _wsl(paths["metadata"])]
        shell_command = self._lhm_launch_command(pid_file, args)
        env = os.environ.copy()
        env["LHM_LOW_VRAM"] = "1"
        try:
            with paths["log"].open("a", encoding="utf-8") as log:
                job.process = subprocess.Popen(["wsl.exe", "-d", LHM_DISTRO, "--cd", _wsl(LHM_ROOT), "--", "bash", "-lc", shell_command],
                                               stdout=log, stderr=subprocess.STDOUT, cwd=str(APP_ROOT), env=env)
                while job.process.poll() is None:
                    if job.cancel_event.wait(0.5):
                        self._terminate(job)
                        raise Cancelled("Cancelled during static LHM reconstruction")
            if job.process.returncode:
                tail = "\n".join(paths["log"].read_text(encoding="utf-8", errors="replace").splitlines()[-40:])
                raise RuntimeError(f"Static LHM reconstruction failed ({job.process.returncode})\n{tail}")
            if not paths["ply"].is_file():
                raise RuntimeError("LHM process exited successfully but produced no PLY")
            self._save_stage(job.project_id, job.stage, {"status": "complete", "completed_at": utc_now(), "input_fingerprint": prepared.get("fingerprint"), "output": str(paths["ply"]),
                                                              "sha256": sha256_file(paths["ply"]), "log": str(paths["log"])})
        finally:
            job.linux_pid_file = None
            pid_file.unlink(missing_ok=True)

    def _lhm_validate_gaussian(self, job: DiagnosticJob) -> None:
        paths = self._lhm_paths(job.project_id)
        state = self._load_state(job.project_id).get("stages", {})
        reconstructed = state.get("lhm_reconstruct_gaussian", {})
        if reconstructed.get("status") != "complete" or reconstructed.get("input_fingerprint") != state.get("lhm_prepare_references", {}).get("fingerprint"):
            raise RuntimeError("Gaussian output is stale for the current prepared references")
        if reconstructed.get("sha256") != sha256_file(paths["ply"]):
            raise RuntimeError("Gaussian output changed after reconstruction")
        result = validate_gaussian_ply(paths["ply"])
        atomic_json(paths["validation"], result)
        if not result["valid"]:
            raise RuntimeError("Gaussian validation failed: " + "; ".join(result["errors"]))
        self._save_stage(job.project_id, job.stage, {"status": "complete", "completed_at": utc_now(), "input_fingerprint": sha256_file(paths["ply"]), "output": str(paths["validation"]), "metrics": result["metrics"]})

    def _lhm_render_previews(self, job: DiagnosticJob) -> None:
        """Render an inspectable eight-angle turntable of the saved PLY."""
        paths = self._lhm_paths(job.project_id)
        artifact_hash = sha256_file(paths["ply"])
        validated = self._load_state(job.project_id).get("stages", {}).get("lhm_validate_gaussian", {})
        if validated.get("status") != "complete" or validated.get("input_fingerprint") != artifact_hash:
            raise RuntimeError("A current validated Gaussian PLY is required before rendering previews")
        renderer = APP_ROOT / "tools" / "render_lhm_gaussian.py"
        if not renderer.is_file() or not paths["metadata"].is_file():
            raise RuntimeError("The local saved-model preview renderer or canonical metadata is missing")
        paths["previews"].mkdir(parents=True, exist_ok=True)
        expected = ("front.png", "front_left_45.png", "left.png", "rear_left_45.png", "rear.png", "rear_right_45.png", "right.png", "front_right_45.png")
        for item in paths["previews"].glob("*.png"):
            item.unlink(missing_ok=True)
        args = [LHM_PYTHON, _wsl(renderer), "--input", _wsl(paths["ply"]), "--metadata", _wsl(paths["metadata"]),
                "--output", _wsl(paths["previews"]), "--size", "512", "--skip-face"]
        pid_file = paths["base"] / f"preview-{job.id}.pid"
        pid_file.unlink(missing_ok=True)
        job.linux_pid_file = pid_file
        try:
            with paths["preview_log"].open("a", encoding="utf-8") as log:
                job.process = subprocess.Popen(["wsl.exe", "-d", LHM_DISTRO, "--cd", _wsl(LHM_ROOT), "--", "bash", "-lc", self._lhm_launch_command(pid_file, args)],
                                               stdout=log, stderr=subprocess.STDOUT, cwd=str(APP_ROOT), env=os.environ.copy())
                while job.process.poll() is None:
                    if job.cancel_event.wait(0.5):
                        self._terminate(job)
                        raise Cancelled("Cancelled while rendering saved-model previews")
            if job.process.returncode:
                tail = "\n".join(paths["preview_log"].read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
                raise RuntimeError(f"Saved-model preview rendering failed ({job.process.returncode})\n{tail}")
        finally:
            job.process = None
            job.linux_pid_file = None
            pid_file.unlink(missing_ok=True)
        missing = [name for name in expected if not (paths["previews"] / name).is_file()]
        if missing:
            raise RuntimeError("Saved-model preview renderer did not produce: " + ", ".join(missing))
        outputs = [{"path": str((paths["previews"] / name).relative_to(paths["root"])), "sha256": sha256_file(paths["previews"] / name)} for name in expected]
        self._save_stage(job.project_id, job.stage, {"status": "complete", "completed_at": utc_now(), "input_fingerprint": artifact_hash,
                                                      "output": str(paths["previews"]), "outputs": outputs})

    def _lhm_ready(self, job: DiagnosticJob) -> None:
        paths = self._lhm_paths(job.project_id)
        validation = validate_gaussian_ply(paths["ply"])
        if not validation["valid"]:
            raise RuntimeError("A validated canonical Gaussian PLY is required")
        validated = self._load_state(job.project_id).get("stages", {}).get("lhm_validate_gaussian", {})
        if validated.get("status") != "complete" or validated.get("input_fingerprint") != sha256_file(paths["ply"]):
            raise RuntimeError("Gaussian validation is stale for the current PLY")
        previews = self._load_state(job.project_id).get("stages", {}).get("lhm_render_previews", {})
        if previews.get("status") != "complete" or previews.get("input_fingerprint") != sha256_file(paths["ply"]):
            raise RuntimeError("Saved-model previews are stale for the current PLY")
        self._save_stage(job.project_id, job.stage, {"status": "complete", "completed_at": utc_now(), "artifact": str(paths["ply"]),
                                                          "quality_notice": "Structural 3DGS validation passed; reconstruction likeness and quality are not certified."})

    @staticmethod
    def _gaussian_artifact_status(paths: dict[str, Path], state: dict[str, dict[str, Any]]) -> str:
        """Return provenance status without revalidating a potentially large PLY on every catalog refresh."""
        ply = paths["ply"]
        if not ply.is_file() or ply.stat().st_size == 0:
            return "missing"
        reconstructed = state.get("lhm_reconstruct_gaussian", {})
        validated = state.get("lhm_validate_gaussian", {})
        if reconstructed.get("status") == "failed" or validated.get("status") == "failed":
            return "invalid"
        current_hash = sha256_file(ply)
        reconstruction_current = (
            reconstructed.get("status") == "complete"
            and reconstructed.get("sha256") == current_hash
        )
        validation_current = (
            validated.get("status") == "complete"
            and validated.get("input_fingerprint") == current_hash
        )
        return "valid" if reconstruction_current and validation_current else "stale"

    def catalog(self, project_id: str, *, ignore_job_id: str | None = None) -> dict[str, Any]:
        manifest = self.store.load(project_id)
        state = self._load_state(project_id).get("stages", {})
        paths = self._lhm_paths(project_id)
        lhm_deps = {stage: self.LHM[:index] for index, stage in enumerate(self.LHM)}
        active_job = self._active_job(project_id)
        if active_job and active_job.id == ignore_job_id:
            active_job = None
        stages = []
        for route_id, ids in (("legacy_mhr_glb", self.LEGACY), ("lhm_static_gs", self.LHM)):
            for index, stage_id in enumerate(ids):
                if route_id == "legacy_mhr_glb":
                    raw = manifest.get("stages", {}).get(stage_id, {})
                    status = raw.get("status", "pending")
                    deps = ids[:index]
                    if stage_id == "enhance_surface" and manifest.get("surface_mode") == "baseline": status = "skipped"
                else:
                    raw = state.get(stage_id, {})
                    status = raw.get("status", "pending")
                    deps = lhm_deps[stage_id]
                if active_job and active_job.stage == stage_id:
                    status = active_job.status
                prereqs = [{"id": dep, "status": (state.get(dep, {}) if route_id == "lhm_static_gs" else ({"status": "skipped"} if dep == "enhance_surface" and manifest.get("surface_mode") == "baseline" else manifest.get("stages", {}).get(dep, {}))).get("status", "pending")} for dep in deps]
                runnable = not active_job and status not in {"running", "complete"} and all(p["status"] in {"complete", "skipped"} for p in prereqs)
                stages.append({"id": stage_id, "route_id": route_id, "label": stage_id.replace("_", " ").title(), "status": status,
                               "kind": "reconstruction" if stage_id == "lhm_reconstruct_gaussian" else "validation" if "validate" in stage_id else "process",
                               "description": "Canonical static photo-to-3D Gaussian reconstruction; no motion video." if stage_id == "lhm_reconstruct_gaussian" else
                                              "Fits MHR and records geometry/refinement/cleanup aliases as one real operation." if stage_id == "estimate_human" else "",
                               "prerequisites": prereqs, "inputs": [], "expected_outputs": [], "observed_outputs": [],
                               "runnable": runnable, "retryable": not active_job and status in {"failed", "cancelled", "complete"},
                               "cancellable": bool(active_job and active_job.stage == stage_id), "error": raw.get("error")})
        artifacts = []
        gaussian_status = self._gaussian_artifact_status(paths, state)
        for artifact_id, stage_id, label, kind, path in (
            ("lhm_ply", "lhm_reconstruct_gaussian", "Canonical Gaussian PLY", "gaussian_ply", paths["ply"]),
            ("lhm_validation", "lhm_validate_gaussian", "Gaussian validation", "json", paths["validation"]),
            ("lhm_log", "lhm_reconstruct_gaussian", "LHM reconstruction log", "log", paths["log"]),
        ):
            validation_status = (
                gaussian_status if artifact_id == "lhm_ply" else
                ("missing" if not path.is_file() else "valid" if gaussian_status == "valid" else gaussian_status) if artifact_id == "lhm_validation" else
                "not_applicable"
            )
            artifacts.append({"id": artifact_id, "stage_id": stage_id, "label": label, "kind": kind,
                              "path": str(path), "exists": path.is_file(), "size_bytes": path.stat().st_size if path.is_file() else None,
                              "validation_status": validation_status,
                              "url": f"/api/diagnostics/projects/{project_id}/artifacts/{artifact_id}"})
        active = active_job.public() if active_job else None
        return {"project": {"id": manifest["id"], "name": manifest["name"], "photos": manifest.get("photos", [])}, "selected_route_id": "lhm_static_gs",
                "routes": [{"id": "lhm_static_gs", "label": "Static LHM Gaussian", "status": "available", "experimental": True},
                           {"id": "legacy_mhr_glb", "label": "Legacy MHR rigged GLB", "status": "available", "experimental": False}],
                "stages": stages, "artifacts": artifacts, "active_job": active, "backends": discover_backends(), "errors": []}


diagnostic_manager = DiagnosticManager(ProjectStore())
