from __future__ import annotations

import hashlib
import importlib
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .analysis import analyze_project
from .config import APP_ROOT
from .diagnostics import DiagnosticConflict, DiagnosticManager, validate_gaussian_ply
from .head_integration import validate_topology_preserving_candidate
from .pipeline import pipeline_manager
from .projects import ProjectStore, atomic_json, utc_now


ACTIVE_STATUSES = {"queued", "running", "cancelling"}
FINAL_STATUSES = {"complete", "failed", "cancelled", "interrupted"}

GAG_ROOT = APP_ROOT / "vendor" / "gagavatar"
GAG_REQUIRED_ASSETS = (
    GAG_ROOT / "assets" / "GAGAvatar.pt",
    GAG_ROOT / "assets" / "FLAME_with_eye.pt",
    GAG_ROOT / "gagavatar" / "libs" / "GAGAvatar_track" / "assets" / "emica" / "EMICA-CVT_flame2020_notexture.pt",
)

# Stable beginner-facing copy. Internal subprocess output is never used as a
# phase label.
STAGE_LABELS = {
    "queued": "Waiting to start",
    "analyzing_photos": "Checking your photos",
    "checking_photos": "Checking photo readiness",
    "preparing_reconstruction": "Preparing reconstruction",
    "lhm_preflight": "Checking the reconstruction tools",
    "lhm_prepare_references": "Preparing body references",
    "lhm_reconstruct_gaussian": "Building body, clothing, and hair",
    "lhm_validate_gaussian": "Checking the reconstructed avatar",
    "lhm_render_previews": "Rendering your saved model for review",
    "lhm_ready": "Finalizing the LHM++ avatar",
    "refining_face": "Checking face detail",
    "complete": "Complete",
    "failed": "Needs attention",
    "cancelled": "Cancelled",
    "interrupted": "Interrupted safely",
}
ANALYSIS_STAGES = ("analyzing_photos",)
RECONSTRUCTION_STAGES = (
    "checking_photos", "lhm_preflight", "lhm_prepare_references",
    "lhm_reconstruct_gaussian", "lhm_validate_gaussian", "lhm_render_previews", "lhm_ready", "refining_face",
)
DIAGNOSTIC_PROGRESS: dict[str, tuple[float, str]] = {
    "queued": (0.08, "determinate"),
    "lhm_preflight": (0.12, "determinate"),
    "lhm_prepare_references": (0.24, "determinate"),
    "lhm_reconstruct_gaussian": (0.55, "indeterminate"),
    "lhm_validate_gaussian": (0.86, "determinate"),
    "lhm_render_previews": (0.92, "indeterminate"),
    "lhm_ready": (0.96, "determinate"),
}


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        result = datetime.fromisoformat(value)
        return result if result.tzinfo else result.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def _contained_path(root: Path, value: Any) -> Path:
    candidate = Path(str(value))
    candidate = candidate if candidate.is_absolute() else root / candidate
    resolved, resolved_root = candidate.resolve(), root.resolve()
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise ValueError("artifact is outside the project")
    return resolved


def _saved_lhm_preview_paths(paths: Mapping[str, Any]) -> list[Path]:
    directory = paths.get("previews")
    return sorted(directory.glob("*.png")) if isinstance(directory, Path) and directory.is_dir() else []


def validate_lhm_output(project_root: Path, artifact: Path, preview_paths: Any = None) -> dict[str, Any]:
    """Describe one saved LHM PLY without claiming that it looks good.

    The Gaussian validator establishes only PLY/3DGS structural integrity.  It
    deliberately does not turn a successful parse into a likeness or visual
    quality claim, since this path does not render or score the artifact.
    """
    root = project_root.resolve()
    target = _contained_path(root, artifact)
    parsed = validate_gaussian_ply(target)
    metrics = parsed.get("metrics", {}) if isinstance(parsed.get("metrics"), dict) else {}
    digest: str | None = None
    size_bytes: int | None = None
    if target.is_file():
        try:
            size_bytes = target.stat().st_size
            hasher = hashlib.sha256()
            with target.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    hasher.update(chunk)
            digest = hasher.hexdigest()
        except OSError as error:
            parsed.setdefault("errors", []).append(f"Could not read artifact: {error}")
            parsed["valid"] = False

    saved_previews: list[str] = []
    if isinstance(preview_paths, (list, tuple)):
        for value in preview_paths:
            try:
                preview = _contained_path(root, value)
            except ValueError:
                continue
            if preview.is_file():
                # API paths are platform-independent even when the desktop
                # application is running on Windows.
                saved_previews.append(preview.relative_to(root).as_posix())

    return {
        "artifact": {
            "path": str(target.relative_to(root)),
            "sha256": digest,
            "size_bytes": size_bytes,
            "gaussian_count": metrics.get("gaussian_count"),
            "ply_property_count": metrics.get("properties"),
        },
        "structural_integrity": {
            "status": "passed" if parsed.get("valid") else "failed",
            "errors": list(parsed.get("errors", [])),
            "checked": ["file", "PLY header", "required 3DGS fields", "payload"],
        },
        "visual_quality": {
            "status": "unverified",
            "reason": "No visual-quality metric was computed for this saved artifact.",
            "preview_paths": saved_previews,
        },
    }


def validate_hybrid_descriptor(project_root: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Verify the accepted semantic LHM++/GAG scene without changing architecture."""
    descriptor_path = project_root / "reconstruction" / "head_integration" / "current_unified_scene.json"
    if not descriptor_path.is_file():
        return None, "No validated semantic GAGAvatar scene exists for this project yet."
    try:
        descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
        if descriptor.get("format") != "humancreator_current_unified_scene_v1":
            raise ValueError("unsupported descriptor format")
        if descriptor.get("one_frozen_3d_scene") is not True:
            raise ValueError("descriptor does not identify one frozen scene")
        if descriptor.get("per_view_geometry") is not False or descriptor.get("per_view_alignment") is not False:
            raise ValueError("descriptor permits per-view geometry or alignment")
        if "LHM" not in str(descriptor.get("body_backend", "")):
            raise ValueError("descriptor has no LHM++ body backend")
        if "GAGAvatar" not in str(descriptor.get("head_backend", "")):
            raise ValueError("descriptor has no GAGAvatar head backend")
        scene = _contained_path(project_root, descriptor.get("scene", ""))
        metadata_path = _contained_path(project_root, descriptor.get("metadata", ""))
        if not scene.is_file() or not scene.stat().st_size:
            raise ValueError("scene is missing")
        if not metadata_path.is_file() or not metadata_path.stat().st_size:
            raise ValueError("metadata is missing")
        expected_hash = descriptor.get("scene_sha256")
        if not isinstance(expected_hash, str) or len(expected_hash) != 64:
            raise ValueError("scene hash is missing")
        if hashlib.sha256(scene.read_bytes()).hexdigest() != expected_hash:
            raise ValueError("scene hash does not match")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not str(metadata.get("format", "")).startswith("humancreator_unified_lhm_gag_"):
            raise ValueError("metadata is not an LHM++/GAGAvatar unified-scene record")
        if metadata.get("scene_sha256") not in {None, expected_hash}:
            raise ValueError("metadata and descriptor scene hashes differ")
        if metadata.get("one_scene_pass") is not True:
            raise ValueError("metadata does not certify a single scene pass")
        if metadata.get("per_view_alignment") is not False or metadata.get("per_view_mask") is not False:
            raise ValueError("metadata contains a per-view composition path")
        root = project_root.resolve()
        return {
            "representation": "structured_lhm_gag_scene",
            "label": "LHM++ avatar with GAGAvatar face",
            "descriptor_path": str(descriptor_path.resolve().relative_to(root)),
            "scene_path": str(scene.relative_to(root)),
            "metadata_path": str(metadata_path.relative_to(root)),
            "viewer_url": descriptor.get("viewer") if isinstance(descriptor.get("viewer"), str) else None,
            "body_backend": descriptor.get("body_backend"),
            "head_backend": descriptor.get("head_backend"),
            "is_glb": False,
            "validation": "descriptor_and_hash_verified",
        }, None
    except (OSError, json.JSONDecodeError, ValueError) as error:
        return None, f"The existing GAGAvatar hybrid could not be verified ({error})."


def _usable_face_closeups(manifest: Mapping[str, Any], project_root: Path) -> list[dict[str, Any]]:
    """Select analyzed close-ups; soft stylized images remain advisory, not blocked."""
    usable: list[dict[str, Any]] = []
    for photo in manifest.get("photos", []):
        if not photo.get("included", True) or photo.get("kind") != "face_detail":
            continue
        source = project_root / "source_images" / str(photo.get("filename", ""))
        analysis = photo.get("analysis")
        if not source.is_file() or not isinstance(analysis, dict):
            continue
        width, height = analysis.get("width"), analysis.get("height")
        if not isinstance(width, (int, float)) or not isinstance(height, (int, float)) or min(width, height) < 512:
            continue
        codes = {item.get("code") for item in analysis.get("warnings", []) if isinstance(item, dict)}
        if codes.intersection({"no_person", "multiple_people"}):
            continue
        usable.append(dict(photo))
    return usable


def _gag_assets_available() -> bool:
    return (GAG_ROOT / "gagavatar").is_dir() and all(path.is_file() and path.stat().st_size for path in GAG_REQUIRED_ASSETS)


def _discover_runtime_supervisor() -> Any | None:
    try:
        module = importlib.import_module("human_creator.runtime_supervisor")
    except (ImportError, ModuleNotFoundError):
        return None
    for name in ("runtime_supervisor", "supervisor", "get_runtime_supervisor"):
        candidate = getattr(module, name, None)
        try:
            candidate = candidate() if name == "get_runtime_supervisor" and callable(candidate) else candidate
        except Exception:
            continue
        if candidate is not None:
            return candidate
    return None


def _normalise_gpu(snapshot: Any) -> dict[str, Any] | None:
    """Accept only app-owned telemetry; never relabel global nvidia-smi use."""
    if not isinstance(snapshot, dict):
        return None
    gpu = snapshot.get("app_gpu") or snapshot.get("gpu")
    if isinstance(gpu, dict):
        scope = str(gpu.get("scope", ""))
        if scope and scope not in {"app", "app_process", "app_processes", "app_owned_processes", "owned_processes"}:
            return None
        processes = gpu.get("processes", [])
        return {
            "name": gpu.get("name"), "used_mib": gpu.get("used_mib"), "total_mib": gpu.get("total_mib"),
            "owned_used_mib": gpu.get("owned_used_mib", gpu.get("used_mib")),
            "processes": [{"pid": p.get("pid"), "name": p.get("name"), "used_mib": p.get("used_mib")}
                          for p in processes if isinstance(p, dict)],
        }
    owned = [p for p in snapshot.get("processes", [])
             if isinstance(p, dict) and p.get("gpu") and p.get("alive") is not False]
    if not owned:
        return None
    return {
        "name": str(owned[0].get("gpu")), "used_mib": None, "total_mib": None, "owned_used_mib": None,
        "processes": [{"pid": p.get("pid"), "name": p.get("name"), "used_mib": p.get("used_mib")} for p in owned],
    }


def normalise_public_job(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Add the shared beginner contract to legacy and diagnostic job records."""
    payload = dict(raw)
    stage, status = str(payload.get("stage") or "queued"), str(payload.get("status") or "queued")
    progress = payload.get("overall_progress", payload.get("progress"))
    stage_progress = payload.get("stage_progress")
    try:
        progress = None if progress is None else max(0.0, min(1.0, float(progress)))
    except (TypeError, ValueError):
        progress = None
    try:
        stage_progress = None if stage_progress is None else max(0.0, min(1.0, float(stage_progress)))
    except (TypeError, ValueError):
        stage_progress = None
    payload.update({
        "stage": stage,
        "stage_label": payload.get("stage_label") or STAGE_LABELS.get(stage, stage.replace("_", " ").title()),
        "stage_index": int(payload.get("stage_index") or 0), "stage_count": int(payload.get("stage_count") or 0),
        "stage_progress": stage_progress, "overall_progress": progress,
        "progress_kind": payload.get("progress_kind") or ("determinate" if progress is not None else "indeterminate"),
        "message": str(payload.get("message") or STAGE_LABELS.get(stage, "Working")),
        "elapsed_seconds": float(payload.get("elapsed_seconds") or 0.0),
        "eta_seconds": payload.get("eta_seconds"), "eta_confidence": payload.get("eta_confidence"),
        "gpu": payload.get("gpu") if isinstance(payload.get("gpu"), dict) else None,
        "error": payload.get("error"), "recoverable": bool(payload.get("recoverable", status != "complete")),
        "next_action": payload.get("next_action"),
    })
    return payload


@dataclass
class QuickJob:
    id: str
    project_id: str
    kind: str
    mode: str | None = None
    status: str = "queued"
    stage: str = "queued"
    stage_progress: float | None = 0.0
    overall_progress: float | None = 0.0
    progress_kind: str = "determinate"
    message: str = "Waiting to start"
    started_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)
    completed_at: str | None = None
    eta_seconds: float | None = None
    eta_confidence: str | None = None
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    result: dict[str, Any] | None = None
    recoverable: bool = True
    next_action: dict[str, str] | None = None
    delegated_job_id: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def _stages(self) -> tuple[str, ...]:
        return ANALYSIS_STAGES if self.kind == "analysis" else RECONSTRUCTION_STAGES

    def public(self, gpu: dict[str, Any] | None = None) -> dict[str, Any]:
        started = _parse_time(self.started_at)
        end = _parse_time(self.completed_at) or datetime.now(timezone.utc)
        elapsed = max(0.0, (end - started).total_seconds()) if started else 0.0
        stages = self._stages()
        stage_index = stages.index(self.stage) + 1 if self.stage in stages else len(stages) if self.stage == "complete" else 0
        return {
            "id": self.id, "project_id": self.project_id, "kind": self.kind, "mode": self.mode,
            "status": self.status, "stage": self.stage, "stage_label": STAGE_LABELS.get(self.stage, "Working"),
            "stage_index": stage_index, "stage_count": len(stages), "stage_progress": self.stage_progress,
            "overall_progress": self.overall_progress, "progress_kind": self.progress_kind, "message": self.message,
            "started_at": self.started_at, "updated_at": self.updated_at, "completed_at": self.completed_at,
            "elapsed_seconds": round(elapsed, 1), "eta_seconds": self.eta_seconds,
            "eta_confidence": self.eta_confidence, "gpu": gpu, "error": self.error,
            "warnings": list(self.warnings), "result": self.result, "recoverable": self.recoverable,
            "next_action": self.next_action, "events_url": f"/api/jobs/{self.id}/events",
        }

    def persisted(self) -> dict[str, Any]:
        return {key: value for key, value in self.__dict__.items() if key != "cancel_event"}


class QuickPipelineManager:
    def __init__(self, store: ProjectStore, diagnostics: DiagnosticManager, runtime_supervisor: Any | None = None):
        self.store, self.diagnostics, self.runtime_supervisor = store, diagnostics, runtime_supervisor
        self.jobs: dict[str, QuickJob] = {}
        self.lock = threading.RLock()
        self._loaded_projects: set[str] = set()

    def _runtime(self) -> Any | None:
        if self.runtime_supervisor is None:
            self.runtime_supervisor = _discover_runtime_supervisor()
        return self.runtime_supervisor

    def _gpu(self) -> dict[str, Any] | None:
        runtime = self._runtime()
        if runtime is None:
            return None
        for name in ("gpu_snapshot", "status", "runtime_status", "get_status"):
            function = getattr(runtime, name, None)
            if callable(function):
                try:
                    result = _normalise_gpu(function())
                    if result is not None:
                        return result
                except Exception:
                    pass
        return None

    def _jobs_root(self, project_id: str) -> Path:
        return self.store.path(project_id) / "jobs"

    def _job_path(self, job: QuickJob) -> Path:
        return self._jobs_root(job.project_id) / f"{job.id}.json"

    def _events_path(self, job: QuickJob) -> Path:
        return self._jobs_root(job.project_id) / f"{job.id}.events.jsonl"

    def _persist(self, job: QuickJob) -> None:
        job.updated_at = utc_now()
        atomic_json(self._job_path(job), job.persisted())

    def _event(self, job: QuickJob, level: str, message: str) -> None:
        path = self._events_path(job)
        path.parent.mkdir(parents=True, exist_ok=True)
        cursor = 1
        if path.is_file():
            try:
                with path.open("r", encoding="utf-8") as existing:
                    cursor = sum(1 for _ in existing) + 1
            except OSError:
                pass
        event = {"cursor": cursor, "time": utc_now(), "level": level, "stage": job.stage, "message": message}
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self._persist(job)

    def _load_project_jobs(self, project_id: str) -> None:
        if project_id in self._loaded_projects:
            return
        self.store.load(project_id)
        root = self._jobs_root(project_id)
        root.mkdir(parents=True, exist_ok=True)
        for path in sorted(root.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if raw.get("project_id") != project_id or raw.get("status") not in ACTIVE_STATUSES | FINAL_STATUSES:
                    continue
                job = QuickJob(**{k: raw[k] for k in QuickJob.__dataclass_fields__ if k in raw and k != "cancel_event"})
                self.jobs[job.id] = job
                if job.status in ACTIVE_STATUSES:
                    previous = job.status
                    job.status, job.stage, job.completed_at = "interrupted", "interrupted", utc_now()
                    job.stage_progress = job.overall_progress = None
                    job.progress_kind, job.eta_seconds, job.eta_confidence = "indeterminate", None, None
                    job.error = f"The app stopped while this job was {previous}; completion was not assumed."
                    job.message = "The previous run was interrupted. Validated stage caches were preserved."
                    job.recoverable = True
                    job.next_action = {"id": "retry", "label": "Retry reconstruction" if job.kind == "reconstruction" else "Retry photo analysis"}
                    self._event(job, "warning", job.message)
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                continue
        self._loaded_projects.add(project_id)

    def _active(self, project_id: str) -> QuickJob | None:
        self._load_project_jobs(project_id)
        return next((j for j in self.jobs.values() if j.project_id == project_id and j.status in ACTIVE_STATUSES), None)

    def start_analysis(self, project_id: str) -> dict[str, Any]:
        manifest = self.store.load(project_id)
        if not manifest.get("photos"):
            raise ValueError("Add at least one photo before analysis.")
        return self._start(project_id, "analysis", None)

    def start_reconstruction(self, project_id: str, mode: str = "best_visual") -> dict[str, Any]:
        if mode != "best_visual":
            raise ValueError("Only the best_visual reconstruction mode is supported.")
        manifest = self.store.load(project_id)
        if manifest.get("stages", {}).get("analyze_photos", {}).get("status") != "complete":
            raise ValueError("Analyze the photographs before reconstruction.")
        if str(manifest.get("quality", {}).get("label", "")).lower() == "insufficient":
            raise ValueError("The photo set is insufficient. Add distinct full-body views and analyze again.")
        if not any(p.get("included", True) and p.get("kind", "full_body") == "full_body" for p in manifest.get("photos", [])):
            raise ValueError("Enable at least one full-body photograph before reconstruction.")
        return self._start(project_id, "reconstruction", mode)

    def _start(self, project_id: str, kind: str, mode: str | None) -> dict[str, Any]:
        with self.diagnostics.lock:
            if self.diagnostics._active_job(project_id):
                raise DiagnosticConflict("Another reconstruction job is already active for this project.")
            legacy = next((j for j in pipeline_manager.jobs.values()
                           if j.project_id == project_id and j.status in ACTIVE_STATUSES), None)
            if legacy:
                raise DiagnosticConflict("The legacy reconstruction is already active for this project.")
            with self.lock:
                active = self._active(project_id)
                if active:
                    return active.public(self._gpu())
                job = QuickJob(uuid.uuid4().hex, project_id, kind, mode=mode)
                self.jobs[job.id] = job
                self._persist(job)
                self._event(job, "info", "Job accepted")
        threading.Thread(target=self._run, args=(job,), daemon=True, name=f"quick-{kind}-{project_id}").start()
        return job.public(self._gpu())

    def _set_stage(self, job: QuickJob, stage: str, overall: float | None, kind: str,
                   message: str, stage_progress: float | None = 0.0) -> None:
        job.stage = stage if stage in STAGE_LABELS else "preparing_reconstruction"
        job.stage_progress, job.overall_progress, job.progress_kind = stage_progress, overall, kind
        job.eta_seconds = job.eta_confidence = None
        job.message = message
        self._event(job, "info", message)

    def _run(self, job: QuickJob) -> None:
        job.status = "running"
        self._persist(job)
        runtime, work_id = self._runtime(), None
        if runtime is not None and callable(getattr(runtime, "begin_work", None)):
            try:
                work_id = runtime.begin_work("Photo analysis" if job.kind == "analysis" else "Best visual reconstruction", gpu="cuda")
            except Exception:
                pass
        try:
            if job.kind == "analysis":
                self._set_stage(job, "analyzing_photos", None, "indeterminate", "Checking photo quality and coverage", None)
                if job.cancel_event.is_set():
                    raise RuntimeError("cancelled")
                manifest = analyze_project(self.store, job.project_id, deep=True)
                job.result = {"quality": manifest.get("quality")}
            else:
                self._run_reconstruction(job)
            if job.cancel_event.is_set():
                raise RuntimeError("cancelled")
            job.status, job.stage, job.completed_at = "complete", "complete", utc_now()
            job.stage_progress = job.overall_progress = 1.0
            job.progress_kind, job.eta_seconds, job.eta_confidence = "determinate", None, None
            job.message = "Photo analysis is complete." if job.kind == "analysis" else "Your reconstructed avatar is ready to review."
            job.recoverable = False
            if job.kind == "analysis":
                job.next_action = {"id": "start_reconstruction", "label": "Create best visual avatar"}
            elif job.result and job.result.get("representation") == "lhm_gaussian_avatar":
                job.next_action = {"id": "add_face_detail", "label": "Add a clear face close-up"}
            else:
                job.next_action = {"id": "review_result", "label": "Review result"}
            self._event(job, "info", job.message)
        except Exception as error:
            cancelled = job.cancel_event.is_set() or str(error) == "cancelled"
            final_status, final_stage = ("cancelled" if cancelled else "failed"), ("cancelled" if cancelled else "failed")
            # Keep the job active until the final event and JSON writes have
            # completed.  Publishing ``cancelled`` first let callers tear
            # down a project while this worker still owned its job files.
            job.status, job.stage, job.completed_at = "cancelling", final_stage, utc_now()
            job.stage_progress = job.overall_progress = None
            job.progress_kind, job.eta_seconds, job.eta_confidence = "indeterminate", None, None
            job.error = "Cancelled by user." if cancelled else str(error)
            job.message = "Cancelled safely; validated stage caches were preserved." if cancelled else f"The job stopped: {error}"
            job.recoverable = True
            job.next_action = {"id": "retry", "label": "Retry reconstruction" if job.kind == "reconstruction" else "Retry photo analysis"}
            self._event(job, "warning" if cancelled else "error", job.message)
            job.status = final_status
            self._persist(job)
        finally:
            if work_id is not None and runtime is not None and callable(getattr(runtime, "finish_work", None)):
                try:
                    runtime.finish_work(work_id)
                except Exception:
                    pass

    def _run_reconstruction(self, job: QuickJob) -> None:
        self._set_stage(job, "checking_photos", 0.04, "determinate", "Checking the analyzed photo set")
        manifest = self.store.load(job.project_id)
        if not any(p.get("included", True) and p.get("kind", "full_body") == "full_body" for p in manifest.get("photos", [])):
            raise RuntimeError("No enabled full-body photograph is available.")
        if job.cancel_event.is_set():
            raise RuntimeError("cancelled")
        job.stage_progress = 1.0
        self._persist(job)
        delegated = self.diagnostics.start(job.project_id, "lhm_static_gs", "full")
        job.delegated_job_id = delegated["id"]
        self._persist(job)
        while True:
            if job.cancel_event.is_set():
                try:
                    self.diagnostics.cancel(job.delegated_job_id)
                except (KeyError, ValueError):
                    pass
                raise RuntimeError("cancelled")
            delegated = self.diagnostics.get(job.delegated_job_id)
            stage = str(delegated.get("stage", "queued"))
            overall, progress_kind = DIAGNOSTIC_PROGRESS.get(stage, (0.08, "indeterminate"))
            if stage != job.stage:
                self._set_stage(job, stage, overall, progress_kind,
                                str(delegated.get("message") or STAGE_LABELS.get(stage, "Working")),
                                None if progress_kind == "indeterminate" else 0.0)
            if delegated["status"] not in ACTIVE_STATUSES:
                break
            job.overall_progress, job.progress_kind = overall, progress_kind
            job.message = str(delegated.get("message") or job.message)
            self._persist(job)
            job.cancel_event.wait(0.2)
        if delegated["status"] != "complete":
            raise RuntimeError(delegated.get("error") or f"LHM++ reconstruction ended with {delegated['status']}")
        self._set_stage(job, "refining_face", 0.96, "determinate", "Checking whether face refinement can be applied")
        job.result = self._select_visual_result(job)
        job.stage_progress = 1.0
        self._persist(job)

    def _select_visual_result(self, job: QuickJob) -> dict[str, Any]:
        root, manifest = self.store.path(job.project_id), self.store.load(job.project_id)
        closeups, assets_available = _usable_face_closeups(manifest, root), _gag_assets_available()
        refined = validate_topology_preserving_candidate(root)
        if refined.valid and refined.descriptor:
            descriptor = refined.descriptor
            artifact = _contained_path(root, descriptor["artifact"])
            output_validation = validate_lhm_output(root, artifact, descriptor.get("preview_paths"))
            if output_validation["structural_integrity"]["status"] != "passed":
                raise RuntimeError("The accepted refined LHM++ artifact is structurally invalid")
            return {
                "mode": job.mode or "best_visual", "format": "gaussian_ply",
                "viewer_url": f"/api/projects/{job.project_id}/lhm-viewer",
                "artifact_url": f"/api/projects/{job.project_id}/lhm-artifact",
                "fallback": False, "warnings": [],
                "representation": "topology_preserving_lhm_gag_avatar",
                "label": "LHM++ avatar with topology-preserving GAGAvatar identity refinement",
                "artifact_path": str(artifact.relative_to(root)),
                "validation_path": descriptor["validation_report"],
                "is_glb": False, "validation": "structural_3dgs_and_topology_validation_passed",
                **output_validation,
                "face_refinement": {"status": "applied", "method": descriptor["assembly"],
                                    "usable_closeups": len(closeups), "assets_available": assets_available},
            }
        # The prior LHM/GAG renderer is a view-dependent composite, not a
        # validated unified model. Keep it available to developer diagnostics,
        # but never present it as the beginner pipeline's generated artifact.
        if not closeups:
            warning = "No analyzed face-detail photo of at least 512 px is enabled."
        elif not assets_available:
            warning = "The required local GAGAvatar runtime assets are unavailable."
        else:
            warning = "GAGAvatar face integration is still experimental and was not baked into this single 3D model."
        paths = self.diagnostics._lhm_paths(job.project_id)
        validation = self.diagnostics._gaussian_artifact_status(paths, self.diagnostics._load_state(job.project_id).get("stages", {}))
        if validation != "valid":
            raise RuntimeError("LHM++ completed but its Gaussian artifact is not currently validated")
        output_validation = validate_lhm_output(root, paths["ply"], _saved_lhm_preview_paths(paths))
        if output_validation["structural_integrity"]["status"] != "passed":
            raise RuntimeError("LHM++ completed but its saved Gaussian artifact is structurally invalid")
        recommendation = ("The face close-up is saved, but automated single-model face baking is not yet available."
                          if closeups else
                          "Add a clear, well-lit front face close-up (512 px or larger), analyze it, then retry for face refinement.")
        fallback = (warning or "GAGAvatar refinement is unavailable.") + " The validated LHM++ avatar was kept as the honest single-model result. " + recommendation
        job.warnings.append(fallback)
        self._event(job, "warning", fallback)
        return {
            "mode": job.mode or "best_visual", "format": "gaussian_ply",
            "viewer_url": f"/api/projects/{job.project_id}/lhm-viewer",
            "artifact_url": f"/api/projects/{job.project_id}/lhm-artifact",
            "fallback": True, "warnings": [fallback],
            "representation": "lhm_gaussian_avatar", "label": "LHM++ body, clothing, hair, and baseline face",
            "artifact_path": str(paths["ply"].relative_to(root)), "validation_path": str(paths["validation"].relative_to(root)),
            "is_glb": False, "validation": "structural_3dgs_validation_passed",
            **output_validation,
            "face_refinement": {"status": "not_applied", "usable_closeups": len(closeups),
                                "assets_available": assets_available, "reason": warning},
            "recommendation": recommendation,
        }

    def get(self, job_id: str) -> dict[str, Any]:
        job = self.jobs.get(job_id)
        if not job:
            for manifest in self.store.list():
                self._load_project_jobs(manifest["id"])
                if job_id in self.jobs:
                    break
            job = self.jobs.get(job_id)
        if not job:
            raise KeyError(job_id)
        return job.public(self._gpu())

    def active(self, project_id: str) -> dict[str, Any] | None:
        with self.lock:
            job = self._active(project_id)
            return job.public(self._gpu()) if job else None

    def cancel(self, job_id: str) -> dict[str, Any]:
        job = self.jobs.get(job_id)
        if not job:
            self.get(job_id)
            job = self.jobs[job_id]
        if job.status not in ACTIVE_STATUSES:
            raise ValueError("Only an active job can be cancelled")
        job.status = "cancelling"
        job.cancel_event.set()
        self._event(job, "warning", "Cancellation requested")
        if job.delegated_job_id:
            try:
                self.diagnostics.cancel(job.delegated_job_id)
            except (KeyError, ValueError):
                pass
        return job.public(self._gpu())

    def shutdown_all(self, timeout: float = 12.0) -> None:
        """Cancel only work owned by this manager and briefly await cleanup."""
        with self.lock:
            active = [item for item in self.jobs.values() if item.status in ACTIVE_STATUSES]
        for item in active:
            try:
                self.cancel(item.id)
            except (KeyError, ValueError):
                pass
        deadline = time.monotonic() + max(0.0, timeout)
        while time.monotonic() < deadline:
            with self.lock:
                if not any(item.status in ACTIVE_STATUSES for item in active):
                    return
            time.sleep(0.1)

    def events(self, job_id: str, after: int = 0) -> dict[str, Any]:
        job = self.jobs.get(job_id)
        if not job:
            self.get(job_id)
            job = self.jobs[job_id]
        events: list[dict[str, Any]] = []
        path = self._events_path(job)
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    event = json.loads(line)
                    if int(event.get("cursor", 0)) > after:
                        events.append(event)
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
        return {"events": events, "next_cursor": events[-1]["cursor"] if events else after, "job": job.public(self._gpu())}
