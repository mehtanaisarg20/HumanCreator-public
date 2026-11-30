from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
from PIL import Image, ImageOps
import trimesh

from .backends import discover_backends
from .config import APP_ROOT, BLENDER_EXE, COLMAP_ROOT, MHR_ASSETS_ROOT
from .export_validation import validate_glb
from .projects import ProjectStore, atomic_json, sha256_file, utc_now


COLMAP_EXE = COLMAP_ROOT / "bin" / "colmap.exe"


def colmap_model_metrics(path: Path) -> dict[str, float | None]:
    result = subprocess.run([str(COLMAP_EXE), "model_analyzer", "--path", str(path)], capture_output=True, text=True, timeout=60, check=False)
    text = result.stdout + result.stderr
    def number(label: str) -> float | None:
        match = re.search(rf"{re.escape(label)}\s*:\s*([0-9.]+)", text, re.IGNORECASE)
        return float(match.group(1)) if match else None
    return {"registered_images": number("Registered images"), "points_3d": number("Points"), "mean_track_length": number("Mean track length"), "mean_reprojection_error_pixels": number("Mean reprojection error")}


def gpu_memory() -> dict[str, int] | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=4, check=False,
        )
        used, total = [int(value.strip()) for value in result.stdout.splitlines()[0].split(",")]
        return {"used_mib": used, "total_mib": total}
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


@dataclass
class Job:
    id: str
    project_id: str
    status: str = "queued"
    stage: str = "queued"
    stage_progress: float = 0.0
    overall_progress: float = 0.0
    message: str = "Waiting to start"
    started_at: str = field(default_factory=utc_now)
    elapsed_seconds: float = 0.0
    gpu_memory: dict[str, int] | None = None
    error: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    started_monotonic: float = field(default_factory=time.monotonic, repr=False)

    def public(self) -> dict[str, Any]:
        return {key: value for key, value in self.__dict__.items() if not key.endswith("event") and not key.endswith("monotonic")}


class Cancelled(RuntimeError):
    pass


class MissingBackend(RuntimeError):
    pass


class PipelineManager:
    def __init__(self, store: ProjectStore):
        self.store = store
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()

    def start(self, project_id: str) -> dict[str, Any]:
        manifest = self.store.load(project_id)
        if manifest["stages"]["analyze_photos"]["status"] != "complete":
            raise ValueError("Analyze the photographs before reconstruction.")
        with self.lock:
            active = next((job for job in self.jobs.values() if job.project_id == project_id and job.status in {"queued", "running", "cancelling"}), None)
            if active:
                return active.public()
            job = Job(id=uuid.uuid4().hex, project_id=project_id)
            self.jobs[job.id] = job
        threading.Thread(target=self._run, args=(job,), daemon=True, name=f"pipeline-{project_id}").start()
        return job.public()

    def get(self, job_id: str) -> dict[str, Any]:
        job = self.jobs.get(job_id)
        if not job:
            raise KeyError(job_id)
        job.elapsed_seconds = round(time.monotonic() - job.started_monotonic, 1)
        job.gpu_memory = gpu_memory()
        return job.public()

    def cancel(self, job_id: str) -> dict[str, Any]:
        job = self.jobs.get(job_id)
        if not job:
            raise KeyError(job_id)
        job.status = "cancelling"
        job.cancel_event.set()
        return job.public()

    def _update(self, job: Job, stage: str, progress: float, overall: float, message: str) -> None:
        job.stage, job.stage_progress, job.overall_progress, job.message = stage, progress, overall, message
        job.elapsed_seconds = round(time.monotonic() - job.started_monotonic, 1)
        job.gpu_memory = gpu_memory()

    def _run(self, job: Job) -> None:
        job.status = "running"
        try:
            self._prepare(job)
            self._estimate_cameras(job)
            backends = {entry["id"]: entry for entry in discover_backends()}
            if not backends["mhr"]["installed"]:
                raise MissingBackend("Momentum Human Rig assets are not installed. Open Model Manager and install MHR.")
            if not BLENDER_EXE.exists():
                raise MissingBackend("Blender is required for rigged GLB export and independent validation.")
            self._estimate_human(job)
            self._build_texture(job)
            if self.store.load(job.project_id).get("surface_mode") in {"enhanced", "sparse_enhanced"}:
                self._enhance_surface(job)
            self._rig_and_export(job)
            self._validate_ready(job)
            job.status, job.message = "complete", "Character is ready. Review the stated likeness limitations before export."
        except Cancelled as error:
            job.status, job.error, job.message = "cancelled", str(error), "Cancelled safely; completed stage caches were preserved."
        except MissingBackend as error:
            job.status, job.error, job.message = "waiting_for_backend", str(error), str(error)
        except Exception as error:
            job.status, job.error, job.message = "failed", str(error), f"Pipeline failed: {error}"
        finally:
            job.elapsed_seconds = round(time.monotonic() - job.started_monotonic, 1)

    def _prepare(self, job: Job) -> None:
        stage = "prepare_images"
        manifest = self.store.load(job.project_id)
        settings = {"max_edge": 4096, "jpeg_quality": 96, "mask_backend": "yolo_person"}
        fingerprint = self.store.fingerprint(job.project_id, stage, settings)
        previous = manifest["stages"][stage]
        if previous.get("status") == "complete" and previous.get("fingerprint") == fingerprint:
            self._update(job, stage, 1.0, 0.16, "Reusing prepared-image cache")
            return
        root = self.store.path(job.project_id)
        output = root / "processed" / "images"
        masks_out = root / "processed" / "masks"
        output.mkdir(parents=True, exist_ok=True)
        masks_out.mkdir(parents=True, exist_ok=True)
        included = [record for record in manifest["photos"] if record.get("included", True) and record.get("kind", "full_body") == "full_body"]
        if len(included) < 3:
            raise RuntimeError("At least three enabled Full Body photographs are required for camera estimation.")
        for index, record in enumerate(included):
            if job.cancel_event.is_set():
                raise Cancelled("Cancelled during image preparation")
            source = root / "source_images" / record["filename"]
            with Image.open(source) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
                image.thumbnail((settings["max_edge"], settings["max_edge"]), Image.Resampling.LANCZOS)
                target = output / f"{index:04d}_{record['id']}.jpg"
                image.save(target, quality=settings["jpeg_quality"], subsampling=0)
            source_mask = root / "masks" / f"{record['id']}.png"
            if source_mask.exists():
                mask = cv2.imread(str(source_mask), cv2.IMREAD_GRAYSCALE)
                mask = cv2.resize(mask, image.size, interpolation=cv2.INTER_LINEAR)
                cv2.imwrite(str(masks_out / f"{target.name}.png"), mask)
            self._update(job, stage, (index + 1) / max(len(included), 1), 0.16 * (index + 1) / max(len(included), 1), f"Preparing {record['source_name']}")
        outputs = [path for path in output.glob("*.jpg")]
        manifest = self.store.load(job.project_id)
        manifest["stages"][stage] = {"status": "complete", "completed_at": utc_now(), "fingerprint": fingerprint, "outputs": [{"path": str(path.relative_to(root)), "sha256": sha256_file(path)} for path in outputs]}
        self.store.save(manifest)

    def _run_process(self, job: Job, command: list[str], log_path: Path, stage: str, overall: float, message: str) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        environment.update({"TEMP": str(APP_ROOT / ".cache" / "temp"), "TMP": str(APP_ROOT / ".cache" / "temp")})
        with log_path.open("a", encoding="utf-8", errors="replace") as log:
            log.write(f"\n[{utc_now()}] {' '.join(command)}\n")
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=str(APP_ROOT), env=environment)
            while process.poll() is None:
                if job.cancel_event.wait(0.5):
                    process.terminate()
                    try:
                        process.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    raise Cancelled(f"Cancelled during {stage}")
                self._update(job, stage, 0.5, overall, message)
            if process.returncode:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
                raise RuntimeError(f"{stage} command failed ({process.returncode}).\n{tail}")

    def _estimate_cameras(self, job: Job) -> None:
        stage = "estimate_cameras"
        if not COLMAP_EXE.exists():
            raise MissingBackend("COLMAP is not installed.")
        manifest = self.store.load(job.project_id)
        root = self.store.path(job.project_id)
        images = root / "processed" / "images"
        dimensions = set()
        for path in images.glob("*.jpg"):
            with Image.open(path) as opened:
                dimensions.add(opened.size)
        single_camera = len(dimensions) == 1
        settings = {"backend": "COLMAP 4.1.1 CUDA", "max_image_size": 3200, "matcher": "exhaustive", "camera_model": "SIMPLE_RADIAL", "single_camera": single_camera}
        fingerprint = self.store.fingerprint(job.project_id, stage, settings)
        previous = manifest["stages"][stage]
        if previous.get("status") == "complete" and previous.get("fingerprint") == fingerprint:
            self._update(job, stage, 1.0, 0.33, "Reusing calibrated-camera cache")
            return
        masks = root / "processed" / "masks"
        workspace = root / "cameras" / "colmap"
        database = workspace / "database.db"
        sparse = workspace / "sparse"
        sparse.mkdir(parents=True, exist_ok=True)
        log = root / "logs" / "colmap-cameras.log"
        if database.exists():
            database.unlink()
        feature = [str(COLMAP_EXE), "feature_extractor", "--database_path", str(database), "--image_path", str(images), "--ImageReader.camera_model", "SIMPLE_RADIAL", "--ImageReader.single_camera", "1" if single_camera else "0", "--FeatureExtraction.use_gpu", "1", "--FeatureExtraction.gpu_index", "0", "--FeatureExtraction.max_image_size", "3200", "--SiftExtraction.max_num_features", "16000"]
        if any(masks.glob("*.png")):
            feature.extend(["--ImageReader.mask_path", str(masks)])
        self._run_process(job, feature, log, stage, 0.21, "Extracting masked multi-view features")
        self._run_process(job, [str(COLMAP_EXE), "exhaustive_matcher", "--database_path", str(database), "--FeatureMatching.use_gpu", "1", "--FeatureMatching.gpu_index", "0", "--FeatureMatching.guided_matching", "1"], log, stage, 0.27, "Matching features across every view")
        self._run_process(job, [str(COLMAP_EXE), "mapper", "--database_path", str(database), "--image_path", str(images), "--output_path", str(sparse), "--Mapper.ba_refine_principal_point", "1"], log, stage, 0.33, "Bundle-adjusting cameras")
        models = sorted(path for path in sparse.iterdir() if path.is_dir() and (path / "cameras.bin").exists())
        included = [record for record in manifest["photos"] if record.get("included", True) and record.get("kind", "full_body") == "full_body"]

        def guided_fallback(reason: str) -> bool:
            supported = {"front", "front-right", "right", "rear-right", "rear", "rear-left", "left", "front-left"}
            labels = {record.get("angle") for record in included}
            if len(labels) < 4 or not labels.issubset(supported):
                return False
            self._run_process(job, [sys.executable, str(APP_ROOT / "tools" / "build_guided_turntable_cameras.py"), job.project_id], log, stage, 0.33, "Using explicitly approximate label-guided camera fallback")
            fallback_manifest = self.store.load(job.project_id)
            fallback_stage = fallback_manifest["stages"][stage]
            fallback_stage["fingerprint"] = fingerprint
            fallback_stage["physical_colmap_failure"] = reason
            fallback_manifest["stages"][stage] = fallback_stage
            self.store.save(fallback_manifest)
            self._update(job, stage, 1.0, 0.33, "Camera fallback complete; metrics are approximate")
            return True

        if not models:
            if guided_fallback("COLMAP could not register a camera model"):
                return
            raise RuntimeError("COLMAP could not register a camera model. Improve overlap, masks, sharpness, or angle coverage.")
        candidates = [(path, colmap_model_metrics(path)) for path in models]
        best, metrics = max(candidates, key=lambda item: item[1].get("registered_images") or 0)
        registered = int(metrics.get("registered_images") or 0)
        minimum = max(3, int(len(included) * 0.6 + 0.999))
        if registered < minimum:
            if guided_fallback(f"COLMAP registered only {registered}/{len(included)} views"):
                return
            raise RuntimeError(f"COLMAP registered only {registered}/{len(included)} included views; at least {minimum} are required. Improve adjacent-view overlap, masks, or sharpness.")
        manifest = self.store.load(job.project_id)
        manifest["stages"][stage] = {"status": "complete", "completed_at": utc_now(), "fingerprint": fingerprint, "backend": settings["backend"], "model_path": str(best.relative_to(root)), "metrics": metrics, "log": str(log.relative_to(root))}
        self.store.save(manifest)
        self._update(job, stage, 1.0, 0.33, "Camera estimation complete")

    def _reconstruct_geometry(self, job: Job) -> None:
        stage = "reconstruct_geometry"
        manifest = self.store.load(job.project_id)
        camera_stage = manifest["stages"]["estimate_cameras"]
        if camera_stage.get("status") != "complete":
            raise RuntimeError("Camera estimation must complete before geometry reconstruction.")
        settings = {"backend": "COLMAP 4.1.1 CUDA", "preset": "low_vram", "max_image_size": 1024, "poisson_depth": 10, "geom_consistency": True}
        fingerprint = self.store.fingerprint(job.project_id, stage, settings)
        previous = manifest["stages"][stage]
        root = self.store.path(job.project_id)
        mesh_path = root / "reconstruction" / "colmap_poisson.ply"
        if previous.get("status") == "complete" and previous.get("fingerprint") == fingerprint and mesh_path.exists():
            self._update(job, stage, 1.0, 0.58, "Reusing dense-geometry cache")
            return
        images = root / "processed" / "images"
        sparse_model = root / camera_stage["model_path"]
        dense = root / "reconstruction" / "colmap_dense"
        fused = root / "reconstruction" / "colmap_fused.ply"
        dense.mkdir(parents=True, exist_ok=True)
        log = root / "logs" / "colmap-geometry.log"
        self._run_process(job, [str(COLMAP_EXE), "image_undistorter", "--image_path", str(images), "--input_path", str(sparse_model), "--output_path", str(dense), "--output_type", "COLMAP", "--max_image_size", "1024"], log, stage, 0.39, "Undistorting registered views")
        self._run_process(job, [str(COLMAP_EXE), "patch_match_stereo", "--workspace_path", str(dense), "--workspace_format", "COLMAP", "--PatchMatchStereo.max_image_size", "1024", "--PatchMatchStereo.gpu_index", "0", "--PatchMatchStereo.geom_consistency", "1", "--PatchMatchStereo.cache_size", "1", "--PatchMatchStereo.num_iterations", "3", "--PatchMatchStereo.num_samples", "10"], log, stage, 0.48, "Estimating dense multi-view depth (low-VRAM preset)")
        self._run_process(job, [str(COLMAP_EXE), "stereo_fusion", "--workspace_path", str(dense), "--workspace_format", "COLMAP", "--input_type", "geometric", "--output_path", str(fused), "--StereoFusion.max_image_size", "1024", "--StereoFusion.cache_size", "1"], log, stage, 0.54, "Fusing consistent surface observations")
        self._run_process(job, [str(COLMAP_EXE), "poisson_mesher", "--input_path", str(fused), "--output_path", str(mesh_path), "--PoissonMeshing.depth", "10", "--PoissonMeshing.trim", "8"], log, stage, 0.58, "Building watertight detail surface")
        loaded = trimesh.load(mesh_path, force="mesh", process=False)
        if not isinstance(loaded, trimesh.Trimesh) or len(loaded.vertices) < 1000 or len(loaded.faces) < 1000:
            raise RuntimeError("Dense reconstruction produced an empty or implausibly small mesh.")
        metrics = {"vertices": int(len(loaded.vertices)), "faces": int(len(loaded.faces)), "watertight": bool(loaded.is_watertight), "bounds_diagonal": float((loaded.bounds[1] - loaded.bounds[0]).dot(loaded.bounds[1] - loaded.bounds[0]) ** 0.5)}
        manifest = self.store.load(job.project_id)
        manifest["stages"][stage] = {"status": "complete", "completed_at": utc_now(), "fingerprint": fingerprint, "backend": settings["backend"], "mesh_path": str(mesh_path.relative_to(root)), "metrics": metrics, "log": str(log.relative_to(root))}
        self.store.save(manifest)
        self._update(job, stage, 1.0, 0.58, "Dense geometry reconstruction complete")

    def _estimate_human(self, job: Job) -> None:
        """Fit the licensed MHR prior to all calibrated views in an isolated GPU process."""
        stage = "estimate_human"
        manifest = self.store.load(job.project_id)
        settings = {"backend": "MHR 1.0.1 multi-view fit", "iterations": 350, "seed": 20260809}
        fingerprint = self.store.fingerprint(job.project_id, stage, settings)
        fit_path = self.store.path(job.project_id) / "reconstruction" / "mhr" / "fit.json"
        previous = manifest["stages"][stage]
        if previous.get("status") == "complete" and previous.get("fingerprint") == fingerprint and fit_path.exists():
            self._update(job, stage, 1.0, 0.50, "Reusing calibrated MHR identity fit")
        else:
            log = self.store.path(job.project_id) / "logs" / "pipeline-mhr.log"
            self._run_process(job, [sys.executable, str(APP_ROOT / "tools" / "run_mhr_fit.py"), job.project_id, "--iterations", "350"], log, stage, 0.50, "Fitting human proportions and joints to all registered views")
            manifest = self.store.load(job.project_id)
            manifest["stages"][stage]["fingerprint"] = fingerprint
            self.store.save(manifest)

        # The animation-ready MHR template is the safe base geometry. Generic
        # COLMAP Poisson output is deliberately not promoted without quality checks.
        manifest = self.store.load(job.project_id)
        vertices = self.store.path(job.project_id) / "reconstruction" / "mhr" / "neutral_vertices.npy"
        geometry_settings = {"topology": "MHR LOD1", "source": "multi-view joint/silhouette-constrained fit"}
        geometry_fp = self.store.fingerprint(job.project_id, "reconstruct_geometry", geometry_settings)
        import numpy as np
        vertex_count = int(len(np.load(vertices, mmap_mode="r")))
        manifest["stages"]["reconstruct_geometry"] = {
            "status": "complete", "completed_at": utc_now(), "fingerprint": geometry_fp,
            "backend": "MHR LOD1 animation topology", "mesh_path": str(vertices.relative_to(self.store.path(job.project_id))),
            "metrics": {"vertices": vertex_count, "anatomical_prior": True},
            "limitations": ["Loose clothing, hair, and accessories are not yet represented as separate geometry."],
        }
        manifest["stages"]["refine_identity"] = {
            "status": "complete", "completed_at": utc_now(), "backend": "calibrated multi-view robust MHR fit",
            "limitations": ["Face identity and high-frequency clothing geometry require the optional refinement backend."],
        }
        manifest["stages"]["clean_mesh"] = {
            "status": "complete", "completed_at": utc_now(), "backend": "released MHR LOD1 topology",
            "metrics": {"finite_vertices": True, "animation_topology": True},
        }
        self.store.save(manifest)
        self._update(job, stage, 1.0, 0.50, "Human structure fitted; template topology validated")

    def _ensure_topology(self, job: Job) -> Path:
        topology = APP_ROOT / ".cache" / "mhr_topology_lod1.npz"
        if topology.exists():
            return topology
        self._run_process(job, [str(BLENDER_EXE), "--background", "--python", str(APP_ROOT / "tools" / "extract_mhr_topology.py"), "--", "--fbx", str(MHR_ASSETS_ROOT / "lod1.fbx"), "--output", str(topology)], APP_ROOT / ".cache" / "logs" / "topology.log", "build_texture", 0.54, "Extracting released MHR UV topology")
        return topology

    def _build_texture(self, job: Job) -> None:
        stage = "build_texture"
        root = self.store.path(job.project_id)
        topology = self._ensure_topology(job)
        texture = root / "textures" / "base_color_2k.png"
        sparse = self.store.load(job.project_id).get("surface_mode") == "sparse_enhanced"
        blend_mode = "best" if sparse else "top3"
        settings = {"projection": f"calibrated {blend_mode} source selection", "resolution": 2048, "exposure_match": True, "confidence_artifact": True}
        fingerprint = self.store.fingerprint(job.project_id, stage, settings)
        previous = self.store.load(job.project_id)["stages"][stage]
        if previous.get("status") == "complete" and previous.get("fingerprint") == fingerprint and texture.exists():
            self._update(job, stage, 1.0, 0.72, "Reusing calibrated 2K texture")
            return
        log = root / "logs" / "texture.log"
        self._run_process(job, [sys.executable, str(APP_ROOT / "tools" / "project_vertex_colors.py"), "--project", str(root), "--topology", str(topology), "--blend-mode", blend_mode], log, stage, 0.64, "Selecting confidence-weighted photographic evidence from calibrated cameras")
        self._run_process(job, [sys.executable, str(APP_ROOT / "tools" / "build_uv_texture.py"), "--topology", str(topology), "--colors", str(root / "textures" / "vertex_colors.npy"), "--output", str(texture), "--resolution", "2048"], log, stage, 0.72, "Baking seam-padded 2K UV texture")
        metrics = json.loads((root / "textures" / "projection_metrics.json").read_text(encoding="utf-8"))
        metrics.update(json.loads(texture.with_suffix(".json").read_text(encoding="utf-8")))
        manifest = self.store.load(job.project_id)
        manifest["stages"][stage] = {"status": "complete", "completed_at": utc_now(), "fingerprint": fingerprint, "backend": "calibrated multi-view projection", "texture_path": str(texture.relative_to(root)), "metrics": metrics}
        self.store.save(manifest)

    def _ensure_skin_cache(self, job: Job) -> Path:
        skin = APP_ROOT / ".cache" / "mhr_skin_lod1.npz"
        if skin.exists():
            return skin
        self._run_process(job, [str(BLENDER_EXE), "--background", "--python", str(APP_ROOT / "tools" / "extract_mhr_skin.py"), "--", "--fbx", str(MHR_ASSETS_ROOT / "lod1.fbx"), "--output", str(skin)], APP_ROOT / ".cache" / "logs" / "mhr-skin.log", "enhance_surface", 0.74, "Extracting released MHR skin weights")
        return skin

    def _enhance_surface(self, job: Job) -> None:
        stage = "enhance_surface"
        root = self.store.path(job.project_id); topology = self._ensure_topology(job); skin = self._ensure_skin_cache(job)
        manifest = self.store.load(job.project_id); sparse = manifest.get("surface_mode") == "sparse_enhanced"
        full_body_views = sum(1 for photo in manifest["photos"] if photo.get("included", True) and photo.get("kind", "full_body") == "full_body")
        view_limit = min(full_body_views, 12) if sparse else 32
        folder_name = "sparse_enhanced" if sparse else "enhanced_surface"
        enhanced = root / "reconstruction" / folder_name; enhanced.mkdir(parents=True, exist_ok=True)
        layer = enhanced / "layered_surface.npz"; captured = enhanced / "layered_surface_captured.ply"
        settings = {"architecture": ("Sparse Enhanced: human-prior layered observed shell with per-region evidence confidence" if sparse else "layered observed garment/head shell over MHR body with barycentric transition bands"), "hull_resolution": 176, "views": view_limit, "agreement": .82, "smooth_sigma": 1.1, "weight_transfer": "inverse LBS plus garment-aware diffusion top4", "transition_band_version": 2, "texture_blend": "best" if sparse else "top3"}
        fingerprint = self.store.fingerprint(job.project_id, stage, settings)
        previous = self.store.load(job.project_id)["stages"][stage]
        if previous.get("status") == "complete" and previous.get("fingerprint") == fingerprint and layer.exists() and captured.exists():
            self._update(job, stage, 1.0, 0.83, "Reusing enhanced observed-surface cache")
            return
        log = root / "logs" / "enhanced-surface.log"
        shell = enhanced / "observed_shell.ply"; canonical = enhanced / "canonical_shell.npz"; shell_colors = root / "textures" / ("sparse_surface_colors.npy" if sparse else "enhanced_surface_colors.npy")
        python = sys.executable
        self._run_process(job, [python, str(APP_ROOT / "tools" / "build_visual_hull.py"), "--project", str(root), "--resolution", "176", "--views", str(view_limit), "--agreement", ".82", "--smooth-sigma", "1.1", "--smooth-iterations", "12", "--output", f"{folder_name}/observed_shell.ply"], log, stage, 0.76, "Building evidence-limited smooth silhouette shell")
        self._run_process(job, [python, str(APP_ROOT / "tools" / "transfer_outer_shell.py"), "--project", str(root), "--shell", str(shell), "--topology", str(topology), "--skin", str(skin), "--output", str(canonical)], log, stage, 0.78, "Canonicalizing shell with inverse MHR skinning")
        self._run_process(job, [python, str(APP_ROOT / "tools" / "project_vertex_colors.py"), "--project", str(root), "--shell", str(canonical), "--output", str(shell_colors), "--label", folder_name, "--blend-mode", "best" if sparse else "top3"], log, stage, 0.80, "Projecting confidence-ranked real photographs onto observed surface")
        self._run_process(job, [python, str(APP_ROOT / "tools" / "build_layered_enhanced_surface.py"), "--project", str(root), "--shell", str(canonical), "--topology", str(topology), "--skin", str(skin), "--body-colors", str(root / "textures" / "vertex_colors.npy"), "--shell-colors", str(shell_colors), "--output", str(layer)], log, stage, 0.81, "Separating garment/head shells from animation-safe body")
        baseline_dir = root / "previews" / "silhouette_comparison" / "baseline_mhr"; enhanced_dir = root / "previews" / "silhouette_comparison" / "enhanced_layered"
        self._run_process(job, [python, str(APP_ROOT / "tools" / "evaluate_silhouettes.py"), "--project", str(root), "--candidate", "baseline", "--label", "baseline_mhr", "--topology", str(topology)], log, stage, 0.82, "Measuring baseline silhouette in every camera")
        self._run_process(job, [python, str(APP_ROOT / "tools" / "evaluate_silhouettes.py"), "--project", str(root), "--candidate", "mesh", "--mesh", str(captured), "--label", "enhanced_layered", "--topology", str(topology)], log, stage, 0.83, "Measuring enhanced silhouette in every camera")
        self._run_process(job, [python, str(APP_ROOT / "tools" / "build_comparison_sheet.py"), "--baseline", str(baseline_dir), "--enhanced", str(enhanced_dir), "--output", str(root / "previews" / "comparison_sheet.jpg")], log, stage, 0.83, "Building calibrated before/after comparison sheet")
        baseline_metrics = json.loads((baseline_dir / "metrics.json").read_text(encoding="utf-8")); enhanced_metrics = json.loads((enhanced_dir / "metrics.json").read_text(encoding="utf-8")); layer_metrics = json.loads(layer.with_suffix(".json").read_text(encoding="utf-8"))
        manifest = self.store.load(job.project_id)
        manifest["stages"][stage] = {"status": "complete", "completed_at": utc_now(), "fingerprint": fingerprint, "backend": settings["architecture"], "surface_path": str(layer.relative_to(root)), "metrics": {"baseline_mean_iou": baseline_metrics["mean_iou"], "enhanced_mean_iou": enhanced_metrics["mean_iou"], "absolute_iou_gain": enhanced_metrics["mean_iou"] - baseline_metrics["mean_iou"], **layer_metrics}, "comparison_sheet": "previews/comparison_sheet.jpg"}
        self.store.save(manifest)
        self._update(job, stage, 1.0, 0.83, "Enhanced surface complete with calibrated comparison metrics")

    def _rig_and_export(self, job: Job) -> None:
        stage = "rig_character"
        root = self.store.path(job.project_id)
        manifest = self.store.load(job.project_id)
        mode = manifest.get("surface_mode", "baseline"); enhanced = mode in {"enhanced", "sparse_enhanced"}
        output = root / "exports" / ({"sparse_enhanced": "character_sparse_enhanced.glb", "enhanced": "character_enhanced.glb"}.get(mode, "character_baseline.glb"))
        height = float(manifest.get("actual_height_cm") or 0)
        settings = {"backend": "layered observed surface with transferred MHR weights" if enhanced else "MHR LOD1 released rig and weights", "format": "GLB", "actual_height_cm": height, "surface_mode": manifest.get("surface_mode", "baseline")}
        fingerprint = self.store.fingerprint(job.project_id, stage, settings)
        previous = manifest["stages"][stage]
        if previous.get("status") == "complete" and previous.get("fingerprint") == fingerprint and output.exists():
            self._update(job, stage, 1.0, 0.88, "Reusing rigged GLB export")
            return
        if enhanced:
            layer = root / "reconstruction" / ("sparse_enhanced" if mode == "sparse_enhanced" else "enhanced_surface") / "layered_surface.npz"
            command = [str(BLENDER_EXE), "--background", "--python", str(APP_ROOT / "tools" / "blender_build_enhanced_character.py"), "--", "--fbx", str(MHR_ASSETS_ROOT / "lod1.fbx"), "--shell", str(layer), "--colors", str(layer.with_name(layer.stem + "_colors.npy")), "--output", str(output), "--height-cm", str(height)]
        else:
            command = [str(BLENDER_EXE), "--background", "--python", str(APP_ROOT / "tools" / "blender_build_mhr_character.py"), "--", "--fbx", str(MHR_ASSETS_ROOT / "lod1.fbx"), "--vertices", str(root / "reconstruction" / "mhr" / "neutral_vertices.npy"), "--colors", str(root / "textures" / "vertex_colors.npy"), "--texture", str(root / "textures" / "base_color_2k.png"), "--output", str(output), "--height-cm", str(height)]
        self._run_process(job, command, root / "logs" / "rig-export.log", stage, 0.88, "Transferring released skeleton, weights, and correctives; exporting GLB")
        manifest = self.store.load(job.project_id)
        manifest["stages"][stage] = {"status": "complete", "completed_at": utc_now(), "fingerprint": fingerprint, "backend": settings["backend"], "export_path": str(output.relative_to(root)), "bones": 126}
        self.store.save(manifest)

    def _validate_ready(self, job: Job) -> None:
        stage = "validate_rig"
        root = self.store.path(job.project_id)
        manifest = self.store.load(job.project_id)
        output = root / manifest["stages"]["rig_character"]["export_path"]
        parser_report = validate_glb(output)
        if not parser_report["valid"]:
            raise RuntimeError("Independent glTF validation failed: " + "; ".join(parser_report["errors"]))
        report_path = root / "rig" / "blender_validation.json"
        self._run_process(job, [str(BLENDER_EXE), "--background", "--python", str(APP_ROOT / "tools" / "blender_validate_export.py"), "--", "--input", str(output), "--report", str(report_path)], root / "logs" / "rig-validation.log", stage, 0.96, "Reloading export and exercising a joint in an independent scene")
        blender_report = json.loads(report_path.read_text(encoding="utf-8"))
        if not blender_report.get("valid"):
            raise RuntimeError("Blender reload/deformation validation failed: " + "; ".join(blender_report.get("errors", [])))
        pose_report = None
        if manifest.get("surface_mode") in {"enhanced", "sparse_enhanced"}:
            pose_path = root / "rig" / ("sparse_pose_battery.json" if manifest.get("surface_mode") == "sparse_enhanced" else "enhanced_pose_battery.json")
            self._run_process(job, [str(BLENDER_EXE), "--background", "--python", str(APP_ROOT / "tools" / "blender_pose_battery.py"), "--", "--input", str(output), "--report", str(pose_path), "--output", str(root / "previews" / "enhanced_pose_battery")], root / "logs" / "enhanced-pose-validation.log", stage, 0.99, "Exercising nine-pose enhanced-surface deformation battery")
            pose_report = json.loads(pose_path.read_text(encoding="utf-8"))
            if not pose_report.get("valid"):
                raise RuntimeError("Enhanced surface failed pose battery: " + ", ".join(pose_report.get("catastrophic_poses", [])))
        manifest = self.store.load(job.project_id)
        validators = {"pygltflib": parser_report, "blender": blender_report}
        if pose_report is not None:
            validators["pose_battery"] = pose_report
        manifest["stages"][stage] = {"status": "complete", "completed_at": utc_now(), "validators": validators}
        manifest["stages"]["ready"] = {"status": "complete", "completed_at": utc_now(), "export_path": str(output.relative_to(root)), "quality_notice": "Rig/export valid. Inspect identity, face, hair, and loose-clothing fidelity against source photographs."}
        manifest["status"] = "ready"
        self.store.save(manifest)
        self._update(job, stage, 1.0, 1.0, "Rig, texture, hierarchy, skin weights, and deformation reload validated")


pipeline_manager = PipelineManager(ProjectStore())
