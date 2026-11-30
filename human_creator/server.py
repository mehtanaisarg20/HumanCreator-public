from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .analysis import analyze_project
from .backends import discover_backends
from .config import APP_ROOT, COLMAP_ROOT, COMFY_MODELS_ROOT, MHR_ASSETS_ROOT, WEB_ROOT
from .diagnostics import DiagnosticConflict, diagnostic_manager
from .head_integration import validate_topology_preserving_candidate
from .projects import ProjectStore
from .pipeline import pipeline_manager
from .quick_pipeline import QuickPipelineManager, normalise_public_job, validate_hybrid_descriptor, validate_lhm_output
from .mobile_security import SESSION_COOKIE, mobile_bridge_security


store = ProjectStore()
app = FastAPI(title="HumanCreator", version="0.1.0")
quick_pipeline_manager = QuickPipelineManager(store, diagnostic_manager)


@app.middleware("http")
async def local_splat_worker_isolation(request, call_next):
    """Enable the renderer's local sorting worker without any remote origin.

    gaussian-splats-3d uses SharedArrayBuffer by default.  Without these two
    headers Chromium/WebView can create the page but cannot transfer its sort
    buffers to the worker, leaving its built-in loader at “Processing splats…”.
    Every app asset and artifact is served from this same local origin.
    """
    response = await call_next(request)
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
    return response


@app.middleware("http")
async def mobile_bridge_authentication(request: Request, call_next):
    """Protect every non-bootstrap route only in the LAN bridge process."""
    if not mobile_bridge_security.enabled:
        return await call_next(request)
    client = request.client.host if request.client else ""
    public = {"/api/health", "/api/mobile/status", "/api/mobile/pair"}
    if request.url.path in public or client in {"127.0.0.1", "::1"}:
        return await call_next(request)
    if not mobile_bridge_security.allowed(request.cookies.get(SESSION_COOKIE)):
        return JSONResponse({"detail": "Pair this phone with the code shown by the PC bridge."}, status_code=401)
    return await call_next(request)


class ProjectCreate(BaseModel):
    name: str
    actual_height_cm: float | None = None
    surface_mode: str = "baseline"


class PhotoUpdate(BaseModel):
    angle: str | None = None
    included: bool | None = None
    kind: str | None = None


class ProjectSettings(BaseModel):
    surface_mode: str


class ReconstructionRequest(BaseModel):
    mode: str = "best_visual"


class RuntimeShutdownRequest(BaseModel):
    confirm: bool = False


_CAPTURE_ANGLES = ("front", "front-left", "left", "rear-left", "rear", "rear-right", "right", "front-right")


def _with_capture_readiness(manifest: dict) -> dict:
    """Add presentation-only capture advice without changing project data."""
    project = dict(manifest)
    photos = [photo for photo in manifest.get("photos", []) if photo.get("included", True)]
    body = [photo for photo in photos if photo.get("kind", "full_body") == "full_body"]
    angles = {photo.get("angle") for photo in body}
    captured = [angle for angle in _CAPTURE_ANGLES if angle in angles]
    missing = [angle for angle in _CAPTURE_ANGLES if angle not in angles]
    if len(body) < 3:
        status, message = "insufficient", "Add at least three distinct full-body photos before creating a model."
    elif len(captured) < 4:
        status, message = "limited", "Add more viewpoints for a more complete model."
    else:
        status, message = "ready", "You have enough coverage to create a model; more angles can still improve it."
    project["capture_readiness"] = {
        "status": status,
        "full_body_count": len(body),
        "face_detail_count": sum(photo.get("kind") == "face_detail" for photo in photos),
        "captured_angles": captured,
        "missing_angles": missing,
        "recommended_next_angle": missing[0] if missing else None,
        "message": message,
    }
    return project


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "service": "HumanCreator"}


class MobilePairRequest(BaseModel):
    code: str


@app.get("/api/mobile/status")
def mobile_status() -> dict:
    return mobile_bridge_security.status()


@app.post("/api/mobile/pair")
def mobile_pair(request: MobilePairRequest, http_request: Request) -> JSONResponse:
    if not mobile_bridge_security.enabled:
        raise HTTPException(status_code=409, detail="The HumanCreator mobile bridge is not running.")
    client = http_request.client.host if http_request.client else "unknown"
    token = mobile_bridge_security.pair(request.code.strip(), client)
    if not token:
        raise HTTPException(status_code=401, detail="That pairing code is invalid or has been tried too many times. Check the PC bridge window.")
    response = JSONResponse({"paired": True, "pc_name": mobile_bridge_security.status()["pc_name"]})
    response.set_cookie(SESSION_COOKIE, token, httponly=True, samesite="strict", secure=False, path="/")
    return response


@app.get("/api/backends")
def backends() -> list[dict]:
    return discover_backends()


@app.post("/api/backends/{backend_id}/install")
def install_backend(backend_id: str) -> dict:
    if backend_id not in {"colmap", "mhr"}:
        raise HTTPException(status_code=409, detail="This model is not automatically installable; see its license/restriction notice.")
    result = subprocess.run([sys.executable, str(APP_ROOT / "tools" / "setup_backends.py"), backend_id], cwd=str(APP_ROOT), capture_output=True, text=True, timeout=3600, check=False)
    if result.returncode:
        raise HTTPException(status_code=500, detail=(result.stderr or result.stdout)[-4000:])
    return next(item for item in discover_backends() if item["id"] == backend_id)


class RemoveBackend(BaseModel):
    confirm: bool = False


@app.post("/api/backends/{backend_id}/remove")
def remove_backend(backend_id: str, request: RemoveBackend) -> dict:
    if not request.confirm:
        raise HTTPException(status_code=422, detail="Removal requires explicit confirmation")
    exact_targets = {
        "mhr": MHR_ASSETS_ROOT.parent,
        "colmap": COLMAP_ROOT,
        "yolo_pose": COMFY_MODELS_ROOT / "ultralytics" / "pose" / "yolo26m-pose.pt",
    }
    target = exact_targets.get(backend_id)
    if target is None:
        raise HTTPException(status_code=409, detail="This backend is shared or externally managed and cannot be removed here.")
    allowed_roots = {APP_ROOT.resolve(), COMFY_MODELS_ROOT.resolve(), COLMAP_ROOT.parent.resolve()}
    resolved = target.resolve()
    if not any(resolved == root or root in resolved.parents for root in allowed_roots):
        raise HTTPException(status_code=500, detail="Refusing removal outside registered G: roots")
    if resolved.is_dir():
        shutil.rmtree(resolved)
    elif resolved.exists():
        resolved.unlink()
    return {"removed": backend_id, "path": str(resolved)}


@app.get("/api/projects")
def projects() -> list[dict]:
    return store.list()


@app.post("/api/projects", status_code=201)
def create_project(request: ProjectCreate) -> dict:
    try:
        if request.surface_mode not in {"baseline", "enhanced", "sparse_enhanced"}:
            raise ValueError("Surface mode must be baseline, enhanced, or sparse_enhanced")
        manifest = store.create(request.name, request.actual_height_cm)
        manifest["surface_mode"] = request.surface_mode
        store.save(manifest)
        return _with_capture_readiness(manifest)
    except (ValueError, FileExistsError) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.get("/api/projects/{project_id}")
def get_project(project_id: str) -> dict:
    try:
        return _with_capture_readiness(store.load(project_id))
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.patch("/api/projects/{project_id}/settings")
def update_project_settings(project_id: str, request: ProjectSettings) -> dict:
    if request.surface_mode not in {"baseline", "enhanced", "sparse_enhanced"}:
        raise HTTPException(status_code=422, detail="Surface mode must be baseline, enhanced, or sparse_enhanced")
    try:
        manifest = store.load(project_id)
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    if manifest.get("surface_mode") != request.surface_mode:
        manifest["surface_mode"] = request.surface_mode
        for stage in ("enhance_surface", "rig_character", "validate_rig", "ready"):
            manifest["stages"][stage] = {"status": "pending"}
        store.save(manifest)
    return _with_capture_readiness(manifest)


@app.post("/api/projects/{project_id}/photos")
def upload_photos(project_id: str, files: list[UploadFile] = File(...)) -> dict:
    try:
        store.load(project_id)
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    temporary: list[Path] = []
    try:
        for index, upload in enumerate(files, start=1):
            supplied_name = Path(upload.filename or "photo.jpg").name
            suffix = Path(supplied_name).suffix.lower()
            if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}:
                raise HTTPException(status_code=415, detail=f"Unsupported image type: {suffix}")
            # import_photos deliberately derives orientation/kind hints from
            # the staged filename. NamedTemporaryFile previously replaced
            # "front_left_45_face.png" with "tmpabc.png", discarding the
            # only reliable capture-sheet metadata before analysis began.
            stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(supplied_name).stem).strip("_") or "photo"
            staged = store.path(project_id) / ".staging" / f"{index:03d}_{stem}{suffix}"
            suffix_index = 2
            while staged.exists():
                staged = store.path(project_id) / ".staging" / f"{index:03d}_{stem}_{suffix_index}{suffix}"
                suffix_index += 1
            with staged.open("wb") as handle:
                shutil.copyfileobj(upload.file, handle)
            temporary.append(staged)
        imported = store.import_photos(project_id, temporary)
        return {"imported": imported, "project": _with_capture_readiness(store.load(project_id))}
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)


@app.post("/api/projects/{project_id}/analyze")
def analyze(project_id: str) -> dict:
    try:
        return analyze_project(store, project_id, deep=True)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=422, detail=f"Photo analysis failed: {error}") from error


@app.post("/api/projects/{project_id}/analysis-jobs", status_code=202)
def start_analysis_job(project_id: str) -> dict:
    try:
        return quick_pipeline_manager.start_analysis(project_id)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (ValueError, DiagnosticConflict) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.post("/api/projects/{project_id}/reconstructions", status_code=202)
def start_reconstruction(project_id: str, request: ReconstructionRequest | None = None) -> dict:
    try:
        return quick_pipeline_manager.start_reconstruction(project_id, request.mode if request else "best_visual")
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except DiagnosticConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/projects/{project_id}/active-job")
def active_project_job(project_id: str) -> dict | None:
    try:
        store.load(project_id)
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    active = quick_pipeline_manager.active(project_id)
    if active:
        return active
    diagnostic = diagnostic_manager._active_job(project_id)
    if diagnostic:
        return normalise_public_job(diagnostic.public())
    legacy = next((job for job in pipeline_manager.jobs.values()
                   if job.project_id == project_id and job.status in {"queued", "running", "cancelling"}), None)
    return normalise_public_job(legacy.public()) if legacy else None


@app.patch("/api/projects/{project_id}/photos/{photo_id}")
def update_photo(project_id: str, photo_id: str, request: PhotoUpdate) -> dict:
    try:
        manifest = store.load(project_id)
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    record = next((item for item in manifest["photos"] if item["id"] == photo_id), None)
    if record is None:
        raise HTTPException(status_code=404, detail="Photo not found")
    if request.angle is not None:
        allowed = {"unknown", "front", "front-right", "right", "rear-right", "rear", "rear-left", "left", "front-left", "face", "detail"}
        if request.angle not in allowed:
            raise HTTPException(status_code=422, detail="Unsupported angle label")
        record["angle"] = request.angle
    if request.included is not None:
        record["included"] = request.included
    if request.kind is not None:
        allowed_kinds = {"full_body", "face_detail", "hand_detail", "clothing_detail"}
        if request.kind not in allowed_kinds:
            raise HTTPException(status_code=422, detail="Unsupported photo kind")
        record["kind"] = request.kind
    manifest["quality"] = None
    manifest["stages"]["analyze_photos"] = {"status": "pending"}
    store.save(manifest)
    return _with_capture_readiness(manifest)


@app.get("/api/projects/{project_id}/photos/{filename}")
def source_photo(project_id: str, filename: str) -> FileResponse:
    root = (store.path(project_id) / "source_images").resolve()
    target = (root / Path(filename).name).resolve()
    if root not in target.parents or not target.exists():
        raise HTTPException(status_code=404, detail="Photo not found")
    return FileResponse(target)


@app.get("/api/projects/{project_id}/export")
def project_export(project_id: str) -> FileResponse:
    try:
        manifest = store.load(project_id)
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    relative = manifest.get("stages", {}).get("ready", {}).get("export_path")
    if not relative:
        raise HTTPException(status_code=409, detail="This project has no validated export yet")
    root = store.path(project_id).resolve()
    target = (root / relative).resolve()
    if root not in target.parents or not target.exists():
        raise HTTPException(status_code=404, detail="Validated export is missing")
    return FileResponse(target, media_type="model/gltf-binary", filename=f"{project_id}.glb")


@app.get("/api/projects/{project_id}/single-model")
def project_single_model(project_id: str) -> FileResponse:
    """Return the immutable experimental 3D scene used by the 360-degree gate.

    This endpoint deliberately serves one serialized model.  It never selects
    angle-specific imagery or per-view assets.  A candidate only becomes
    viewable after the reconstruction experiment writes ``current_model.ply``.
    """
    try:
        root = store.path(project_id).resolve()
        store.load(project_id)
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    target = (root / "reconstruction" / "head_integration" / "current_model.ply").resolve()
    if root not in target.parents or not target.is_file():
        raise HTTPException(status_code=409, detail="No accepted single-model candidate exists yet")
    return FileResponse(target, media_type="application/octet-stream", filename=f"{project_id}.ply")


@app.get("/api/projects/{project_id}/single-model-face")
def project_single_model_face(project_id: str) -> FileResponse:
    """Return the continuous identity surface belonging to the same 3D scene."""
    try:
        root = store.path(project_id).resolve()
        store.load(project_id)
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    target = (root / "reconstruction" / "head_integration" / "current_face.glb").resolve()
    if root not in target.parents or not target.is_file():
        raise HTTPException(status_code=409, detail="No accepted continuous face surface exists yet")
    return FileResponse(target, media_type="model/gltf-binary", filename=f"{project_id}-face.glb")


def _validated_lhm_output(project_id: str) -> tuple[Path, dict[str, object]]:
    try:
        store.load(project_id)
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    root = store.path(project_id)
    refined = validate_topology_preserving_candidate(root)
    if refined.valid and refined.descriptor:
        target = (root / refined.descriptor["artifact"]).resolve()
        if root.resolve() in target.parents and target.is_file():
            output = validate_lhm_output(root, target, refined.descriptor.get("preview_paths"))
            if output["structural_integrity"]["status"] == "passed":
                return target, output
            raise HTTPException(status_code=409, detail="The accepted refined LHM++ artifact is corrupt or structurally invalid")
    paths = diagnostic_manager._lhm_paths(project_id)
    state = diagnostic_manager._load_state(project_id).get("stages", {})
    if diagnostic_manager._gaussian_artifact_status(paths, state) != "valid":
        raise HTTPException(status_code=409, detail="No currently validated LHM++ Gaussian result is available")
    preview_dir = paths.get("previews")
    previews = sorted(preview_dir.glob("*.png")) if isinstance(preview_dir, Path) and preview_dir.is_dir() else []
    output = validate_lhm_output(root, paths["ply"], previews)
    if output["structural_integrity"]["status"] != "passed":
        raise HTTPException(status_code=409, detail="The validated LHM++ artifact is corrupt or structurally invalid")
    return paths["ply"], output


def _validated_lhm_artifact(project_id: str) -> Path:
    """Compatibility helper for callers that only require the saved PLY path."""
    return _validated_lhm_output(project_id)[0]


@app.get("/api/projects/{project_id}/lhm-artifact")
def project_lhm_artifact(project_id: str, sha256: str | None = None) -> FileResponse:
    target, output = _validated_lhm_output(project_id)
    artifact = output["artifact"]
    actual_hash = artifact["sha256"]
    if sha256 is not None and sha256 != actual_hash:
        raise HTTPException(status_code=409, detail="The requested saved LHM++ artifact has changed; reload the result viewer")
    return FileResponse(target, media_type="application/octet-stream", filename=f"{project_id}-lhm.p.ply",
                        headers={"X-HumanCreator-Artifact-SHA256": str(actual_hash),
                                 "X-HumanCreator-Artifact-Size": str(artifact["size_bytes"]),
                                 "X-HumanCreator-Gaussian-Count": str(artifact["gaussian_count"])})


@app.get("/api/projects/{project_id}/lhm-validation")
def project_lhm_validation(project_id: str) -> dict[str, object]:
    """Return structural facts separately from unverified visual quality."""
    return _validated_lhm_output(project_id)[1]


@app.get("/api/projects/{project_id}/lhm-preview/{filename}")
def project_lhm_preview(project_id: str, filename: str) -> FileResponse:
    """Serve a recorded turntable image for the currently validated artifact."""
    if Path(filename).name != filename or not filename.lower().endswith(".png"):
        raise HTTPException(status_code=404, detail="Preview not found")
    _, output = _validated_lhm_output(project_id)
    root = store.path(project_id).resolve()
    allowed = {Path(value).name for value in output.get("visual_quality", {}).get("preview_paths", [])}
    if filename not in allowed:
        raise HTTPException(status_code=404, detail="Preview not found")
    target = (root / "previews" / "saved_model_turntable" / filename).resolve()
    if root not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="Preview not found")
    return FileResponse(target, media_type="image/png", filename=filename)


@app.get("/api/projects/{project_id}/lhm-viewer")
def project_lhm_viewer(project_id: str) -> HTMLResponse:
    _, output = _validated_lhm_output(project_id)
    artifact = output["artifact"]
    artifact_url = json.dumps(f"/api/projects/{project_id}/lhm-artifact?sha256={artifact['sha256']}")
    artifact_summary = json.dumps(f"{artifact['gaussian_count']} Gaussians · {artifact['size_bytes']} bytes · SHA-256 {artifact['sha256']}")
    # Kept here because this is a backend-selected representation, not the
    # existing hybrid GLB page. It displays exactly one validated PLY: the
    # topology-preserving refinement when available, otherwise base LHM++.
    return HTMLResponse(f"""<!doctype html><html><head><meta charset=\"utf-8\"><title>HumanCreator LHM++ result</title>
<style>html,body,#viewer{{width:100%;height:100%;margin:0;overflow:hidden;background:#070b10;color:#eef4f8;font:14px system-ui}}#status{{position:fixed;z-index:2;left:16px;top:16px;padding:12px 16px;border:1px solid #334451;border-radius:9px;background:#0c141ddd}}</style>
<script type=\"importmap\">{{\"imports\":{{\"three\":\"/three/build/three.module.js\",\"three/addons/\":\"/three/examples/jsm/\"}}}}</script></head>
<body><div id=\"status\">Loading the validated single-model avatar…</div><div id=\"viewer\"></div><script type=\"module\">
import * as GaussianSplats3D from '/gaussian-splats-3d/build/gaussian-splats-3d.module.js';
const host=document.getElementById('viewer'),status=document.getElementById('status');
const viewer=new GaussianSplats3D.Viewer({{rootElement:host,cameraUp:[0,1,0],initialCameraPosition:[0,0.9,3.2],initialCameraLookAt:[0,0.9,0],selfDrivenMode:true,useBuiltInControls:true,dynamicScene:false,antialiased:true,integerBasedSort:false,sphericalHarmonicsDegree:2}});
viewer.addSplatScene({artifact_url},{{format:GaussianSplats3D.SceneFormat.Ply,splatAlphaRemovalThreshold:3,showLoadingUI:true,progressiveLoad:false}}).then(()=>{{status.textContent='Saved LHM++ model — '+{artifact_summary}+' — drag to orbit';viewer.start()}}).catch(e=>{{status.textContent='Viewer error: '+e.message}});
</script></body></html>""")


@app.get("/api/projects/{project_id}/hybrid-artifact")
def project_hybrid_artifact(project_id: str) -> FileResponse:
    try:
        root = store.path(project_id)
        store.load(project_id)
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    hybrid, warning = validate_hybrid_descriptor(root)
    if not hybrid:
        raise HTTPException(status_code=409, detail=warning or "No validated hybrid descriptor is available")
    target = root / hybrid["descriptor_path"]
    return FileResponse(target, media_type="application/json", filename=f"{project_id}-hybrid-scene.json")


@app.get("/api/projects/{project_id}/hybrid-viewer")
def project_hybrid_viewer(project_id: str) -> RedirectResponse:
    try:
        root = store.path(project_id)
        store.load(project_id)
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    hybrid, warning = validate_hybrid_descriptor(root)
    if not hybrid:
        raise HTTPException(status_code=409, detail=warning or "No validated hybrid scene is available")
    descriptor = json.loads((root / hybrid["descriptor_path"]).read_text(encoding="utf-8"))
    viewer_url = descriptor.get("viewer")
    parsed = urlparse(viewer_url) if isinstance(viewer_url, str) else None
    if not parsed or parsed.scheme not in {"http", "https"} or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise HTTPException(status_code=409, detail="The validated hybrid has no safe local neural-scene viewer URL")
    return RedirectResponse(viewer_url, status_code=307)


def _ensure_no_quick_job(project_id: str) -> None:
    try:
        active = quick_pipeline_manager.active(project_id)
    except FileNotFoundError:
        active = None
    if active:
        raise DiagnosticConflict("The best visual pipeline is already active for this project")


@app.post("/api/projects/{project_id}/pipeline")
def start_pipeline(project_id: str) -> dict:
    try:
        # DiagnosticManager.start takes this same lock before it checks pipeline
        # jobs. Keeping both admission checks in one critical section prevents a
        # legacy and diagnostic job from being admitted concurrently.
        with diagnostic_manager.lock:
            if quick_pipeline_manager.active(project_id):
                raise DiagnosticConflict("The best visual pipeline is already active for this project")
            diagnostic_active = diagnostic_manager._active_job(project_id)
            if diagnostic_active:
                raise DiagnosticConflict("A diagnostic pipeline is already active for this project")
            return normalise_public_job(pipeline_manager.start(project_id))
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except DiagnosticConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    try:
        return quick_pipeline_manager.get(job_id)
    except KeyError as error:
        try:
            return normalise_public_job(pipeline_manager.get(job_id))
        except KeyError:
            try:
                return normalise_public_job(diagnostic_manager.get(job_id))
            except KeyError:
                raise HTTPException(status_code=404, detail="Job not found") from error


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    try:
        return quick_pipeline_manager.cancel(job_id)
    except KeyError as error:
        try:
            return normalise_public_job(pipeline_manager.cancel(job_id))
        except KeyError:
            try:
                return normalise_public_job(diagnostic_manager.cancel(job_id))
            except KeyError:
                raise HTTPException(status_code=404, detail="Job not found") from error
            except ValueError as diagnostic_error:
                raise HTTPException(status_code=409, detail=str(diagnostic_error)) from diagnostic_error
    except ValueError as quick_error:
        raise HTTPException(status_code=409, detail=str(quick_error)) from quick_error


@app.get("/api/jobs/{job_id}/events")
def job_events(job_id: str, after: int = 0) -> dict:
    try:
        return quick_pipeline_manager.events(job_id, after)
    except KeyError as error:
        try:
            payload = diagnostic_manager.events(job_id, after)
            payload["job"] = normalise_public_job(payload["job"])
            return payload
        except KeyError:
            raise HTTPException(status_code=404, detail="Job not found") from error


@app.get("/api/diagnostics/projects")
def diagnostic_projects() -> list[dict]:
    return store.list()


@app.get("/api/diagnostics/projects/{project_id}")
def diagnostic_project(project_id: str) -> dict:
    try:
        return diagnostic_manager.catalog(project_id)
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.post("/api/diagnostics/projects/{project_id}/stages/{stage_id}/run")
def diagnostic_run_stage(project_id: str, stage_id: str) -> dict:
    route_id = "lhm_static_gs" if stage_id.startswith("lhm_") else "legacy_mhr_glb"
    try:
        _ensure_no_quick_job(project_id)
        return diagnostic_manager.start(project_id, route_id, stage_id)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except DiagnosticConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/diagnostics/projects/{project_id}/stages/{stage_id}/retry")
def diagnostic_retry_stage(project_id: str, stage_id: str) -> dict:
    try:
        _ensure_no_quick_job(project_id)
        return diagnostic_manager.retry(project_id, stage_id)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except DiagnosticConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/diagnostics/projects/{project_id}/routes/{route_id}/next")
def diagnostic_next(project_id: str, route_id: str) -> dict:
    try:
        _ensure_no_quick_job(project_id)
        return diagnostic_manager.start(project_id, route_id, "next")
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except DiagnosticConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/diagnostics/projects/{project_id}/routes/{route_id}/run")
def diagnostic_full(project_id: str, route_id: str) -> dict:
    try:
        _ensure_no_quick_job(project_id)
        return diagnostic_manager.start(project_id, route_id, "full")
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except DiagnosticConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/diagnostics/jobs/{job_id}/events")
def diagnostic_events(job_id: str, after: int = 0) -> dict:
    try:
        return diagnostic_manager.events(job_id, after)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Job not found") from error


@app.get("/api/diagnostics/projects/{project_id}/artifacts/{artifact_id}")
def diagnostic_artifact(project_id: str, artifact_id: str) -> FileResponse:
    try:
        catalog = diagnostic_manager.catalog(project_id)
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    artifact = next((item for item in catalog["artifacts"] if item["id"] == artifact_id), None)
    if not artifact or not artifact["exists"]:
        raise HTTPException(status_code=404, detail="Artifact not found")
    root = store.path(project_id).resolve()
    target = Path(artifact["path"]).resolve()
    if root not in target.parents:
        raise HTTPException(status_code=403, detail="Artifact is outside the project")
    media = "application/json" if artifact["kind"] == "json" else "text/plain" if artifact["kind"] == "log" else "application/octet-stream"
    return FileResponse(target, media_type=media, filename=target.name)


app.mount("/assets", StaticFiles(directory=WEB_ROOT), name="assets")
app.mount("/three", StaticFiles(directory=Path(r"G:\softwares\Codex StyleGan\HumanCreator\node_modules\three"), check_dir=False), name="three")
app.mount(
    "/gaussian-splats-3d",
    StaticFiles(directory=Path(r"G:\softwares\Codex StyleGan\HumanCreator\node_modules\@mkkellogg\gaussian-splats-3d"), check_dir=False),
    name="gaussian-splats-3d",
)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_ROOT / "index.html")


@app.get("/single-model-viewer")
def single_model_viewer() -> FileResponse:
    return FileResponse(WEB_ROOT / "single-model-viewer.html")


@app.get("/developer")
def developer() -> FileResponse:
    target = WEB_ROOT / "developer.html"
    if not target.is_file():
        raise HTTPException(status_code=503, detail="Developer troubleshooter assets are not installed")
    return FileResponse(target)
