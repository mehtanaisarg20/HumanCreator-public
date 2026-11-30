from __future__ import annotations

import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import BLENDER_EXE, COLMAP_ROOT, COMFY_MODELS_ROOT, MESHROOM_ROOT, MHR_ASSETS_ROOT


@dataclass(frozen=True)
class BackendStatus:
    id: str
    label: str
    installed: bool
    role: str
    path: str | None
    license: str
    note: str
    installed_size_bytes: int | None = None
    download_size_bytes: int | None = None
    restrictions: str = ""
    installable: bool = False
    removable: bool = False


def _first(paths: list[Path]) -> Path | None:
    return next((path for path in paths if path.exists()), None)


def _size(path: Path | None) -> int | None:
    if path is None or not path.exists():
        return None
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _sum_files(paths: list[Path]) -> int | None:
    existing = [path for path in paths if path.exists() and path.is_file()]
    return sum(path.stat().st_size for path in existing) if existing else None


def discover_backends() -> list[dict]:
    meshroom = _first([MESHROOM_ROOT / "Meshroom.exe", MESHROOM_ROOT / "meshroom_batch.exe"])
    colmap = _first([COLMAP_ROOT / "COLMAP.bat", COLMAP_ROOT / "bin" / "colmap.exe"])
    sam = COMFY_MODELS_ROOT / "sams" / "sam_vit_b_01ec64.pth"
    yolo = COMFY_MODELS_ROOT / "ultralytics" / "segm" / "person_yolov8m-seg.pt"
    yolo_pose = COMFY_MODELS_ROOT / "ultralytics" / "pose" / "yolo26m-pose.pt"
    mhr_installed = (MHR_ASSETS_ROOT / "mhr_model.pt").exists() and (MHR_ASSETS_ROOT / "lod1.fbx").exists()
    entries = [
        BackendStatus("blender", "Blender 5", BLENDER_EXE.exists(), "mesh cleanup, baking, pose/export validation", str(BLENDER_EXE) if BLENDER_EXE.exists() else None, "GPL-3.0", "Required for production export validation.", _size(BLENDER_EXE if BLENDER_EXE.exists() else None), restrictions="Displayed size is the executable only. Redistribution must comply with GPL; this app discovers an existing install."),
        BackendStatus("alicevision", "AliceVision / Meshroom", bool(meshroom), "camera estimation, dense geometry, initial texture", str(meshroom) if meshroom else None, "MPL-2.0", "Preferred deterministic multi-view baseline; large download approval required."),
        BackendStatus("colmap", "COLMAP 4.1.1 CUDA", bool(colmap or shutil.which("colmap")), "camera estimation and multi-view geometry", str(colmap) if colmap else shutil.which("colmap"), "BSD-3-Clause", "Measured baseline camera solver.", _size(COLMAP_ROOT / "bin" / "colmap.exe" if colmap else None), 235_000_000, "Displayed installed size is the executable only. Permissive code license; bundled third-party CUDA dependencies retain their notices.", True, True),
        BackendStatus("mhr", "Momentum Human Rig 1.0.1", mhr_installed, "human topology, skeleton, skinning, correctives", str(MHR_ASSETS_ROOT) if MHR_ASSETS_ROOT.exists() else None, "Apache-2.0", "Released model and LOD1 rig are the low-VRAM production baseline.", _sum_files([MHR_ASSETS_ROOT / "mhr_model.pt", MHR_ASSETS_ROOT / "lod1.fbx"]), 405_000_000, "Displayed installed size covers required LOD1 assets. Preserve Apache-2.0 LICENSE and NOTICE terms.", True, True),
        BackendStatus("sam3d_body", "SAM 3D Body DINOv3", False, "optional per-view MHR initializer", None, "SAM License", "Optional gated initializer; not required by the baseline and not certified for 6 GiB.", None, None, "Gated download requires the user's Hugging Face account to accept terms and share contact information; the app cannot accept this on the user's behalf.", False, False),
        BackendStatus("sam_vit_b", "SAM ViT-B checkpoint", sam.exists(), "prompted person-mask refinement", str(sam) if sam.exists() else None, "Apache-2.0 code/checkpoint terms", "Existing shared model asset."),
        BackendStatus("yolo_person", "YOLOv8m person segmentation", yolo.exists(), "person detection and initial mask", str(yolo) if yolo.exists() else None, "AGPL-3.0 or Ultralytics Enterprise", "Current local analysis adapter.", _size(yolo if yolo.exists() else None), None, "AGPL network/application obligations apply unless a commercial license is obtained.", False, False),
        BackendStatus("yolo_pose", "YOLO26m Pose", yolo_pose.exists(), "2D body landmarks for calibrated MHR fitting", str(yolo_pose) if yolo_pose.exists() else None, "AGPL-3.0 or Ultralytics Enterprise", "Loaded only during landmark analysis, then unloaded.", _size(yolo_pose if yolo_pose.exists() else None), 49_036_866, "AGPL network/application obligations apply unless a commercial license is obtained.", False, True),
    ]
    return [asdict(entry) for entry in entries]
