from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .config import PROJECTS_ROOT, PROJECT_FOLDERS


STAGES = (
    "import_photos",
    "analyze_photos",
    "prepare_images",
    "estimate_cameras",
    "estimate_human",
    "reconstruct_geometry",
    "refine_identity",
    "build_texture",
    "clean_mesh",
    "enhance_surface",
    "rig_character",
    "validate_rig",
    "ready",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_id(name: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_-]+", "-", name.strip()).strip("-").lower()
    if not value:
        raise ValueError("Project name must contain a letter or number")
    return value[:80]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def infer_capture_metadata(filename: str) -> tuple[str, str]:
    """Infer safe initial labels from a capture-sheet filename.

    This is intentionally only an import hint—the UI may still correct it—but
    it prevents a labelled ``front_left_45_face.png`` from becoming an
    anonymous full-body camera view if segmentation is unavailable.
    """
    label = Path(filename).stem.lower().replace("-", "_").replace(" ", "_")
    kind = "face_detail" if re.search(r"(^|_)face($|_)", label) else "full_body"
    ordered = (
        # These values are API/camera-backend labels, so keep the canonical
        # hyphenated spelling even though filename parsing uses underscores.
        ("front_left", "front-left"),
        ("front_right", "front-right"),
        ("rear_left", "rear-left"),
        ("back_left", "rear-left"),
        ("rear_right", "rear-right"),
        ("back_right", "rear-right"),
        ("rear", "rear"),
        ("back", "rear"),
        ("left", "left"),
        ("right", "right"),
        ("front", "front"),
    )
    angle = next((value for token, value in ordered if token in label), "unknown")
    return kind, angle


class ProjectStore:
    def __init__(self, root: Path = PROJECTS_ROOT):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def list(self) -> list[dict[str, Any]]:
        manifests = []
        for path in sorted(self.root.glob("*/project.json")):
            try:
                manifests.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        return manifests

    def path(self, project_id: str) -> Path:
        checked = safe_id(project_id)
        path = (self.root / checked).resolve()
        if self.root.resolve() not in path.parents:
            raise ValueError("Invalid project path")
        return path

    def create(self, name: str, actual_height_cm: float | None = None) -> dict[str, Any]:
        if actual_height_cm is not None and not 80 <= actual_height_cm <= 260:
            raise ValueError("Actual height must be between 80 and 260 cm, or left blank")
        project_id = safe_id(name)
        root = self.path(project_id)
        if (root / "project.json").exists():
            raise FileExistsError(f"Project '{project_id}' already exists")
        root.mkdir(parents=True, exist_ok=False)
        for folder in PROJECT_FOLDERS:
            (root / folder).mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema_version": 1,
            "id": project_id,
            "name": name.strip(),
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "status": "new",
            "actual_height_cm": actual_height_cm,
            "surface_mode": "baseline",
            "quality": None,
            "photos": [],
            "stages": {stage: {"status": "pending"} for stage in STAGES},
        }
        atomic_json(root / "project.json", manifest)
        return manifest

    def load(self, project_id: str) -> dict[str, Any]:
        path = self.path(project_id) / "project.json"
        if not path.exists():
            raise FileNotFoundError(project_id)
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest.setdefault("surface_mode", "baseline")
        manifest.setdefault("stages", {})
        for stage in STAGES:
            manifest["stages"].setdefault(stage, {"status": "pending"})
        return manifest

    def save(self, manifest: dict[str, Any]) -> None:
        manifest["updated_at"] = utc_now()
        atomic_json(self.path(manifest["id"]) / "project.json", manifest)

    def import_photos(self, project_id: str, paths: Iterable[Path]) -> list[dict[str, Any]]:
        manifest = self.load(project_id)
        destination = self.path(project_id) / "source_images"
        known_hashes = {item["sha256"] for item in manifest["photos"]}
        imported = []
        for source in paths:
            source = source.resolve()
            digest = sha256_file(source)
            if digest in known_hashes:
                continue
            stem = re.sub(r"[^A-Za-z0-9_-]+", "_", source.stem).strip("_") or "photo"
            target = destination / f"{len(manifest['photos']) + 1:03d}_{stem}{source.suffix.lower()}"
            shutil.copy2(source, target)
            kind, angle = infer_capture_metadata(source.name)
            record = {
                "id": digest[:16],
                "filename": target.name,
                "sha256": digest,
                "source_name": source.name,
                "included": True,
                "angle": angle,
                "kind": kind,
                "analysis": None,
            }
            manifest["photos"].append(record)
            imported.append(record)
            known_hashes.add(digest)
        manifest["stages"]["import_photos"] = {
            "status": "complete" if manifest["photos"] else "pending",
            "completed_at": utc_now(),
            "photo_count": len(manifest["photos"]),
        }
        self.save(manifest)
        return imported

    def fingerprint(self, project_id: str, stage: str, settings: dict[str, Any]) -> str:
        manifest = self.load(project_id)
        stage_index = STAGES.index(stage)
        prior = {key: manifest["stages"][key] for key in STAGES[:stage_index]}
        payload = {"photos": manifest["photos"], "dependencies": prior, "settings": settings}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
