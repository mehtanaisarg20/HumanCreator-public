"""Contracts for topology-preserving face refinement.

The production head path deliberately does not attach a second head object to
the LHM++ reconstruction.  A face backend may act as a multi-view teacher, but
the promoted artifact must retain the existing LHM++ Gaussian topology and may
only change the expression-face semantic region.  This keeps the neck, skull,
hair, body, and future skinning correspondence continuous for every camera.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


DESCRIPTOR_FORMAT = "humancreator_topology_preserving_head_v1"
REQUIRED_VIEWS = (
    "front", "front_left_45", "left", "rear_left_45",
    "rear", "rear_right_45", "right", "front_right_45",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inside(root: Path, value: Any) -> Path:
    path = Path(str(value))
    path = path if path.is_absolute() else root / path
    result, resolved_root = path.resolve(), root.resolve()
    if result != resolved_root and resolved_root not in result.parents:
        raise ValueError("head artifact is outside the project")
    return result


def _orientation(photo: Mapping[str, Any]) -> str | None:
    text = " ".join(
        str(photo.get(key, "")) for key in ("orientation", "angle", "source_name", "filename")
    ).lower().replace("_", "-")
    if re.search(r"rear|back", text):
        return "rear"
    if re.search(r"front[- ]?(left|right)|3/?4|three[- ]quarter|45", text):
        return "three_quarter"
    if re.search(r"profile|(^|[- ])left|(^|[- ])right", text):
        return "profile"
    if "front" in text:
        return "front"
    return None


def select_face_evidence(manifest: Mapping[str, Any], project_root: Path) -> dict[str, Path]:
    """Choose deterministic front/three-quarter/profile evidence for any project."""
    candidates: dict[str, list[tuple[float, Path]]] = {}
    for photo in manifest.get("photos", []):
        if not isinstance(photo, Mapping) or not photo.get("included", True):
            continue
        if photo.get("kind") != "face_detail":
            continue
        orientation = _orientation(photo)
        if orientation not in {"front", "three_quarter", "profile"}:
            continue
        path = project_root / "source_images" / str(photo.get("filename", ""))
        analysis = photo.get("analysis") if isinstance(photo.get("analysis"), Mapping) else {}
        if not path.is_file():
            continue
        width, height = float(analysis.get("width", 0) or 0), float(analysis.get("height", 0) or 0)
        blur = float(analysis.get("blur_laplacian_variance", 0) or 0)
        warnings = {
            str(item.get("code")) for item in analysis.get("warnings", []) if isinstance(item, Mapping)
        }
        penalty = 4.0 if warnings.intersection({"no_person", "multiple_people", "severe_blur"}) else 0.0
        score = min(width, height) / 1000.0 + min(blur, 500.0) / 500.0 - penalty
        candidates.setdefault(orientation, []).append((score, path.resolve()))
    return {
        orientation: max(items, key=lambda item: (item[0], str(item[1])))[1]
        for orientation, items in candidates.items()
    }


@dataclass(frozen=True)
class HeadCandidateValidation:
    valid: bool
    errors: tuple[str, ...]
    descriptor: dict[str, Any] | None = None


def validate_topology_preserving_candidate(
    project_root: Path, descriptor_path: Path | None = None
) -> HeadCandidateValidation:
    """Validate a candidate before the beginner UI is allowed to expose it."""
    root = project_root.resolve()
    descriptor_path = descriptor_path or root / "reconstruction" / "head_refinement" / "topology_preserving" / "current.json"
    errors: list[str] = []
    if not descriptor_path.is_file():
        return HeadCandidateValidation(False, ("No topology-preserving head candidate exists.",))
    try:
        descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return HeadCandidateValidation(False, (f"Head descriptor cannot be read: {error}",))
    if descriptor.get("format") != DESCRIPTOR_FORMAT:
        errors.append("Unsupported head descriptor format.")
    if descriptor.get("assembly") != "identity_teacher_to_existing_lhm_topology":
        errors.append("Candidate does not use the topology-preserving assembly route.")
    if descriptor.get("single_artifact") is not True or descriptor.get("secondary_face_asset") not in (None, False):
        errors.append("Candidate still requires a separate face object.")
    if descriptor.get("per_view_geometry") is not False or descriptor.get("per_view_compositing") is not False:
        errors.append("Candidate permits view-dependent geometry or image composition.")
    try:
        artifact = _inside(root, descriptor.get("artifact", ""))
        report_path = _inside(root, descriptor.get("validation_report", ""))
    except ValueError as error:
        return HeadCandidateValidation(False, (str(error),), descriptor)
    if not artifact.is_file() or not artifact.stat().st_size:
        errors.append("Refined single-model artifact is missing.")
    elif descriptor.get("artifact_sha256") != _sha256(artifact):
        errors.append("Refined artifact hash does not match the descriptor.")
    if not report_path.is_file():
        errors.append("Topology-preservation validation report is missing.")
        report: dict[str, Any] = {}
    else:
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            report = {}
            errors.append("Topology-preservation validation report is invalid.")
    invariants = report.get("invariants") if isinstance(report.get("invariants"), Mapping) else {}
    for name in ("point_count_preserved", "body_locked", "neck_locked", "hair_locked"):
        if invariants.get(name) is not True:
            errors.append(f"Required invariant failed: {name}.")
    if int(invariants.get("appended_primitives", -1)) != 0 or int(invariants.get("removed_primitives", -1)) != 0:
        errors.append("Candidate adds or removes primitives instead of refining the existing model.")
    views = report.get("turntable_views") if isinstance(report.get("turntable_views"), Mapping) else {}
    missing = [name for name in REQUIRED_VIEWS if not views.get(name)]
    if missing:
        errors.append("Missing fixed-model turntable views: " + ", ".join(missing) + ".")
    quality = report.get("quality") if isinstance(report.get("quality"), Mapping) else {}
    if quality.get("automated_gate_passed") is not True:
        errors.append("Automated head visual-quality gate did not pass.")
    return HeadCandidateValidation(not errors, tuple(errors), descriptor)

