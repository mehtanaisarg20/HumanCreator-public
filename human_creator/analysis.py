from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from .config import APP_ROOT, COMFY_MODELS_ROOT, COMFY_PYTHON_EXE
from .projects import ProjectStore, utc_now


def _dhash(gray: np.ndarray) -> str:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = sum(int(bit) << index for index, bit in enumerate(bits))
    return f"{value:016x}"


def _image_metrics(path: Path) -> dict[str, Any]:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        width, height = image.size
        exif = image.getexif()
        focal = exif.get(37386)
        camera_make = exif.get(271)
        camera_model = exif.get(272)
        rgb = np.asarray(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    luminance = gray.astype(np.float32) / 255.0
    clipped_dark = float(np.mean(luminance <= 0.01))
    clipped_bright = float(np.mean(luminance >= 0.99))
    p05, median, p95 = [float(x) for x in np.percentile(luminance, [5, 50, 95])]
    warnings: list[dict[str, str]] = []
    if min(width, height) < 720:
        warnings.append({"code": "low_resolution", "severity": "warning", "message": "Shortest image edge is below 720 px."})
    if blur < 45.0:
        warnings.append({"code": "severe_blur", "severity": "warning", "message": "Image appears strongly blurred."})
    elif blur < 90.0:
        warnings.append({"code": "soft_image", "severity": "info", "message": "Image is somewhat soft; fine texture may be reduced."})
    if clipped_dark > 0.12:
        warnings.append({"code": "shadow_clipping", "severity": "warning", "message": "A large fraction of pixels is near black."})
    if clipped_bright > 0.08:
        warnings.append({"code": "highlight_clipping", "severity": "warning", "message": "A large fraction of pixels is near white."})
    if median < 0.12:
        warnings.append({"code": "underexposed", "severity": "warning", "message": "Image is likely underexposed."})
    if median > 0.90:
        warnings.append({"code": "overexposed", "severity": "warning", "message": "Image is likely overexposed."})
    return {
        "width": width,
        "height": height,
        "megapixels": round(width * height / 1_000_000, 2),
        "blur_laplacian_variance": round(blur, 2),
        "luminance_p05": round(p05, 4),
        "luminance_median": round(median, 4),
        "luminance_p95": round(p95, 4),
        "clipped_dark_fraction": round(clipped_dark, 4),
        "clipped_bright_fraction": round(clipped_bright, 4),
        "perceptual_hash": _dhash(gray),
        "exif": {"focal_length": str(focal) if focal else None, "make": camera_make, "model": camera_model},
        "warnings": warnings,
        "detector_status": "not_run",
    }


def _hamming_hex(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


def _dataset_quality(photo_count: int, distinct_count: int, warnings: Counter[str], angle_count: int, deep_complete: bool = False) -> tuple[str, list[str]]:
    reasons = []
    detected_people = photo_count - warnings["no_person"]
    if photo_count < 3 or distinct_count < 3 or (warnings["no_person"] and detected_people < 3):
        return "Insufficient", ["At least three distinct usable views are required; eight or more are recommended."]
    score = 100
    score -= warnings["severe_blur"] * 12
    score -= warnings["low_resolution"] * 8
    score -= (warnings["shadow_clipping"] + warnings["highlight_clipping"]) * 5
    score -= warnings["no_person"] * 15
    score -= warnings["multiple_people"] * 8
    score -= warnings["vertical_crop_risk"] * 8
    score -= warnings["person_too_small"] * 6
    score -= max(0, 8 - distinct_count) * 5
    if angle_count and angle_count < 4:
        score -= 15
        reasons.append("Fewer than four view-angle bins are identified.")
    if distinct_count < 8:
        reasons.append(f"Only {distinct_count} distinct photographs are available; eight or more improve coverage.")
    if warnings["severe_blur"]:
        reasons.append(f"{warnings['severe_blur']} image(s) appear strongly blurred.")
    if warnings["low_resolution"]:
        reasons.append(f"{warnings['low_resolution']} image(s) have a shortest edge below 720 px.")
    if not reasons:
        reasons.append("Deep person, crop, pose, exposure, sharpness, duplicate, and coverage checks found no major issue." if deep_complete else "The inexpensive image checks found no major issue; person, pose, identity, and crop checks still require the segmentation backend.")
    if score >= 90 and distinct_count >= 12 and angle_count >= 8:
        return "Excellent", reasons
    if score >= 75 and distinct_count >= 8:
        return "Good", reasons
    if score >= 50:
        return "Usable", reasons
    return "Poor", reasons


def _run_person_analysis(store: ProjectStore, project_id: str, manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    model = COMFY_MODELS_ROOT / "ultralytics" / "segm" / "person_yolov8m-seg.pt"
    pose_model = COMFY_MODELS_ROOT / "ultralytics" / "pose" / "yolo26m-pose.pt"
    runner = APP_ROOT / "tools" / "yolo_person_analysis.py"
    if not (COMFY_PYTHON_EXE.exists() and model.exists() and runner.exists()):
        return {}
    project_root = store.path(project_id)
    staging = project_root / ".staging"
    staging.mkdir(parents=True, exist_ok=True)
    request = {
        "model": str(model),
        "device": 0,
        "half": True,
        "imgsz": 1280,
        "pose_model": str(pose_model) if pose_model.exists() else None,
        "pose_imgsz": 1280,
        "birefnet_model": str(COMFY_MODELS_ROOT / "human_creator" / "triposplat" / "background_removal" / "birefnet.safetensors"),
        "triposplat_vendor": str(APP_ROOT / "vendor" / "triposplat"),
        "images": [
            {
                "id": record["id"],
                "path": str(project_root / "source_images" / record["filename"]),
                "mask_path": str(project_root / "masks" / f"{record['id']}.png"),
            }
            # A face close-up is valid evidence for the later face stage, but
            # it is not a failed full-body capture.  Sending it through the
            # full-person detector used to create misleading "no person" and
            # crop warnings and, worse, could overwrite its useful mask.
            for record in manifest["photos"]
            if record.get("included", True) and record.get("kind", "full_body") == "full_body"
        ],
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False, dir=staging) as stream:
        json.dump(request, stream)
        request_path = Path(stream.name)
    response_path = request_path.with_suffix(".result.json")
    environment = os.environ.copy()
    environment.update({
        "HF_HOME": str(APP_ROOT / ".cache" / "huggingface"),
        "TORCH_HOME": str(APP_ROOT / ".cache" / "torch"),
        "YOLO_CONFIG_DIR": str(APP_ROOT / ".cache" / "ultralytics"),
    })
    try:
        completed = subprocess.run(
            [str(COMFY_PYTHON_EXE), str(runner), "--request", str(request_path), "--response", str(response_path)],
            cwd=str(APP_ROOT), env=environment, capture_output=True, text=True, timeout=900, check=False,
        )
        if completed.returncode != 0 or not response_path.exists():
            return {"__error__": {"message": (completed.stderr or completed.stdout or "Person analysis failed")[-2000:]}}
        payload = json.loads(response_path.read_text(encoding="utf-8"))
        return {item["id"]: item for item in payload["images"]}
    finally:
        request_path.unlink(missing_ok=True)
        response_path.unlink(missing_ok=True)


def analyze_project(store: ProjectStore, project_id: str, deep: bool = False) -> dict[str, Any]:
    manifest = store.load(project_id)
    source_root = store.path(project_id) / "source_images"
    warning_counts: Counter[str] = Counter()
    hashes: list[tuple[str, str]] = []
    full_body_records = [
        record for record in manifest["photos"]
        if record.get("included", True) and record.get("kind", "full_body") == "full_body"
    ]
    face_records = [
        record for record in manifest["photos"]
        if record.get("included", True) and record.get("kind") == "face_detail"
    ]
    for record in manifest["photos"]:
        metrics = _image_metrics(source_root / record["filename"])
        if record.get("kind") == "face_detail":
            # Face detail has a different useful resolution threshold than a
            # full-body view.  Keep its quality signal, without claiming it
            # failed the body-capture contract.
            metrics["warnings"] = [
                item for item in metrics["warnings"] if item["code"] != "low_resolution"
            ]
            if min(metrics["width"], metrics["height"]) < 256:
                metrics["warnings"].append({
                    "code": "face_detail_low_resolution",
                    "severity": "warning",
                    "message": "Face detail shortest edge is below 256 px; identity refinement may be limited.",
                })
        record["analysis"] = metrics
        if record in full_body_records:
            hashes.append((record["id"], metrics["perceptual_hash"]))
            warning_counts.update(item["code"] for item in metrics["warnings"])
    deep_results = _run_person_analysis(store, project_id, manifest) if deep else {}
    deep_error = deep_results.get("__error__", {}).get("message")
    for record in full_body_records:
        result = deep_results.get(record["id"])
        if not result:
            record["analysis"]["detector_status"] = "failed" if deep_error else "not_run"
            continue
        record["analysis"]["detector_status"] = "complete"
        record["analysis"]["person"] = result
        extra = record["analysis"]["warnings"]
        if result.get("person_count", 0) == 0:
            extra.append({"code": "no_person", "severity": "warning", "message": "No full person was detected."})
            warning_counts["no_person"] += 1
        elif result["person_count"] > 1:
            extra.append({"code": "multiple_people", "severity": "warning", "message": f"{result['person_count']} people were detected."})
            warning_counts["multiple_people"] += 1
        selected = result.get("selected")
        if selected:
            left, top, right, bottom = selected["box_xyxy"]
            person_height = (bottom - top) / record["analysis"]["height"]
            record["analysis"]["person_height_fraction"] = round(float(person_height), 4)
            if person_height < 0.55:
                extra.append({"code": "person_too_small", "severity": "warning", "message": "Person occupies less than 55% of image height."})
                warning_counts["person_too_small"] += 1
        pose = result.get("pose")
        if pose:
            record["analysis"]["pose"] = pose
        mask_path = store.path(project_id) / "masks" / f"{record['id']}.png"
        if selected and mask_path.exists():
            image = cv2.imread(str(source_root / record["filename"]), cv2.IMREAD_GRAYSCALE)
            mask_image = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            left, top, right, bottom = [int(round(value)) for value in selected["box_xyxy"]]
            left, top = max(0, left), max(0, top)
            right, bottom = min(image.shape[1], right), min(image.shape[0], bottom)
            crop = image[top:bottom, left:right]
            crop_mask = mask_image[top:bottom, left:right]
            if crop.size and crop_mask.size:
                foreground = np.where(crop_mask > 0, crop, 0)
                record["analysis"]["perceptual_hash"] = _dhash(foreground)
        mask = result.get("mask")
        if mask and (mask["touches_top"] or mask["touches_bottom"]):
            extra.append({"code": "vertical_crop_risk", "severity": "warning", "message": "Person mask touches the top or bottom edge; head or feet may be cut off."})
            warning_counts["vertical_crop_risk"] += 1
        if mask_path.exists():
            gray = cv2.imread(str(source_root / record["filename"]), cv2.IMREAD_GRAYSCALE)
            foreground_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
            if foreground_mask.any():
                values = gray[foreground_mask].astype(np.float32) / 255.0
                extra[:] = [item for item in extra if item["code"] not in {"overexposed", "underexposed", "highlight_clipping", "shadow_clipping"}]
                record["analysis"]["foreground_luminance_median"] = round(float(np.median(values)), 4)
                record["analysis"]["foreground_clipped_dark_fraction"] = round(float(np.mean(values <= .01)), 4)
                record["analysis"]["foreground_clipped_bright_fraction"] = round(float(np.mean(values >= .99)), 4)
    hashes = [(record["id"], record["analysis"]["perceptual_hash"]) for record in full_body_records]
    duplicate_ids: set[str] = set()
    for index, (left_id, left_hash) in enumerate(hashes):
        for right_id, right_hash in hashes[index + 1:]:
            if _hamming_hex(left_hash, right_hash) <= 4:
                duplicate_ids.add(right_id)
    for record in full_body_records:
        if record["id"] in duplicate_ids:
            record["analysis"]["warnings"].append({"code": "near_duplicate", "severity": "warning", "message": "This appears to duplicate another photograph."})
            warning_counts["near_duplicate"] += 1
    distinct = len(full_body_records) - len(duplicate_ids)
    angle_count = len({item["angle"] for item in full_body_records if item.get("angle") not in (None, "unknown")})
    warning_counts = Counter(
        item["code"] for record in full_body_records for item in record["analysis"]["warnings"]
    )
    quality, reasons = _dataset_quality(len(full_body_records), distinct, warning_counts, angle_count, deep_complete=deep and not deep_error)
    if deep_error:
        reasons.append("Person segmentation could not run; inspect the project log/backend status.")
    manifest["quality"] = {"label": quality, "reasons": reasons, "metrics": {"photo_count": len(full_body_records), "face_detail_count": len(face_records), "distinct_count": distinct, "identified_angle_bins": angle_count, "warning_counts": dict(warning_counts), "deep_analysis": "failed" if deep_error else ("complete" if deep else "not_run")}}
    manifest["stages"]["analyze_photos"] = {"status": "complete", "completed_at": utc_now(), "quality": quality}
    manifest["status"] = "analyzed"
    store.save(manifest)
    return manifest
