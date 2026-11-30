from __future__ import annotations

from typing import Any


def pose_disagrees_with_mask(selected: dict[str, Any] | None, pose: dict[str, Any] | None) -> bool:
    """Return true when an object mask clearly covers only part of a posed body.

    Object-trained segmenters can mistake a large garment for the complete
    person.  The pose detector supplies an independent full-body extent, so a
    large vertical disagreement is a measurable reason to request a stronger
    portrait matting fallback.
    """
    if not selected or not pose:
        return False
    selected_box, pose_box = selected["box_xyxy"], pose["box_xyxy"]
    selected_height = float(selected_box[3]) - float(selected_box[1])
    pose_height = float(pose_box[3]) - float(pose_box[1])
    return pose_height > 0 and selected_height < pose_height * 0.80
