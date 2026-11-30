from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from pygltflib import GLTF2


def validate_glb(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"path": str(path), "valid": False, "errors": [], "metrics": {}}
    if not path.exists() or path.stat().st_size == 0:
        result["errors"].append("Export file does not exist or is empty.")
        return result
    try:
        model = GLTF2().load(str(path))
    except Exception as error:
        result["errors"].append(f"glTF parser could not load export: {error}")
        return result
    metrics = {
        "meshes": len(model.meshes or []),
        "materials": len(model.materials or []),
        "textures": len(model.textures or []),
        "skins": len(model.skins or []),
        "nodes": len(model.nodes or []),
        "animations": len(model.animations or []),
    }
    result["metrics"] = metrics
    for key in ("meshes", "materials", "textures", "skins"):
        if metrics[key] < 1:
            result["errors"].append(f"Export contains no {key}.")
    if model.skins:
        for index, skin in enumerate(model.skins):
            if not skin.joints:
                result["errors"].append(f"Skin {index} has no joints.")
            if skin.inverseBindMatrices is None:
                result["errors"].append(f"Skin {index} has no inverse bind matrices.")
    skinned_primitives = 0
    finite_attributes = True
    normalized_weight_rows = 0
    invalid_weight_rows = 0
    blob = model.binary_blob()
    component_dtype = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
    component_width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

    def accessor_array(index: int) -> np.ndarray | None:
        accessor = model.accessors[index]
        view = model.bufferViews[accessor.bufferView]
        dtype = component_dtype.get(accessor.componentType)
        width = component_width.get(accessor.type)
        if dtype is None or width is None or view.byteStride not in (None, np.dtype(dtype).itemsize * width):
            return None
        start = (view.byteOffset or 0) + (accessor.byteOffset or 0)
        return np.frombuffer(blob, dtype=dtype, count=accessor.count * width, offset=start).reshape(accessor.count, width)

    for mesh in model.meshes or []:
        for primitive in mesh.primitives or []:
            attributes = primitive.attributes
            if getattr(attributes, "JOINTS_0", None) is not None and getattr(attributes, "WEIGHTS_0", None) is not None:
                skinned_primitives += 1
                weights = accessor_array(attributes.WEIGHTS_0)
                if weights is not None:
                    sums = weights.astype(np.float64).sum(axis=1)
                    normalized_weight_rows += int(len(sums))
                    invalid_weight_rows += int(np.count_nonzero(~np.isfinite(sums) | (np.abs(sums - 1.0) > 2e-3)))
            for attribute_name in ("POSITION", "NORMAL", "TEXCOORD_0"):
                accessor_index = getattr(attributes, attribute_name, None)
                values = accessor_array(accessor_index) if accessor_index is not None else None
                if values is not None and not np.isfinite(values).all():
                    finite_attributes = False
    result["metrics"]["skinned_primitives"] = skinned_primitives
    if metrics["skins"] and skinned_primitives < 1:
        result["errors"].append("Skin exists but no mesh primitive has JOINTS_0 and WEIGHTS_0 attributes.")
    result["metrics"].update(finite_attributes=finite_attributes, normalized_weight_rows=normalized_weight_rows, invalid_weight_rows=invalid_weight_rows)
    if not finite_attributes:
        result["errors"].append("Mesh contains non-finite positions, normals, or UVs.")
    if normalized_weight_rows and invalid_weight_rows:
        result["errors"].append(f"{invalid_weight_rows} skin-weight rows are not normalized.")
    result["valid"] = not result["errors"]
    return result
