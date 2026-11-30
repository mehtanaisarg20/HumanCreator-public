"""Maintainer: preserve source only; never copy weights or examples."""
import hashlib
import json
import shutil
from pathlib import Path

root = Path(__file__).resolve().parents[1]
vendor = root / 'vendor/lhm_plusplus'
target = root / 'backend_source/lhm_plusplus'
inventory = []
for area in ('core', 'scripts/inference', 'configs', 'dnnlib', 'torch_utils', 'lib', 'engine/pose_estimation'):
    for source in (vendor / area).rglob('*'):
        if not source.is_file() or source.suffix not in {'.py', '.yaml', '.yml', '.json', '.cpp', '.cu', '.h', '.hpp', '.cuh'}:
            continue
        if '__pycache__' in source.parts or '.git' in source.parts:
            continue
        data = source.read_bytes()
        if len(data) > 2_000_000:
            continue
        relative = source.relative_to(vendor)
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        inventory.append({'path': relative.as_posix(), 'sha256': hashlib.sha256(data).hexdigest()})
for name in ('LICENSE', 'LICENSE_NVIDIA', 'LICENSE_WEIGHT'):
    shutil.copy2(vendor / name, target / name)
(target / 'source_inventory.json').write_text(json.dumps(inventory, indent=2))
print(len(inventory), 'source files preserved')
