"""Capture file hashes and relative destinations without copying model data."""
import hashlib
import json
from pathlib import Path
root = Path(__file__).resolve().parents[1]
base = root / 'vendor/lhm_plusplus/pretrained_models'
items = []
for area in ('Damo_XR_Lab/LHMPP-700M-PixelShuffle', 'human_model_files', 'voxel_grid', 'dense_sample_points'):
    for path in (base / area).rglob('*'):
        if not path.is_file() or '.git' in path.parts:
            continue
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for data in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(data)
        items.append({'destination': path.relative_to(root).as_posix(), 'bytes': path.stat().st_size, 'sha256': digest.hexdigest()})
manifest = {'checkpoint': {'source': 'https://www.modelscope.cn/models/Damo_XR_Lab/LHMPP-700M-PixelShuffle', 'revision': '5f1c4274068e11b93721219618d36594b6087cb6', 'license': 'CC-BY-NC-4.0'}, 'priors': {'source': 'https://huggingface.co/3DAIGC/LHMPP-Prior', 'revision': None, 'installation': 'Manual, upstream prior installer; SMPL-X/FLAME terms apply. Source revision was not retained locally.'}, 'files': items}
(root / 'models_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print(len(items), 'model files hashed')
