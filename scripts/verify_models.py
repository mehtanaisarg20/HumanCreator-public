"""Verify imported/cached weights using the recorded manifest. Never download."""
import hashlib
import json
import sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
manifest = json.loads((root / 'models_manifest.json').read_text())
failed = []
for spec in manifest['files']:
    path = root / spec['destination']
    if not path.is_file() or path.stat().st_size != spec['bytes']:
        failed.append(spec['destination'])
        continue
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(data)
    if digest.hexdigest() != spec['sha256']:
        failed.append(spec['destination'])
print(json.dumps({'checked': len(manifest['files']), 'missing_or_invalid': failed}, indent=2))
sys.exit(bool(failed))
