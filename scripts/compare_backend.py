"""Compare preserved source with the pinned upstream checkout."""
import hashlib
import json
from pathlib import Path
root = Path(__file__).resolve().parents[1]
local = root / 'backend_source/lhm_plusplus'
upstream = root / '.cache/lhm-upstream-reference'
changes = []
for spec in json.loads((local / 'source_inventory.json').read_text()):
    other = upstream / spec['path']
    if not other.is_file():
        changes.append({'path': spec['path'], 'status': 'local_only'})
    elif hashlib.sha256(other.read_bytes()).hexdigest() != spec['sha256']:
        changes.append({'path': spec['path'], 'status': 'modified'})
(local / 'changes_from_upstream.json').write_text(json.dumps(changes, indent=2))
print(len(changes), 'files differ from pinned upstream')
