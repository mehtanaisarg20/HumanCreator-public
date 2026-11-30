"""Download the pinned public checkpoint, or import verified local files.

Run --cache-root PATH to reuse an existing checkout. Priors are manual imports
because their original upstream revision and redistribution permissions vary.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from urllib.parse import quote

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache-root', type=Path)
    parser.add_argument('--download-checkpoint', action='store_true', help='Downloads approximately 5.3 GB; verify license first')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / 'models_manifest.json').read_text())
    missing = []
    for spec in manifest['files']:
        dest = root / spec['destination']
        if dest.is_file() and digest(dest) == spec['sha256']:
            continue
        source = args.cache_root / spec['destination'] if args.cache_root else None
        if source and source.is_file() and digest(source) == spec['sha256']:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
            continue
        marker = 'Damo_XR_Lab/LHMPP-700M-PixelShuffle/'
        if args.download_checkpoint and marker in spec['destination']:
            filename = spec['destination'].split(marker, 1)[1]
            url = ('https://www.modelscope.cn/models/Damo_XR_Lab/LHMPP-700M-PixelShuffle/resolve/'
                   + manifest['checkpoint']['revision'] + '/' + quote(filename, safe='/'))
            dest.parent.mkdir(parents=True, exist_ok=True)
            partial = dest.with_name(dest.name + '.part')
            subprocess.run(['curl', '--fail', '--location', '--retry', '3', '--continue-at', '-', '--output', str(partial), url], check=True)
            if digest(partial) != spec['sha256']:
                raise SystemExit('Checksum mismatch: ' + str(partial))
            partial.replace(dest)
        else:
            missing.append(spec['destination'])
    if missing:
        raise SystemExit('Manual import required for:\n' + '\n'.join(missing))
    print('All manifest files verified')
if __name__ == '__main__':
    main()
