"""Retrieve pinned upstream and apply the recorded HumanCreator source overlay."""
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVISION = '906b5d9fb967ab42efb92f6fa55bf22cac86b653'
def main():
    dest = ROOT / 'vendor/lhm_plusplus'
    if dest.exists():
        raise SystemExit('Backend directory exists; preserving it. Use a clean clone for setup.')
    subprocess.run(['git', 'clone', '--no-checkout', 'https://github.com/aigc3d/LHM-plusplus', str(dest)], check=True)
    subprocess.run(['git', '-C', str(dest), 'checkout', REVISION], check=True)
    shutil.copytree(ROOT / 'backend_source/lhm_plusplus', dest, dirs_exist_ok=True)
    print('Pinned backend source installed. Next follow docs/REPRODUCIBILITY.md for WSL and models.')
if __name__ == '__main__':
    main()
