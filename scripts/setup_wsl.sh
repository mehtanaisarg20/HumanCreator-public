#!/usr/bin/env bash
# Run inside Ubuntu 24.04 LHM-Ubuntu, with Python 3.10 already installed.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
python310=${HUMANCREATOR_PYTHON310:-python3.10}
"$python310" -c 'import sys; assert sys.version_info[:2] == (3,10)'
sudo apt-get update
sudo apt-get install -y build-essential git ninja-build ffmpeg libgl1 libglib2.0-0
if [ ! -x /opt/lhmpp/venv/bin/python ]; then
  sudo mkdir -p /opt/lhmpp
  sudo chown "$(id -u):$(id -g)" /opt/lhmpp
  "$python310" -m venv /opt/lhmpp/venv
fi
/opt/lhmpp/venv/bin/python -m pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121
/opt/lhmpp/venv/bin/python -m pip install -r "$root/requirements-lhm.lock.txt" --extra-index-url https://download.pytorch.org/whl/cu121 -f https://data.pyg.org/whl/torch-2.3.0+cu121.html -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt230/download.html
/opt/lhmpp/venv/bin/python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
