# LHM++ reconstruction installation

Status: partial verification. This procedure is not yet a proven fresh-machine GPU installation.

Upstream: https://github.com/aigc3d/LHM-plusplus at
`906b5d9fb967ab42efb92f6fa55bf22cac86b653`.
The original local vendor tree had no Git metadata; its historical base revision
is unknown. `backend_source/lhm_plusplus` preserves source used by HumanCreator,
including low-VRAM inference and Gaussian export. This is an overlay onto the
pinned upstream, not a claim that the original tree came from that revision.
Upstream Apache-2.0, NVIDIA and weight-specific notices are retained.

1. Install Windows WSL2 and an NVIDIA driver supporting CUDA 12.1 in WSL.
2. Provision an Ubuntu distribution named `LHM-Ubuntu` with Python 3.10.
3. Run `python scripts/setup_lhm.py` from the Windows checkout.
4. Inside WSL, create `/opt/lhmpp/venv` using Python 3.10.
5. Install the packages in `requirements-lhm.lock.txt`. GPU wheels require
   `--extra-index-url https://download.pytorch.org/whl/cu121` and torch-scatter
   wheels from `https://data.pyg.org/whl/torch-2.3.0+cu121.html`.
   PyTorch3D 0.7.6 requires the upstream py310_cu121_pyt230 wheel index.
   Some source extensions require a CUDA toolkit, compiler and Ninja. Installing
   this full environment is not yet automated or validated on a clean machine.
6. Download the checkpoint `3DAIGC/LHMPP-700M-PixelShuffle` and priors
   `3DAIGC/LHMPP-Prior` from Hugging Face under their respective licenses.
   Checkpoint goes in `vendor/lhm_plusplus/pretrained_models/Damo_XR_Lab/LHMPP-700M-PixelShuffle/`.
   Priors must populate `pretrained_models/human_model_files`, `voxel_grid`,
   `dense_sample_points` and other upstream prior paths. Follow upstream
   `scripts/download_pretrained_models.py` for the directory mapping.
   Restricted SMPL-X/FLAME assets require the provider's user agreement;
   personal images are imported through the application and are never bundled.

The captured package list records the working runtime, including direct URLs
and extension commits. It is an environment snapshot, not a universal solver
lock. Do not install it over a known-working environment.

## Verification performed

The isolated checkout at `G:/HumanCreator-clean-lhm-check` retrieved upstream
and applied the overlay successfully. Its inference CLI imported successfully
using the existing `/opt/lhmpp/venv`. All 17 recorded cached model files passed
SHA-256 verification. No fresh GPU environment installation or end-to-end
reconstruction was performed for this change. CI performs source checks only.

`python scripts/download_models.py --cache-root OTHER_CHECKOUT` imports only
hash-verified assets. This copies files and requires additional space.
`--download-checkpoint` opts into the approximately 5.3 GB checkpoint download
from the recorded ModelScope revision; interrupted transfers use curl resume
and each file is verified before installation. This network path is untested.
Priors still require manual import; exact relative filenames and expected hashes
are listed in `models_manifest.json`. The recorded working distribution was
Ubuntu 24.04 LTS. Python 3.10 must be supplied separately before running
`bash scripts/setup_wsl.sh`; the system's default Python 3.12 is incompatible.
The WSL setup script is provided but has not been run on a fresh distribution.
