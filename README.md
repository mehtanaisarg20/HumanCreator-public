# HumanCreator

## Portable application setup

Clone into any writable directory. Install Python 3.10 and Node.js, then run
`install.bat`. If your default Python is newer, run
`powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 -Python "PATH_TO_PYTHON310"`.
Launch with `run.bat`. Windows dependencies are locked in
`requirements-windows.lock.txt`; GPU reconstruction uses the separate backend
described below. See [packaging comparison](docs/PACKAGING_COMPARISON.md).
Optional tool paths and the WSL distribution/interpreter are configurable via
`HUMANCREATOR_*` environment variables in `human_creator/config.py` and
`human_creator/diagnostics.py`. No ComfyUI installation is required to launch.

Backend source preservation, the captured Linux package lock, verified model
file manifest and installation status are documented in
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

> Development snapshot: the current Windows launchers and some paths are specific
> to the original machine. A fresh clone is not yet a complete installation.
> Reconstruction requires separately installed LHM++ source, its checkpoint,
> human-model priors and a compatible WSL/CUDA Python environment; those assets,
> along with optional GAGAvatar and MHR models, are not included. Consult the
> upstream model providers for downloads, access conditions and licenses. The
> experimental setup scripts are also excluded from this initial snapshot.
> Do not expect photo-to-model reconstruction to work after cloning alone.

The Windows application dependencies can be installed by running `install.bat`
from the checkout and started with `run.bat`. Python and Node.js must already be
installed; the installer first checks the existing G: installations, then PATH.
The Python requirements pin direct dependencies; transitive dependencies are not
locked. Backend installation, CUDA inference, and a complete fresh installation
remain unverified. The LHM++ checkpoint is published at
https://huggingface.co/3DAIGC/LHMPP-700M-PixelShuffle and its priors at
https://huggingface.co/3DAIGC/LHMPP-Prior. License and gated-asset terms apply.
The modified LHM++ code and WSL environment used here are not yet packaged;
downloading these weights alone will not make reconstruction work.
`HUMANCREATOR_MODELS`, `HUMANCREATOR_COLMAP`, `HUMANCREATOR_BLENDER`,
`HUMANCREATOR_MESHROOM`, and `HUMANCREATOR_COMFY_PYTHON` override local paths.

Local, reconstruction-first desktop application for turning multiple
photographs of one person into a textured, rigged, poseable 3D character.

## Current implementation status

The measured baseline and optional Enhanced Surface path are end to end: local photo analysis and masks,
calibrated COLMAP cameras, a joint multi-view MHR proportion/pose fit, calibrated
exposure-matched 2K texture projection, the released 126-bone MHR rig and skin
weights, GLB export, and independent pygltflib plus Blender reload/deformation
validation. The desktop viewer automatically opens a validated project export
and supports bone rotation, joint limits, pose presets, skeleton visibility,
and textured/solid/wireframe views.

Enhanced Surface combines the animation-safe MHR body with calibrated observed
garment and head-volume layers, transfers skin weights, canonicalizes them with
inverse skinning, and executes a nine-pose validation battery. On the 60-camera
DNA benchmark it raises mean silhouette IoU from 0.307 to 0.779. It remains an
experimental mode: loose cloth still drags under large hip/knee bends and face
refinement is not addressed. See `docs\ENHANCED_SURFACE_MILESTONE.md` and
`docs\BENCHMARKS.md`.

## Setup and run

1. Run `G:\softwares\Codex StyleGan\HumanCreator\install.bat`.
2. Run `G:\softwares\Codex StyleGan\HumanCreator\run.bat`.
3. The native window uses the local service at `http://127.0.0.1:7863`.

Use Model Manager in the lower-left sidebar to inspect installed status, size,
backend role, license, restrictions, and supported install/remove actions.

All Python, npm, Hugging Face, and Torch caches are explicitly redirected under
the application directory on `G:`. Projects are stored in
`G:\softwares\Codex StyleGan\HumanCreator\projects`.

## Command line checks

After installation:

```powershell
G:\softwares\Codex StyleGan\HumanCreator\venv\Scripts\python.exe -m human_creator.cli backends
G:\softwares\Codex StyleGan\HumanCreator\venv\Scripts\python.exe -m unittest discover -s G:\softwares\Codex StyleGan\HumanCreator\tests -v
```
