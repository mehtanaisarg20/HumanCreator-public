# Packaging comparison and scope

Official LHM++ installs CUDA/PyTorch extensions and prior models separately
(https://github.com/aigc3d/LHM-plusplus/blob/main/INSTALL.md).
GAGAvatar similarly separates its conda environment, renderer and assets
(https://github.com/xg-chu/GAGAvatar).
TRELLIS provides optional dependency groups for training and demo components
(https://github.com/microsoft/TRELLIS/blob/main/setup.sh).
Small Git checkouts do not measure the final installed GPU environment.

HumanCreator's Windows application environment now excludes unused MediaPipe,
its second OpenCV distribution, matplotlib and scikit-image. Its complete
Windows dependency set is pinned in requirements-windows.lock.txt. CUDA stays
in a separately configured Linux backend; the large historical Linux snapshot
is not a claim of minimal dependencies. It still needs a tested inference-only
environment before its size can safely be reduced further.

Paths for optional binaries are configurable, with project-local defaults.
Set HUMANCREATOR_WSL_DISTRO and HUMANCREATOR_WSL_PYTHON for your own WSL runtime.
Use install.bat or scripts/setup.ps1 -Python PATH_TO_PYTHON310. The Python flag
is only needed if Python 3.10 is not your default interpreter.
