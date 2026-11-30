import os
import sys
from pathlib import Path


APP_ROOT = Path(os.environ.get("HUMANCREATOR_ROOT", Path(__file__).resolve().parent.parent)).resolve()
PROJECTS_ROOT = APP_ROOT / "projects"
CACHE_ROOT = APP_ROOT / ".cache"
WEB_ROOT = APP_ROOT / "web"
COMFY_MODELS_ROOT = Path(os.environ.get("HUMANCREATOR_MODELS", APP_ROOT.parent / "Comfyui" / "models"))
BLENDER_EXE = Path(os.environ.get("HUMANCREATOR_BLENDER", r"G:\softwares\Blender\blender.exe"))
PYTHON_EXE = Path(os.environ.get("HUMANCREATOR_PYTHON", sys.executable))
COMFY_PYTHON_EXE = Path(os.environ.get("HUMANCREATOR_COMFY_PYTHON", APP_ROOT.parent / "Comfyui" / ".venv" / "Scripts" / "python.exe"))
MESHROOM_ROOT = Path(os.environ.get("HUMANCREATOR_MESHROOM", r"G:\softwares\Meshroom"))
COLMAP_ROOT = Path(os.environ.get("HUMANCREATOR_COLMAP", r"G:\softwares\COLMAP"))
MHR_ASSETS_ROOT = COMFY_MODELS_ROOT / "human_creator" / "mhr" / "assets"
HOST = "127.0.0.1"
PORT = 7863

PROJECT_FOLDERS = (
    "source_images",
    "processed",
    "masks",
    "cameras",
    "reconstruction",
    "mesh",
    "textures",
    "rig",
    "previews",
    "exports",
    "logs",
    ".staging",
)
