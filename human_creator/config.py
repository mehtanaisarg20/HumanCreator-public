import os
import sys
import shutil
from pathlib import Path


APP_ROOT = Path(os.environ.get("HUMANCREATOR_ROOT", Path(__file__).resolve().parent.parent)).resolve()
PROJECTS_ROOT = APP_ROOT / "projects"
CACHE_ROOT = APP_ROOT / ".cache"
WEB_ROOT = APP_ROOT / "web"
COMFY_MODELS_ROOT = Path(os.environ.get("HUMANCREATOR_MODELS", APP_ROOT / "models"))
BLENDER_EXE = Path(os.environ.get("HUMANCREATOR_BLENDER", shutil.which("blender") or APP_ROOT / "vendor/blender/blender.exe"))
PYTHON_EXE = Path(os.environ.get("HUMANCREATOR_PYTHON", sys.executable))
COMFY_PYTHON_EXE = Path(os.environ.get("HUMANCREATOR_COMFY_PYTHON", sys.executable))
MESHROOM_ROOT = Path(os.environ.get("HUMANCREATOR_MESHROOM", APP_ROOT / "vendor/meshroom"))
COLMAP_ROOT = Path(os.environ.get("HUMANCREATOR_COLMAP", APP_ROOT / "vendor/colmap"))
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
