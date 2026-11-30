from pathlib import Path


APP_ROOT = Path(r"G:\softwares\Codex StyleGan\HumanCreator")
PROJECTS_ROOT = APP_ROOT / "projects"
CACHE_ROOT = APP_ROOT / ".cache"
WEB_ROOT = APP_ROOT / "web"
COMFY_MODELS_ROOT = Path(r"G:\softwares\Codex StyleGan\Comfyui\models")
BLENDER_EXE = Path(r"G:\softwares\Blender\blender.exe")
PYTHON_EXE = Path(r"G:\Python310\python.exe")
COMFY_PYTHON_EXE = Path(r"G:\softwares\Codex StyleGan\Comfyui\.venv\Scripts\python.exe")
MESHROOM_ROOT = Path(r"G:\softwares\Meshroom")
COLMAP_ROOT = Path(r"G:\softwares\COLMAP")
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
