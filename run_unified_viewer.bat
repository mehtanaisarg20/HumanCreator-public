@echo off
setlocal
set "APP_ROOT=G:\softwares\Codex StyleGan\HumanCreator"
set "SCENE=/mnt/g/softwares/Codex StyleGan/HumanCreator/projects/supplied-ai-woman-close-clothing/previews/head_integration/unified_scene_v128_midneck/unified_scene.pt"
set "REPO=/mnt/g/softwares/Codex StyleGan/HumanCreator/vendor/gagavatar"

echo HumanCreator Frozen 3D Scene Viewer
echo ===================================
echo Local URL: http://127.0.0.1:7864
echo Drag to orbit. Shift/right-drag to pan. Mouse wheel to zoom.
echo.

wsl.exe -d LHM-Ubuntu --cd "/mnt/g/softwares/Codex StyleGan/HumanCreator/tools" -- env "PYTHONPATH=/mnt/g/softwares/Codex StyleGan/HumanCreator/vendor/gagavatar" /opt/lhmpp/venv/bin/python serve_unified_scene.py --repo "%REPO%" --scene "%SCENE%" --port 7864
if errorlevel 1 (
    echo.
    echo [FAIL] The frozen-scene viewer stopped with an error.
    pause
    exit /b 1
)

echo.
echo [SUCCESS] The frozen-scene viewer stopped normally.
pause
exit /b 0
