@echo off
setlocal
set "APP_ROOT=G:\softwares\Codex StyleGan\HumanCreator"
set "G_PACKAGES=/mnt/g/softwares/Codex StyleGan/HumanCreator/vendor/lhm_plusplus/python_packages"
echo Legacy LHM++ Motion/Video Tester
echo =================================
echo This is the upstream motion-render demo, not the static Photo-to-3D troubleshooter.
echo Local URL: http://127.0.0.1:7865
if not exist "%APP_ROOT%\.cache\tmp" mkdir "%APP_ROOT%\.cache\tmp"
if not exist "%APP_ROOT%\.cache\gradio" mkdir "%APP_ROOT%\.cache\gradio"
wsl.exe -d LHM-Ubuntu --cd "/mnt/g/softwares/Codex StyleGan/HumanCreator/vendor/lhm_plusplus" -- env "PYTHONPATH=%G_PACKAGES%" "GRADIO_SERVER_PORT=7865" "GRADIO_TEMP_DIR=/mnt/g/softwares/Codex StyleGan/HumanCreator/.cache/gradio" "TMPDIR=/mnt/g/softwares/Codex StyleGan/HumanCreator/.cache/tmp" "TMP=/mnt/g/softwares/Codex StyleGan/HumanCreator/.cache/tmp" "TEMP=/mnt/g/softwares/Codex StyleGan/HumanCreator/.cache/tmp" "HF_HOME=/mnt/g/softwares/Codex StyleGan/HumanCreator/.cache/huggingface" "TORCH_HOME=/mnt/g/softwares/Codex StyleGan/HumanCreator/.cache/torch" "XDG_CACHE_HOME=/mnt/g/softwares/Codex StyleGan/HumanCreator/.cache/xdg" "U2NET_HOME=/mnt/g/softwares/Codex StyleGan/HumanCreator/.cache/rembg" "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128" "CUDA_MODULE_LOADING=LAZY" "LHM_LOW_VRAM=1" /opt/lhmpp/venv/bin/python app.py --model_name LHMPP-700M-PixelShuffle --gs
if errorlevel 1 (
    echo [FAIL] Legacy motion tester stopped with an error.
    pause
    exit /b 1
)
echo [SUCCESS] Legacy motion tester stopped normally.
pause
exit /b 0
