@echo off
setlocal
set "APP_ROOT=G:\softwares\Codex StyleGan\HumanCreator"
set "VENV=%APP_ROOT%\venv"
set "PIP_CACHE_DIR=%APP_ROOT%\.cache\pip"
set "HF_HOME=%APP_ROOT%\.cache\huggingface"
set "TORCH_HOME=%APP_ROOT%\.cache\torch"
set "XDG_CACHE_HOME=%APP_ROOT%\.cache"
set "TEMP=%APP_ROOT%\.cache\temp"
set "TMP=%APP_ROOT%\.cache\temp"
set "HUMANCREATOR_RUNTIME_ROOT=%APP_ROOT%\.runtime"

echo HumanCreator Owned-Process Shutdown
echo ===================================
if not exist "%VENV%\Scripts\python.exe" (
    powershell -NoProfile -Command "Write-Host '[FAIL] HumanCreator is not installed. Run install.bat first.' -ForegroundColor Red"
    pause
    exit /b 1
)

if not exist "%TEMP%" mkdir "%TEMP%" >nul 2>&1
cd /d "%APP_ROOT%"
"%VENV%\Scripts\python.exe" -m human_creator.runtime_supervisor --stop --confirm-active
if errorlevel 1 (
    powershell -NoProfile -Command "Write-Host '[FAIL] Some recorded HumanCreator processes could not be stopped safely.' -ForegroundColor Red"
    pause
    exit /b 1
)

powershell -NoProfile -Command "Write-Host '[SUCCESS] Recorded HumanCreator processes stopped.' -ForegroundColor Green"
pause
exit /b 0
