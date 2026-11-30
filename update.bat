@echo off
setlocal
set "APP_ROOT=G:\softwares\Codex StyleGan\HumanCreator"
set "VENV=%APP_ROOT%\venv"
set "PIP_CACHE_DIR=%APP_ROOT%\.cache\pip"
set "npm_config_cache=%APP_ROOT%\.cache\npm"
set "NPM=G:\softwares\nodejs\npm.cmd"

if not exist "%VENV%\Scripts\python.exe" (
    powershell -NoProfile -Command "Write-Host '[FAIL] HumanCreator is not installed. Run install.bat first.' -ForegroundColor Red"
    pause
    exit /b 1
)

echo Updating HumanCreator to the pinned dependency set...
"%VENV%\Scripts\python.exe" -m pip install -r "%APP_ROOT%\requirements.txt" --upgrade --quiet
if errorlevel 1 (
    powershell -NoProfile -Command "Write-Host '[FAIL] Python dependency update failed.' -ForegroundColor Red"
    pause
    exit /b 1
)

call "%NPM%" install --prefix "%APP_ROOT%" --ignore-scripts --no-audit --no-fund
if errorlevel 1 (
    powershell -NoProfile -Command "Write-Host '[FAIL] Viewer dependency update failed.' -ForegroundColor Red"
    pause
    exit /b 1
)

powershell -NoProfile -Command "Write-Host '[SUCCESS] HumanCreator dependencies match the pinned versions.' -ForegroundColor Green"
pause
exit /b 0
