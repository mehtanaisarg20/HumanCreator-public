@echo off
setlocal
set "APP_ROOT=%~dp0."
set "VENV=%APP_ROOT%\venv"
set "PIP_CACHE_DIR=%APP_ROOT%\.cache\pip"
set "HF_HOME=%APP_ROOT%\.cache\huggingface"
rem Use the shared vendor cache so direct runs cannot download a second copy of large checkpoints.
set "TORCH_HOME=%APP_ROOT%\vendor\cache\torch"
set "XDG_CACHE_HOME=%APP_ROOT%\.cache"
set "TEMP=%APP_ROOT%\.cache\temp"
set "TMP=%APP_ROOT%\.cache\temp"
set "HUMANCREATOR_RUNTIME_ROOT=%APP_ROOT%\.runtime"

if not exist "%VENV%\Scripts\python.exe" (
    powershell -NoProfile -Command "Write-Host '[FAIL] HumanCreator is not installed. Run install.bat first.' -ForegroundColor Red"
    pause
    exit /b 1
)

echo HumanCreator
echo ============
echo Preferred local URL: http://127.0.0.1:7863
echo If that port is busy, HumanCreator will print and open the next free URL.
echo Close the HumanCreator window to stop the application.
echo Use stop.bat from another terminal for a bounded owned-process shutdown.
echo.
cd /d "%APP_ROOT%"
if not exist "%TEMP%" mkdir "%TEMP%" >nul 2>&1
"%VENV%\Scripts\python.exe" "%APP_ROOT%\app.py"
if errorlevel 1 (
    powershell -NoProfile -Command "Write-Host '[FAIL] HumanCreator stopped with an error.' -ForegroundColor Red"
    pause
    exit /b 1
)

powershell -NoProfile -Command "Write-Host '[SUCCESS] HumanCreator closed normally.' -ForegroundColor Green"
pause
exit /b 0
