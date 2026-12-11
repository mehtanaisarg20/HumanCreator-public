@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup.ps1" %*
if errorlevel 1 (
    echo Setup failed. Read the error above.
    pause
    exit /b 1
)
pause
exit /b 0
