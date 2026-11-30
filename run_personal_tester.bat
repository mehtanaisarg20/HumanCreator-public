@echo off
setlocal
set "APP_ROOT=G:\softwares\Codex StyleGan\HumanCreator"
set "PYTHON=%APP_ROOT%\venv\Scripts\python.exe"
echo HumanCreator Photo-to-3D Recovery Troubleshooter
echo =================================================
echo Local URL: http://127.0.0.1:7863/developer
echo.
if not exist "%PYTHON%" (
    echo [FAIL] Python not found at %PYTHON%
    pause
    exit /b 1
)
if not exist "%APP_ROOT%\venv\Scripts\activate.bat" (
    echo [FAIL] App environment is missing. Run install.bat first.
    pause
    exit /b 1
)
call "%APP_ROOT%\venv\Scripts\activate.bat"
start "" "http://127.0.0.1:7863/developer"
"%PYTHON%" -m uvicorn human_creator.server:app --host 127.0.0.1 --port 7863 --app-dir "%APP_ROOT%"
if errorlevel 1 (
    echo [FAIL] Recovery troubleshooter stopped with an error.
    pause
    exit /b 1
)
echo [SUCCESS] Recovery troubleshooter stopped normally.
pause
exit /b 0
