@echo off
setlocal EnableExtensions EnableDelayedExpansion
set "APP_ROOT=%~dp0."
set "PYTHON=G:\Python310\python.exe"
set "VENV=%APP_ROOT%\venv"
set "PIP_CACHE_DIR=%APP_ROOT%\.cache\pip"
set "npm_config_cache=%APP_ROOT%\.cache\npm"
set "NODE=G:\softwares\nodejs\node.exe"
set "NPM=G:\softwares\nodejs\npm.cmd"
if not exist "%PYTHON%" for /f "delims=" %%P in ('where python 2^>nul') do if not exist "%PYTHON%" set "PYTHON=%%P"
if not exist "%NPM%" for /f "delims=" %%P in ('where npm.cmd 2^>nul') do if not exist "%NPM%" set "NPM=%%P"

echo HumanCreator Setup
echo ==================

if not exist "%PYTHON%" (
    powershell -NoProfile -Command "Write-Host '[FAIL] Python not found at %PYTHON%' -ForegroundColor Red"
    pause
    exit /b 1
)

if exist "%VENV%\Scripts\activate.bat" (
    echo [OK] venv already exists, skipping creation
) else (
    echo Creating isolated venv at %VENV%...
    "%PYTHON%" -m venv "%VENV%"
    if errorlevel 1 (
        powershell -NoProfile -Command "Write-Host '[FAIL] Could not create the HumanCreator venv.' -ForegroundColor Red"
        pause
        exit /b 1
    )
)

call "%VENV%\Scripts\activate.bat"
if errorlevel 1 (
    powershell -NoProfile -Command "Write-Host '[FAIL] Could not activate the HumanCreator venv.' -ForegroundColor Red"
    pause
    exit /b 1
)

echo Checking pinned Python dependencies...
for /f "usebackq tokens=*" %%L in ("%APP_ROOT%\requirements.txt") do (
    for /f "tokens=1 delims==" %%P in ("%%L") do (
    "%VENV%\Scripts\python.exe" -m pip show "%%P" >nul 2>&1
    if errorlevel 1 (
        echo Installing %%L...
        "%VENV%\Scripts\python.exe" -m pip install "%%L" --quiet
        if errorlevel 1 (
            powershell -NoProfile -Command "Write-Host '[FAIL] Dependency installation failed for %%P.' -ForegroundColor Red"
            pause
            exit /b 1
        )
    ) else (
        echo [OK] %%P already installed
    )
    )
)

if not exist "%NODE%" if not exist "%NPM%" (
    powershell -NoProfile -Command "Write-Host '[FAIL] Node.js was not found on G:.' -ForegroundColor Red"
    pause
    exit /b 1
)

if exist "%APP_ROOT%\node_modules\three\build\three.module.js" (
    echo [OK] Three.js already installed
) else (
    echo Installing pinned Three.js viewer dependency...
    call "%NPM%" install --prefix "%APP_ROOT%" --ignore-scripts --no-audit --no-fund
    if errorlevel 1 (
        powershell -NoProfile -Command "Write-Host '[FAIL] Three.js installation failed.' -ForegroundColor Red"
        pause
        exit /b 1
    )
)

echo Application dependencies installed. Reconstruction backends require separate setup; see README.md.

"%VENV%\Scripts\python.exe" -m pip check
if errorlevel 1 (
    powershell -NoProfile -Command "Write-Host '[FAIL] Installed Python dependencies are inconsistent.' -ForegroundColor Red"
    pause
    exit /b 1
)

powershell -NoProfile -Command "Write-Host '[SUCCESS] HumanCreator setup complete.' -ForegroundColor Green"
pause
exit /b 0
