@echo off
setlocal EnableExtensions
set "HC_ROOT=%~dp0"
set "HC_PYTHON=%HC_ROOT%venv\Scripts\python.exe"
set "PYTHONPYCACHEPREFIX=%HC_ROOT%.cache\pycache"
set "PIP_CACHE_DIR=%HC_ROOT%.cache\pip"
set "HF_HOME=%HC_ROOT%.cache\huggingface"
rem Matches the reconstruction runtime's shared model cache; avoids duplicate checkpoint downloads.
set "TORCH_HOME=%HC_ROOT%vendor\cache\torch"
set "XDG_CACHE_HOME=%HC_ROOT%.cache"
set "TEMP=%HC_ROOT%.cache\temp"
set "TMP=%HC_ROOT%.cache\temp"
set "HUMANCREATOR_RUNTIME_ROOT=%HC_ROOT%.runtime"
set "GRADLE_USER_HOME=G:\AndroidSDK\gradle-cache"
set "ANDROID_HOME=G:\AndroidSDK"
set "ANDROID_SDK_ROOT=G:\AndroidSDK"

if /I "%~1"=="--remove-firewall" goto remove_firewall
if /I "%~1"=="--install-firewall" goto install_firewall
if not exist "%HC_PYTHON%" (
  echo First-time setup is required. Starting HumanCreator setup now...
  call "%HC_ROOT%install.bat"
  if errorlevel 1 exit /B 1
)

"%HC_PYTHON%" -c "import zeroconf, uvicorn" >nul 2>&1
if errorlevel 1 (
  echo Updating the local HumanCreator Python dependencies...
  "%HC_PYTHON%" -m pip install -r "%HC_ROOT%requirements.txt"
  if errorlevel 1 (
    echo HumanCreator dependencies could not be installed.
    pause
    exit /B 1
  )
)

if not exist "%HC_ROOT%node_modules\@mkkellogg\gaussian-splats-3d\build\gaussian-splats-3d.module.js" (
  echo The local interactive viewer files are missing. Starting HumanCreator setup now...
  call "%HC_ROOT%install.bat"
  if errorlevel 1 exit /B 1
)

echo.
echo HumanCreator Mobile Bridge
echo This shares HumanCreator only on your Private Wi-Fi or hotspot.
echo Starting the local API, reconstruction manager, saved-model viewer, and mobile bridge...
set /P HC_FIREWALL=Add/update the optional Private-network firewall rules now? [Y/n] 
if /I "%HC_FIREWALL%"=="" set "HC_FIREWALL=Y"
if /I "%HC_FIREWALL%"=="Y" call :elevated_install

pushd "%HC_ROOT%"
"%HC_PYTHON%" -m human_creator.mobile_bridge
set "HC_RESULT=%ERRORLEVEL%"
popd
if not "%HC_RESULT%"=="0" (
  echo.
  echo Mobile Bridge stopped with code %HC_RESULT%.
  echo If another HumanCreator window is open, close it first. Otherwise check the message above.
  pause
)
exit /B %HC_RESULT%

:elevated_install
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath '%~f0' -ArgumentList '--install-firewall' -Verb RunAs -Wait"
if errorlevel 1 echo Firewall approval was declined or unavailable. The bridge will still start; add the shown port manually if your phone cannot connect.
exit /B 0

:install-firewall
netsh advfirewall firewall delete rule name="HumanCreator Mobile Bridge TCP" >nul 2>&1
netsh advfirewall firewall delete rule name="HumanCreator Mobile Bridge mDNS" >nul 2>&1
netsh advfirewall firewall add rule name="HumanCreator Mobile Bridge TCP" dir=in action=allow program="%HC_PYTHON%" protocol=TCP localport=7863-7962 profile=private >nul
netsh advfirewall firewall add rule name="HumanCreator Mobile Bridge mDNS" dir=in action=allow program="%HC_PYTHON%" protocol=UDP localport=5353 profile=private >nul
echo Private-network HumanCreator Mobile Bridge firewall rules are installed.
exit /B 0

:remove_firewall
netsh advfirewall firewall delete rule name="HumanCreator Mobile Bridge TCP"
netsh advfirewall firewall delete rule name="HumanCreator Mobile Bridge mDNS"
echo Removed only the named HumanCreator Mobile Bridge firewall rules.
exit /B 0
