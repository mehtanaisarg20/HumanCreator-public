param([string]$Python = '', [switch]$VerifyOnly)
$ErrorActionPreference = 'Stop'
$appRoot = Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $appRoot
$env:PIP_CACHE_DIR = Join-Path $appRoot '.cache/pip'
$env:npm_config_cache = Join-Path $appRoot '.cache/npm'
$venvPython = Join-Path $appRoot 'venv/Scripts/python.exe'
if (-not $VerifyOnly) {
    if (-not (Test-Path -LiteralPath $venvPython)) {
        if (-not $Python) {
            if (Test-Path 'G:/Python310/python.exe') { $Python = 'G:/Python310/python.exe' }
            else { $Python = (Get-Command python -ErrorAction Stop).Source }
        }
        & $Python -c 'import sys; assert sys.version_info[:2] == (3,10), "Python 3.10 required; supply -Python path"'
        if ($LASTEXITCODE) { throw 'Install Python 3.10 or supply -Python.' }
        & $Python -m venv (Join-Path $appRoot 'venv')
        if ($LASTEXITCODE) { throw 'Virtual environment creation failed.' }
    }
    & $venvPython -m pip install --disable-pip-version-check -r requirements-windows.lock.txt
    if ($LASTEXITCODE) { throw 'Python dependency installation failed.' }
    $npm = (Get-Command npm.cmd -ErrorAction Stop).Source
    & $npm ci --ignore-scripts --no-audit --no-fund
    if ($LASTEXITCODE) { throw 'Viewer installation failed.' }
}
& $venvPython -c 'from human_creator.server import app; from human_creator.config import APP_ROOT; print("Application imports:", APP_ROOT, "routes:", len(app.routes))'
if ($LASTEXITCODE) { throw 'Application import failed.' }
Write-Host 'Application ready. Run run.bat. GPU reconstruction additionally requires docs/REPRODUCIBILITY.md.'
