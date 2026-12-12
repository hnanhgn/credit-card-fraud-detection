# Run from PowerShell. New files and downloads stay on the project drive.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$venv = Join-Path $root '.venv'
$python = Join-Path $venv 'Scripts\python.exe'
$env:TEMP = (New-Item -ItemType Directory -Path (Join-Path $venv 'tmp') -Force).FullName
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = (New-Item -ItemType Directory -Path (Join-Path $venv 'pip-cache') -Force).FullName
$env:MPLCONFIGDIR = (New-Item -ItemType Directory -Path (Join-Path $venv 'mpl') -Force).FullName

if (-not (Test-Path -LiteralPath $python)) {
    python -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.11+ is required.' }
}
& $python -m pip install -e "${root}[notebooks,dev]"
if ($LASTEXITCODE -ne 0) { throw 'Could not install project dependencies.' }
& $python -m ipykernel install --sys-prefix --name fraud-s6e11 --display-name "Python (Fraud S6E11)"
if ($LASTEXITCODE -ne 0) { throw 'Could not register the project kernel.' }
