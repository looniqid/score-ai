# Score-AI one-click launcher (Windows PowerShell 5.1 compatible).
# Starts the backend (uvicorn on port 8000) and the frontend (Vite dev server
# on port 5173) in separate titled PowerShell windows so their logs stay
# readable, then opens http://localhost:5173 unless -NoBrowser is set.
#
# Usage (from the repo root):
#   powershell -ExecutionPolicy Bypass -File .\start.ps1
#   powershell -ExecutionPolicy Bypass -File .\start.ps1 -NoBrowser
#
# Pre-flight: verifies backend\.venv and frontend\node_modules exist, warns
# when the repo-root .env is missing (AI features only), and skips either
# server when its port is already in use so repeated runs never spawn
# duplicate windows. This script never modifies any file (including .env).

param([switch]$NoBrowser)

$ErrorActionPreference = 'Stop'

$Root = $PSScriptRoot
$BackendDir = Join-Path $Root 'backend'
$FrontendDir = Join-Path $Root 'frontend'
$VenvPython = Join-Path $BackendDir '.venv\Scripts\python.exe'

function Write-Ok([string]$Message) { Write-Host $Message -ForegroundColor Green }
function Write-Info([string]$Message) { Write-Host $Message -ForegroundColor Cyan }
function Write-Problem([string]$Message) { Write-Host $Message -ForegroundColor Red }
function Write-Note([string]$Message) { Write-Host $Message -ForegroundColor Yellow }

# --- Pre-flight checks ------------------------------------------------------

if (-not (Test-Path -LiteralPath $VenvPython)) {
    Write-Problem 'ERROR: backend virtual environment not found.'
    Write-Problem ("Expected: " + $VenvPython)
    Write-Problem 'Create it first (see README.md > Setup > Backend):'
    Write-Problem '  cd backend'
    Write-Problem '  py -3.11 -m venv .venv'
    Write-Problem '  .\.venv\Scripts\Activate.ps1'
    Write-Problem '  python -m pip install -r requirements.txt'
    Write-Problem '  python -m pip install --no-deps basic-pitch==0.4.0'
    exit 1
}

if (-not (Test-Path -LiteralPath (Join-Path $FrontendDir 'node_modules'))) {
    Write-Problem 'ERROR: frontend dependencies are not installed.'
    Write-Problem ("Expected: " + (Join-Path $FrontendDir 'node_modules'))
    Write-Problem 'Install them first (see README.md > Setup > Frontend):'
    Write-Problem '  cd frontend'
    Write-Problem '  npm install'
    exit 1
}

$EnvFile = Join-Path $Root '.env'
if (-not (Test-Path -LiteralPath $EnvFile)) {
    Write-Note 'WARNING: no .env file at the repo root - AI arrangement features stay disabled.'
    Write-Note '         Copy .env.example to .env and fill in ILMU_API_KEY when you need them.'
}

function Test-PortInUse([int]$Port) {
    $Listeners = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    return ($null -ne $Listeners -and @($Listeners).Count -gt 0)
}

$BackendPort = 8000
$FrontendPort = 5173

$SkipBackend = $false
if (Test-PortInUse -Port $BackendPort) {
    Write-Note ("WARNING: port " + $BackendPort + " is already in use - the backend looks like it is already running. Skipping backend launch.")
    $SkipBackend = $true
}

$SkipFrontend = $false
if (Test-PortInUse -Port $FrontendPort) {
    Write-Note ("WARNING: port " + $FrontendPort + " is already in use - the frontend dev server looks like it is already running. Skipping frontend launch.")
    $SkipFrontend = $true
}

# --- Launch the servers in separate, titled windows --------------------------

# Embeds a path in a -Command string as a single-quoted PowerShell literal
# (any ' in the path is doubled, the PS escape for a literal quote), so repo
# paths containing quotes or spaces can never break the inner command.
function ConvertTo-CommandLiteral([string]$Value) {
    return ("'" + $Value.Replace("'", "''") + "'")
}

if (-not $SkipBackend) {
    # Relative venv path + explicit Set-Location: the child window ends up in
    # backend/ (where uvicorn can import app.main) regardless of where the
    # launcher itself was invoked from.
    $BackendCommand = "`$Host.UI.RawUI.WindowTitle = 'score-ai backend (uvicorn :8000)'; Set-Location -LiteralPath $(ConvertTo-CommandLiteral $BackendDir); & '.\.venv\Scripts\python.exe' -m uvicorn app.main:app --reload --port $BackendPort"
    Start-Process -FilePath 'powershell.exe' -WorkingDirectory $BackendDir -ArgumentList @('-NoExit', '-Command', $BackendCommand)
    Write-Ok 'Backend starting in a new window (uvicorn on port 8000).'
}

if (-not $SkipFrontend) {
    $FrontendCommand = "`$Host.UI.RawUI.WindowTitle = 'score-ai frontend (vite :5173)'; Set-Location -LiteralPath $(ConvertTo-CommandLiteral $FrontendDir); npm run dev"
    Start-Process -FilePath 'powershell.exe' -WorkingDirectory $FrontendDir -ArgumentList @('-NoExit', '-Command', $FrontendCommand)
    Write-Ok 'Frontend starting in a new window (Vite on port 5173).'
}

# --- Open the app ------------------------------------------------------------

if ($NoBrowser) {
    Write-Info 'Browser launch suppressed (-NoBrowser). Open http://localhost:5173 manually.'
} else {
    Write-Info 'Waiting a few seconds for the dev servers, then opening http://localhost:5173 ...'
    Start-Sleep -Seconds 3
    Start-Process 'http://localhost:5173'
}

Write-Info 'Done. Stop Score-AI by closing the two server windows.'