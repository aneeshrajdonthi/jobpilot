<#
.SYNOPSIS
    Phase 0 Windows 11 environment setup for JobPilot + OpenJarvis + Ollama.

.DESCRIPTION
    Checks Python (3.11-3.13), uv, Ollama, and nvidia-smi; configures E:\ storage
    for Ollama models and OpenJarvis state; pulls qwen3.5:4b and nomic-embed-text;
    syncs dependencies with uv; and initializes OpenJarvis.

.PARAMETER PullComparison
    Also pull the optional 8B comparison model (qwen3:8b).

.PARAMETER ForceInit
    Pass --force to `jarvis init` even if a config.toml already exists.
#>
[CmdletBinding()]
param(
    [switch]$PullComparison,
    [switch]$ForceInit
)

$ErrorActionPreference = "Stop"

function Write-Step([string]$Message) {
    Write-Host "`n==> $Message" -ForegroundColor Cyan
}

function Write-Ok([string]$Message) {
    Write-Host "  [OK] $Message" -ForegroundColor Green
}

function Write-Fail([string]$Message) {
    Write-Host "  [MISSING/ERROR] $Message" -ForegroundColor Red
}

# Ensure standard user install directories are on PATH for this session
foreach ($extraPath in @("$env:USERPROFILE\.local\bin", "$env:LOCALAPPDATA\Programs\Ollama")) {
    if ((Test-Path $extraPath) -and ($env:Path -notlike "*$extraPath*")) {
        $env:Path = "$extraPath;$env:Path"
    }
}

# 1. Check prerequisites
Write-Step "Checking prerequisites (Python, uv, Ollama, nvidia-smi)"

$missing = @()

# Python 3.11-3.13 (required by OpenJarvis)
$pythonCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $pythonCmd) {
    Write-Fail "Python not found on PATH. Install Python 3.12 from https://www.python.org/downloads/ (or: winget install Python.Python.3.12)"
    $missing += "python"
} else {
    $pyVer = (& python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')")
    $pyMajorMinor = (& python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
    if ($pyMajorMinor -notin @("3.11", "3.12", "3.13")) {
        Write-Fail "Python $pyVer detected. OpenJarvis requires Python 3.11-3.13 (3.14+ lacks Windows numpy wheels)."
        $missing += "python-3.12"
    } else {
        Write-Ok "Python $pyVer ($($pythonCmd.Source))"
    }
}

# uv
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uvCmd) {
    Write-Fail "uv not found. Install via: powershell -ExecutionPolicy ByPass -c `"irm https://astral.sh/uv/install.ps1 | iex`""
    $missing += "uv"
} else {
    $uvVer = (& uv --version)
    Write-Ok "$uvVer ($($uvCmd.Source))"
}

# Ollama
$ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $ollamaCmd) {
    Write-Fail "Ollama not found. Install from https://ollama.com/download/windows (or: winget install Ollama.Ollama)"
    $missing += "ollama"
} else {
    $ollamaVer = (& ollama --version)
    Write-Ok "$ollamaVer ($($ollamaCmd.Source))"
}

# nvidia-smi (optional warning if missing, expected on GTX 1650 Ti machine)
$nvidiaCmd = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $nvidiaCmd) {
    Write-Host "  [WARN] nvidia-smi not found. GPU acceleration may be unavailable." -ForegroundColor Yellow
} else {
    $gpuInfo = (& nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)
    Write-Ok "GPU: $gpuInfo"
}

if ($missing.Count -gt 0) {
    Write-Host "`nPlease install missing tools ($($missing -join ', ')), open a new PowerShell window, and re-run this script." -ForegroundColor Red
    exit 1
}

# 2. Configure E:\ storage paths (preserve C:\ free space)
Write-Step "Configuring storage paths on E:\"

if (-not (Test-Path "E:\")) {
    Write-Fail "Drive E:\ was not found. Please adjust OLLAMA_MODELS manually."
    exit 1
}

$ollamaModelsDir = "E:\ollama\models"
$openJarvisHome = "E:\openjarvis"
$jobPilotDataDir = "E:\jobpilot_data"

foreach ($dir in @($ollamaModelsDir, $openJarvisHome, $jobPilotDataDir)) {
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
}

$env:OLLAMA_MODELS = $ollamaModelsDir
$env:OPENJARVIS_HOME = $openJarvisHome
$env:JOBPILOT_DATA_DIR = $jobPilotDataDir
if (-not $env:OLLAMA_HOST) {
    $env:OLLAMA_HOST = "http://127.0.0.1:11434"
}

$previousOllamaModels = [Environment]::GetEnvironmentVariable("OLLAMA_MODELS", "User")

[Environment]::SetEnvironmentVariable("OLLAMA_MODELS", $ollamaModelsDir, "User")
[Environment]::SetEnvironmentVariable("OPENJARVIS_HOME", $openJarvisHome, "User")
Write-Ok "OLLAMA_MODELS=$ollamaModelsDir (persisted for current user)"
Write-Ok "OPENJARVIS_HOME=$openJarvisHome (persisted for current user)"

if ($previousOllamaModels -ne $ollamaModelsDir) {
    $runningOllama = Get-Process -Name "ollama", "ollama app" -ErrorAction SilentlyContinue
    if ($runningOllama) {
        Write-Host "  Restarting running Ollama process so it picks up OLLAMA_MODELS=$ollamaModelsDir..."
        $runningOllama | Stop-Process -Force -ErrorAction SilentlyContinue
        Start-Sleep -Seconds 2
    }
}

# 3. Create .env from .env.example if absent
if (-not (Test-Path ".env") -and (Test-Path ".env.example")) {
    Copy-Item ".env.example" ".env"
    Write-Ok "Created .env from .env.example"
}

# 4. Ensure Ollama server is running and pull models
Write-Step "Starting Ollama (if needed) and pulling models to $ollamaModelsDir"

$probeUrl = ($env:OLLAMA_HOST -replace '://localhost:', '://127.0.0.1:').TrimEnd('/') + "/api/tags"
$ollamaHealthy = $false
try {
    $resp = Invoke-WebRequest -Uri $probeUrl -UseBasicParsing -TimeoutSec 3
    if ($resp.StatusCode -eq 200) {
        $ollamaHealthy = $true
    }
} catch {
    $ollamaHealthy = $false
}

if (-not $ollamaHealthy) {
    Write-Host "  Starting 'ollama serve' in background..."
    $ollamaExe = (Get-Command ollama).Source
    Start-Process -FilePath $ollamaExe -ArgumentList "serve" -WindowStyle Hidden
    for ($i = 0; $i -lt 45; $i++) {
        Start-Sleep -Seconds 1
        try {
            $resp = Invoke-WebRequest -Uri $probeUrl -UseBasicParsing -TimeoutSec 3
            if ($resp.StatusCode -eq 200) {
                $ollamaHealthy = $true
                break
            }
        } catch {
            # keep waiting
        }
    }
}

if (-not $ollamaHealthy) {
    Write-Fail "Could not reach Ollama at $($env:OLLAMA_HOST). Start Ollama manually and re-run."
    exit 1
}
Write-Ok "Ollama server reachable at $($env:OLLAMA_HOST)"

$modelsToPull = @("qwen3.5:4b", "nomic-embed-text")
if ($PullComparison) {
    $modelsToPull += "qwen3:8b"
}

foreach ($model in $modelsToPull) {
    Write-Host "  Pulling $model..."
    & ollama pull $model
    if ($LASTEXITCODE -ne 0) {
        Write-Fail "Failed to pull $model"
        exit $LASTEXITCODE
    }
    Write-Ok "Pulled $model"
}

# 5. Install Python dependencies and initialize OpenJarvis
Write-Step "Syncing Python environment with uv and initializing OpenJarvis"

& uv sync
if ($LASTEXITCODE -ne 0) {
    Write-Fail "uv sync failed"
    exit $LASTEXITCODE
}
Write-Ok "uv sync completed"

$jarvisConfig = Join-Path $openJarvisHome "config.toml"
if ($ForceInit -or -not (Test-Path $jarvisConfig)) {
    $initArgs = @("run", "jarvis", "init", "--engine", "ollama", "--no-download", "--host", $env:OLLAMA_HOST)
    if ($ForceInit) {
        $initArgs += "--force"
    }
    & uv @initArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Fail "uv run jarvis init failed"
        exit $LASTEXITCODE
    }
    Write-Ok "OpenJarvis initialized at $jarvisConfig"
} else {
    Write-Ok "OpenJarvis config already exists at $jarvisConfig (pass -ForceInit to regenerate)"
}

Write-Step "Setup complete! Run the Phase 0 smoke test:"
Write-Host "  uv run python scripts/smoke_test.py" -ForegroundColor White
