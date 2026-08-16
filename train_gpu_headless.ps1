<#
.SYNOPSIS
    Run a Python script inside the GPU Docker container, headless.

.DESCRIPTION
    Builds the image on first use (or with -Rebuild), then runs the given script with the
    project bind-mounted at /workspace. Anything the script writes to data/ or results/
    lands on the host directly, because the mount is the project directory itself.

    The container needs no code baked in, so editing a file on the host changes the next
    run with no rebuild.

.PARAMETER File
    Python file to run, relative to the project root. E.g. scripts/train_cnn.py

.PARAMETER Rebuild
    Force a docker build before running.

.PARAMETER Shell
    Drop into bash inside the container instead of running a script.

.PARAMETER Detach
    Run in the background and return immediately. Follow with:
        docker logs -f drone-detection-train

.EXAMPLE
    .\train_gpu_headless.ps1 scripts/train_cnn.py

.EXAMPLE
    .\train_gpu_headless.ps1 scripts/train_cnn.py --tune --n-trials 10

.EXAMPLE
    .\train_gpu_headless.ps1 scripts/train_cnn.py --smoke -Detach
#>

[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [string]$File,

    [switch]$Rebuild,
    [switch]$Shell,
    [switch]$Detach,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ScriptArgs
)

$ErrorActionPreference = 'Stop'

$ImageName     = 'drone-detection-gpu'
$ContainerName = 'drone-detection-train'
$ProjectRoot   = $PSScriptRoot
$Dockerfile    = Join-Path $ProjectRoot 'Dockerfile.gpu'

function Write-Step($msg) { Write-Host "==> $msg" -ForegroundColor Cyan }
function Write-Warn($msg) { Write-Host "!!  $msg" -ForegroundColor Yellow }

# --- preflight -----------------------------------------------------------------------

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw "docker not found on PATH. Install Docker Desktop and enable WSL2 + GPU support."
}

docker info *> $null
if (-not $?) {
    throw "Docker daemon is not responding. Start Docker Desktop and try again."
}

if (-not (Test-Path $Dockerfile)) {
    throw "Dockerfile.gpu not found at $Dockerfile"
}

if (-not $Shell -and [string]::IsNullOrWhiteSpace($File)) {
    throw "No script given. Usage: .\train_gpu_headless.ps1 scripts/train_cnn.py [args...]"
}

if (-not $Shell) {
    $hostPath = Join-Path $ProjectRoot $File
    if (-not (Test-Path $hostPath)) {
        throw "Script not found: $hostPath"
    }
}

# The tensor cache must exist or the container will just fail a minute in.
$spectroPath = Join-Path $ProjectRoot 'data/processed/spectrograms.npy'
if (-not (Test-Path $spectroPath)) {
    Write-Warn "data/processed/spectrograms.npy is missing."
    Write-Warn "Build it on the host first: python scripts/build_features.py"
}

# --- build -------------------------------------------------------------------------

$imageExists = (docker images -q $ImageName)
if ($Rebuild -or -not $imageExists) {
    Write-Step "Building $ImageName (first run pulls ~3 GB, later runs are cached)"
    docker build -f $Dockerfile -t $ImageName $ProjectRoot
    if ($LASTEXITCODE -ne 0) { throw "docker build failed with exit code $LASTEXITCODE" }
}

# --- remove a stale container of the same name ---------------------------------------

$existing = docker ps -aq -f "name=^$ContainerName$"
if ($existing) {
    Write-Step "Removing previous container $ContainerName"
    docker rm -f $ContainerName *> $null
}

# --- run ------------------------------------------------------------------------------

# --shm-size: the default 64 MB is not enough for DataLoader worker shared memory and
# shows up as a confusing "bus error" / worker crash rather than an out-of-memory message.
$dockerArgs = @(
    'run',
    '--name', $ContainerName,
    '--gpus', 'all',
    '--shm-size', '8g',
    '-v', "${ProjectRoot}:/workspace",
    '-w', '/workspace',
    '-e', 'PYTHONPATH=/workspace'
)

if ($Detach) { $dockerArgs += '-d' } else { $dockerArgs += '--rm' }

$dockerArgs += $ImageName

if ($Shell) {
    if ($Detach) { throw "-Shell and -Detach cannot be combined." }
    $dockerArgs = $dockerArgs[0..($dockerArgs.Length - 1)]
    $dockerArgs += @('bash')
    Write-Step "Opening a shell in $ImageName"
    docker @dockerArgs
    exit $LASTEXITCODE
}

$dockerArgs += @('python', $File)
if ($ScriptArgs) { $dockerArgs += $ScriptArgs }

Write-Step "GPU check"
docker run --rm --gpus all $ImageName python -c "import torch; print('torch', torch.__version__, '| cuda', torch.version.cuda, '| available', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no device')"
if ($LASTEXITCODE -ne 0) {
    Write-Warn "GPU check failed. The run will continue on CPU if torch falls back."
    Write-Warn "On an RTX 50-series card this usually means the image predates CUDA 12.8."
}

Write-Step "Running: python $File $($ScriptArgs -join ' ')"
$started = Get-Date

docker @dockerArgs
$code = $LASTEXITCODE

if ($Detach) {
    Write-Step "Detached as $ContainerName. Follow with: docker logs -f $ContainerName"
    exit 0
}

$elapsed = (Get-Date) - $started
Write-Step ("Finished in {0:hh\:mm\:ss} with exit code {1}" -f $elapsed, $code)
exit $code
