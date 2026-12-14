[CmdletBinding()]
param(
    [string]$PythonExe = "",
    [ValidateSet("cu128", "cu126", "cu124", "cpu")]
    [string]$CudaIndex = "cu126",
    [string]$PipCacheDir = "",
    [string]$KernelName = "donghyunlab",
    [string]$KernelDisplayName = "Python 3.11 (donghyunLab)",
    [switch]$SkipKernel
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvDir = Join-Path $RepoRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"

function Resolve-Python311 {
    param([string]$Requested)

    if ($Requested -and (Test-Path $Requested)) {
        return $Requested
    }

    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        $resolved = & py -3.11 -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $resolved) {
            return $resolved.Trim()
        }
    }

    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($pythonCmd) {
        $ver = & $pythonCmd.Source -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
        if ($LASTEXITCODE -eq 0 -and $ver.Trim() -eq "3.11") {
            return $pythonCmd.Source
        }
    }

    throw "Python 3.11 was not found. Pass -PythonExe with the path to Python 3.11."
}

$BasePython = Resolve-Python311 -Requested $PythonExe
Write-Host "Using Python: $BasePython"

if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating virtual environment at $VenvDir"
    & $BasePython -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to create virtual environment." }
}

$PipArgs = @()
if ($PipCacheDir) {
    $PipArgs += @("--cache-dir", $PipCacheDir)
} elseif ($env:PIP_CACHE_DIR) {
    $PipArgs += @("--cache-dir", $env:PIP_CACHE_DIR)
}

Write-Host "Upgrading pip, setuptools, and wheel"
& $VenvPython -m pip install --upgrade pip setuptools wheel @PipArgs
if ($LASTEXITCODE -ne 0) { throw "Failed to upgrade pip tooling." }

$TorchIndexUrl = "https://download.pytorch.org/whl/$CudaIndex"
Write-Host "Installing torch and torchvision from $TorchIndexUrl"
& $VenvPython -m pip install torch torchvision --index-url $TorchIndexUrl @PipArgs
if ($LASTEXITCODE -ne 0) { throw "Failed to install PyTorch from $TorchIndexUrl." }

$Packages = @(
    "timm",
    "ultralytics",
    "transformers",
    "albumentations",
    "fiftyone",
    "tensorboard",
    "netron",
    "jupyterlab",
    "open3d",
    "pytest",
    "pyyaml",
    "requests",
    "tqdm",
    "scikit-learn",
    "matplotlib",
    "seaborn",
    "onnx",
    "ipykernel",
    "huggingface-hub"
)

Write-Host "Installing workbench dependencies (preserving installed PyTorch wheel)"
& $VenvPython -m pip install --upgrade-strategy only-if-needed @Packages @PipArgs
if ($LASTEXITCODE -ne 0) { throw "Failed to install workbench dependencies." }

Write-Host "Installing cvwb in editable mode"
& $VenvPython -m pip install --upgrade-strategy only-if-needed -e $RepoRoot @PipArgs
if ($LASTEXITCODE -ne 0) { throw "Failed to install editable cvwb package." }

if ($CudaIndex -ne "cpu") {
    $TorchCuda = & $VenvPython -c "import torch; print(torch.__version__, torch.version.cuda)"
    Write-Host "Installed PyTorch build: $TorchCuda"
    & $VenvPython -c "import sys, torch; sys.exit(0 if torch.version.cuda else 1)"
    if ($LASTEXITCODE -ne 0) {
        throw "CUDA PyTorch build was overwritten by a CPU wheel. Reinstall torch from $TorchIndexUrl."
    }
}

Write-Host "Running pip check"
& $VenvPython -m pip check
if ($LASTEXITCODE -ne 0) {
    Write-Warning "pip check reported dependency notices; review output above."
}

$LockFile = Join-Path $RepoRoot "requirements.lock.txt"
Write-Host "Writing $LockFile (UTF-8 without BOM)"
$FrozenLines = & $VenvPython -m pip freeze --exclude-editable
$LockLines = @("--extra-index-url $TorchIndexUrl") + $FrozenLines
$Utf8NoBom = New-Object System.Text.UTF8Encoding $false
[System.IO.File]::WriteAllLines($LockFile, $LockLines, $Utf8NoBom)

if (-not $SkipKernel) {
    Write-Host "Registering IPython kernel '$KernelName'"
    & $VenvPython -m ipykernel install --user --name $KernelName --display-name $KernelDisplayName
    if ($LASTEXITCODE -ne 0) { throw "Failed to register IPython kernel." }
}

Write-Host "Environment setup complete."
