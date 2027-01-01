<#
.SYNOPSIS
    One-shot, idempotent installer for the 4K Video Comparator on a NEW Windows machine.

.DESCRIPTION
    Builds a PIP-ONLY Python 3.11 environment and installs the requested profile:

        core              requirements.txt             (CLI + GUI, CPU)
        -Gpu              + requirements-gpu.txt       (torch/torchvision CUDA 12.6, cupy-cuda12x)
        -Neural           + requirements-neural.txt    (pyiqa, pytorch-msssim, openai-clip; implies -Gpu)
        -Server           + requirements-server.txt    (fastapi, uvicorn, libtorrent, ...)
        -Dev              + requirements-dev.txt       (pytest) and runs the test-suite at the end

    WHY PIP-ONLY: conda-forge numpy is built on MKL and drops libiomp5md.dll (plus cuDNN)
    into <env>\Library\bin, while the pip torch wheel ships its own libiomp5md.dll + cuDNN.
    Whichever loads first wins; if numpy/scipy/cv2 are imported before torch, `import torch`
    dies with `WinError 127 ... torch\lib\shm.dll`. pip's numpy wheel bundles OpenBLAS (no
    libiomp5md), so a pip-only environment cannot clash. conda / python.org only supply the
    Python 3.11 INTERPRETER - never any package.

    Steps: prerequisite checks -> create env -> upgrade pip -> core -> extras (in the right
    ORDER) -> ENFORCE OpenCV (exactly one cv2 distribution) -> verify (verify_env.py,
    check_installation.py, pytest if -Dev) -> summary.

    Re-running is safe: an existing env is reused, satisfied requirements are no-ops, and
    OpenCV is re-enforced every time (pyiqa silently replaces it on every install).

.PARAMETER EnvPath
    Directory of the virtual environment to create/use. Default: <project>\.venv

.PARAMETER CondaEnvName
    Use (or create, python-only) a NAMED conda env instead of a venv. Packages still come from pip.

.PARAMETER Python
    Path to a Python 3.11 x64 python.exe used as the venv base. Default: auto-discover
    (py -3.11, standard install dirs, PATH, then a clean python-only conda env).

.PARAMETER Gpu       Install torch/torchvision (CUDA 12.6 wheels) + cupy-cuda12x.
.PARAMETER Neural    Also install pyiqa, pytorch-msssim, openai-clip (implies -Gpu).
.PARAMETER Server    Also install the HTTP/torrent server dependencies.
.PARAMETER Dev       Also install pytest and run the tests at the end.
.PARAMETER OpenCVWheel
    Path to the custom CUDA OpenCV wheel (opencv_cuda-4.10.0+...-cp311-cp311-win_amd64.whl).
    When given it replaces opencv-contrib-python. If it does not exist the script stops
    BEFORE touching anything.
.PARAMETER Recreate  Delete and rebuild the environment from scratch.
.PARAMETER DryRun    Run the (read-only) checks, print every command that WOULD run, change nothing.

.EXAMPLE
    setup\setup_windows.bat -Gpu -Neural -Server -Dev
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File setup\setup_windows.ps1 -Gpu -Neural -OpenCVWheel C:\opencv_build\wheelhouse\opencv_cuda-4.10.0-cp311-cp311-win_amd64.whl
.EXAMPLE
    setup\setup_windows.bat -DryRun -Gpu
#>
[CmdletBinding()]
param(
    [string]$EnvPath,
    [string]$CondaEnvName,
    [string]$Python,
    [switch]$Gpu,
    [switch]$Neural,
    [switch]$Server,
    [switch]$Dev,
    [string]$OpenCVWheel,
    [switch]$Recreate,
    [switch]$DryRun
)

# Native commands (pip!) write progress/warnings to stderr; with 'Stop' Windows PowerShell 5.1
# turns that into terminating errors. We check $LASTEXITCODE ourselves instead.
$ErrorActionPreference = 'Continue'
Set-StrictMode -Version 2.0

$InvokeDir   = (Get-Location).Path
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$SetupDir    = $PSScriptRoot
$script:Warnings = New-Object System.Collections.ArrayList
$script:Notes    = New-Object System.Collections.ArrayList
$script:Summary  = New-Object System.Collections.ArrayList

if ($Neural) { $Gpu = [switch]$true }   # pyiqa needs the CUDA torch stack installed first

# Make child processes print UTF-8 (check_installation.py prints emoji; cp1252 consoles crash on them)
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
$env:PYTHONNOUSERSITE = '1'            # never let ~\AppData\Roaming\Python leak into the env

# ----------------------------------------------------------------------------- helpers
function Write-Step([string]$Text) { Write-Host ""; Write-Host "=== $Text" -ForegroundColor Cyan }
function Write-Ok([string]$Text)   { Write-Host "  [ OK ] $Text" -ForegroundColor Green }
function Write-Info([string]$Text) { Write-Host "  [info] $Text" }
function Write-Warn2([string]$Text) { Write-Host "  [WARN] $Text" -ForegroundColor Yellow; [void]$script:Warnings.Add($Text) }
function Write-Bad([string]$Text)  { Write-Host "  [FAIL] $Text" -ForegroundColor Red }
function Stop-Setup([string]$Text, [string]$Fix) {
    Write-Bad $Text
    if ($Fix) { Write-Host "         FIX: $Fix" -ForegroundColor Yellow }
    Write-Host ""
    Write-Host "Setup aborted. Nothing further was changed." -ForegroundColor Red
    exit 1
}

# Run a native command with the console attached (live output). Mutating commands are skipped under
# -DryRun. Returns the exit code. (Start-Process avoids Windows PowerShell 5.1 turning pip's stderr
# progress/warnings into red NativeCommandError records and keeps function output clean.)
function Invoke-Native {
    param([string]$Exe, [string[]]$ArgList, [switch]$Mutating, [switch]$AllowFail)
    Write-Host ("  > " + $Exe + " " + ($ArgList -join ' ')) -ForegroundColor DarkGray
    if ($DryRun -and $Mutating) { Write-Host "    (dry-run: not executed)" -ForegroundColor DarkGray; return 0 }
    $quoted = @($ArgList | ForEach-Object { if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ } })
    if ($quoted.Count -gt 0) { $proc = Start-Process -FilePath $Exe -ArgumentList $quoted -NoNewWindow -Wait -PassThru }
    else { $proc = Start-Process -FilePath $Exe -NoNewWindow -Wait -PassThru }
    $code = [int]$proc.ExitCode
    if ($code -ne 0 -and -not $AllowFail) { Stop-Setup "Command failed (exit $code): $Exe $($ArgList -join ' ')" "See the output above; fix the cause and re-run the script (it is idempotent)." }
    return $code
}

# Capture stdout of a read-only native command (stderr discarded). Never throws.
function Get-NativeOutput {
    param([string]$Exe, [string[]]$ArgList)
    try { $o = & $Exe @ArgList 2>$null; if ($LASTEXITCODE -ne 0) { return $null }; return (($o | Out-String).Trim()) }
    catch { return $null }
}

function Get-PyInfo([string]$PyExe) {
    # -> @{ Major; Minor; Bits; Prefix; BasePrefix } or $null
    $o = Get-NativeOutput $PyExe @('-c', "import sys,struct;print(sys.version_info[0],sys.version_info[1],struct.calcsize('P')*8,sys.prefix,sys.base_prefix,sep='|')")
    if (-not $o) { return $null }
    $p = $o.Split('|')
    if ($p.Count -lt 5) { return $null }
    return @{ Major = [int]$p[0]; Minor = [int]$p[1]; Bits = [int]$p[2]; Prefix = $p[3]; BasePrefix = $p[4]; Exe = $PyExe }
}

# True if this python prefix is a conda env that carries conda-forge numpy / MKL (the DLL-clash source).
function Test-CondaMkl([string]$Prefix) {
    if (-not $Prefix) { return $false }
    if (Test-Path -LiteralPath (Join-Path $Prefix 'conda-meta')) {
        if (Get-ChildItem -LiteralPath (Join-Path $Prefix 'conda-meta') -Filter 'numpy-*.json' -ErrorAction SilentlyContinue) { return $true }
    }
    foreach ($dll in @('libiomp5md.dll', 'mkl_rt.2.dll', 'mkl_core.2.dll')) {
        if (Test-Path -LiteralPath (Join-Path $Prefix "Library\bin\$dll")) { return $true }
    }
    return $false
}

function Test-IsCondaPrefix([string]$Prefix) { return [bool]($Prefix -and (Test-Path -LiteralPath (Join-Path $Prefix 'conda-meta'))) }

function Find-Conda {
    $c = Get-Command conda.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($c) { return $c.Source }
    $c = Get-Command conda -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($c -and $c.Source -like '*.exe') { return $c.Source }
    if ($env:CONDA_EXE -and (Test-Path $env:CONDA_EXE)) { return $env:CONDA_EXE }
    foreach ($root in @("$env:USERPROFILE\miniconda3", "$env:USERPROFILE\anaconda3", "$env:LOCALAPPDATA\miniconda3",
                        "$env:ProgramData\miniconda3", "$env:ProgramData\anaconda3", "C:\miniconda3", "C:\anaconda3")) {
        $e = Join-Path $root 'Scripts\conda.exe'
        if (Test-Path $e) { return $e }
    }
    return $null
}

# conda's package cache is often in a machine-wide dir that a normal user cannot write ->
# "PermissionError ... pkgs\cache\*.tmp". Point it at a user dir in that case.
function Set-CondaWritablePkgs([string]$Conda) {
    $probe = Join-Path (Split-Path -Parent (Split-Path -Parent $Conda)) 'pkgs'
    $writable = $true
    if (Test-Path $probe) {
        try { $t = Join-Path $probe ("_w_" + [guid]::NewGuid().ToString('N')); New-Item -ItemType File -Path $t -ErrorAction Stop | Out-Null; Remove-Item $t -Force } catch { $writable = $false }
    }
    if (-not $writable -and -not $env:CONDA_PKGS_DIRS) {
        $env:CONDA_PKGS_DIRS = Join-Path $env:LOCALAPPDATA 'VideoComparator\conda-pkgs'
        Write-Info "conda package cache is read-only for this user -> using $env:CONDA_PKGS_DIRS"
    }
}

# Remove the active conda env from PATH of THIS process so conda's Library\bin (MKL, cuDNN...)
# cannot be picked up by the new environment's DLL loading.
function Remove-CondaFromPath {
    if (-not $env:CONDA_PREFIX) { return }
    $pre = $env:CONDA_PREFIX.TrimEnd('\').ToLowerInvariant()
    $keep = @()
    foreach ($p in ($env:PATH -split ';')) {
        if ($p -and -not $p.TrimEnd('\').ToLowerInvariant().StartsWith($pre)) { $keep += $p }
    }
    $env:PATH = ($keep -join ';')
    if (Test-CondaMkl $env:CONDA_PREFIX) {
        Write-Warn2 "A conda env with numpy/MKL is active ($env:CONDA_PREFIX). Its directories were removed from PATH for this run. Prefer opening a fresh terminal without 'conda activate'."
    }
    Remove-Item Env:CONDA_PREFIX -ErrorAction SilentlyContinue
    Remove-Item Env:CONDA_DEFAULT_ENV -ErrorAction SilentlyContinue
}

# Conda-style activation for a (python-only) conda env prefix: python.exe needs Library\bin on PATH
# (ssl, tcl/tk DLLs live there).
function Add-CondaPrefixToPath([string]$Prefix) {
    $dirs = @($Prefix, "$Prefix\Library\mingw-w64\bin", "$Prefix\Library\usr\bin", "$Prefix\Library\bin", "$Prefix\Scripts")
    $env:PATH = (($dirs | Where-Object { Test-Path $_ }) -join ';') + ';' + $env:PATH
}

# ----------------------------------------------------------------------------- banner
Write-Host ""
Write-Host "4K Video Comparator - Windows environment setup" -ForegroundColor White
Write-Host "Project : $ProjectRoot"
$profileList = @('core'); if ($Gpu) { $profileList += 'gpu' }; if ($Neural) { $profileList += 'neural' }; if ($Server) { $profileList += 'server' }; if ($Dev) { $profileList += 'dev' }
Write-Host ("Profile : " + ($profileList -join ' + '))
if ($DryRun) { Write-Host "MODE    : DRY RUN (read-only checks, no changes)" -ForegroundColor Yellow }
Set-Location -LiteralPath $ProjectRoot

if ($PSVersionTable.PSVersion.Major -lt 5) { Stop-Setup "PowerShell 5.1+ required." "Update Windows PowerShell or install PowerShell 7." }
if (-not [Environment]::Is64BitOperatingSystem) { Stop-Setup "64-bit Windows required." "" }

# ----------------------------------------------------------------------------- 1. prerequisites
Write-Step "1/7  Prerequisite checks"

if ($OpenCVWheel) {
    if (-not (Test-Path -LiteralPath $OpenCVWheel -PathType Leaf)) {
        Stop-Setup "-OpenCVWheel file not found: $OpenCVWheel" "Build it first (tools\opencv_cuda\README_OPENCV_CUDA.md) or omit -OpenCVWheel to use opencv-contrib-python (CPU)."
    }
    if ($OpenCVWheel -notlike '*.whl') { Stop-Setup "-OpenCVWheel must be a .whl file: $OpenCVWheel" "" }
    $OpenCVWheel = (Resolve-Path -LiteralPath $OpenCVWheel).Path
    Write-Ok "CUDA OpenCV wheel: $OpenCVWheel"
}

foreach ($f in @('requirements.txt', 'requirements-gpu.txt', 'requirements-neural.txt', 'requirements-server.txt', 'requirements-dev.txt', 'check_installation.py')) {
    if (-not (Test-Path (Join-Path $ProjectRoot $f))) { Stop-Setup "Project file missing: $f" "Run the script from a complete checkout of the project." }
}

Remove-CondaFromPath

# --- long paths (torch/pyiqa model caches and deep site-packages trees can exceed 260 chars)
try {
    $lp = (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -Name LongPathsEnabled -ErrorAction Stop).LongPathsEnabled
    if ($lp -eq 1) { Write-Ok "Windows long-path support enabled" }
    else { Write-Warn2 "Windows long paths are OFF. If a pip install fails with 'No such file or directory' on a deep path, run in an ADMIN PowerShell:  New-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force   (then reboot). Keeping the env path short (e.g. C:\vc\.venv) also avoids it." }
} catch { Write-Info "Could not read LongPathsEnabled (continuing)" }
if ($ProjectRoot.Length -gt 120) { Write-Warn2 "Project path is long ($($ProjectRoot.Length) chars); consider a shorter location." }

# --- python interpreter
$BaseInfo = $null
$UseConda = $false
$CondaExe = $null
$EnvPython = $null     # final python.exe of the target environment
$EnvKind = 'venv'
$EnvPrefix = $null

function Select-Interpreter {
    # returns Get-PyInfo hashtable of a usable Python 3.10-3.12 x64 (3.11 preferred)
    $cands = New-Object System.Collections.ArrayList
    if ($Python) { [void]$cands.Add($Python) }
    else {
        $py = Get-Command py.exe -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($py) { $o = Get-NativeOutput $py.Source @('-3.11', '-c', 'import sys;print(sys.executable)'); if ($o) { [void]$cands.Add($o) } }
        foreach ($d in @("$env:LOCALAPPDATA\Programs\Python\Python311\python.exe", "$env:ProgramFiles\Python311\python.exe", "C:\Python311\python.exe")) { if (Test-Path $d) { [void]$cands.Add($d) } }
        $pc = Get-Command python.exe -ErrorAction SilentlyContinue | Where-Object { $_.Source -notlike '*\WindowsApps\*' } | Select-Object -First 1
        if ($pc) { [void]$cands.Add($pc.Source) }
    }
    foreach ($c in $cands) {
        $i = Get-PyInfo $c
        if (-not $i) { if ($Python) { Stop-Setup "Cannot run -Python '$c'." "Pass the full path to a working python.exe." }; continue }
        if ($i.Bits -ne 64) { if ($Python) { Stop-Setup "-Python is 32-bit." "Install 64-bit Python 3.11." }; continue }
        if ($i.Major -ne 3 -or $i.Minor -lt 10 -or $i.Minor -gt 12) { if ($Python) { Stop-Setup "-Python is $($i.Major).$($i.Minor); need 3.11 (3.10-3.12 tolerated)." "" }; continue }
        if ($i.Minor -ne 11) { Write-Warn2 "Python $($i.Major).$($i.Minor) found; only 3.11 is verified (the lock file targets cp311)." }
        if (Test-CondaMkl $i.BasePrefix) {
            Stop-Setup "Interpreter $($i.Exe) lives in a conda env that has conda-forge numpy/MKL ($($i.BasePrefix))." "Use a clean interpreter: python.org 3.11, or a python-only conda env (conda create -p <dir> python=3.11, NOTHING else). Why: see ENVIRONMENT_SETUP.md 'conda / MKL / libiomp5md'."
        }
        return $i
    }
    return $null
}

if ($CondaEnvName) {
    # ---- conda mode: python from a NAMED conda env, packages still from pip
    $UseConda = $true
    $EnvKind = 'conda'
    $CondaExe = Find-Conda
    if (-not $CondaExe) { Stop-Setup "-CondaEnvName given but conda was not found." "Install Miniconda (https://docs.conda.io/en/latest/miniconda.html) or drop -CondaEnvName to use a venv." }
    Set-CondaWritablePkgs $CondaExe
    $envs = Get-NativeOutput $CondaExe @('env', 'list', '--json')
    $prefix = $null
    if ($envs) { try { foreach ($p in ((ConvertFrom-Json $envs).envs)) { if ((Split-Path -Leaf $p) -ieq $CondaEnvName) { $prefix = $p } } } catch { } }
    if ($prefix -and $Recreate) {
        Invoke-Native $CondaExe @('env', 'remove', '-y', '-n', $CondaEnvName) -Mutating | Out-Null
        $prefix = $null
    }
    if (-not $prefix) {
        Write-Info "Creating python-only conda env '$CondaEnvName' (NO conda packages besides python)"
        Invoke-Native $CondaExe @('create', '-y', '-n', $CondaEnvName, 'python=3.11', '--override-channels', '-c', 'conda-forge') -Mutating | Out-Null
        $envs = Get-NativeOutput $CondaExe @('env', 'list', '--json')
        if ($envs) { try { foreach ($p in ((ConvertFrom-Json $envs).envs)) { if ((Split-Path -Leaf $p) -ieq $CondaEnvName) { $prefix = $p } } } catch { } }
    }
    if (-not $prefix) { if ($DryRun) { $prefix = "<conda envs>\$CondaEnvName" } else { Stop-Setup "Could not locate conda env '$CondaEnvName' after creation." "" } }
    if (Test-CondaMkl $prefix) {
        Stop-Setup "conda env '$CondaEnvName' contains conda-forge numpy/MKL ($prefix)." "Refusing: that env WILL break 'import torch' (WinError 127). Use a different name (a fresh python-only env is created automatically) or use the default venv. See ENVIRONMENT_SETUP.md."
    }
    $EnvPrefix = $prefix
    $EnvPython = Join-Path $prefix 'python.exe'
    Write-Ok "Using conda env '$CondaEnvName' at $prefix (pip-only)"
    if (-not $DryRun) { Add-CondaPrefixToPath $prefix }
}
else {
    if (-not $EnvPath) { $EnvPath = Join-Path $ProjectRoot '.venv' }
    if (-not [System.IO.Path]::IsPathRooted($EnvPath)) { $EnvPath = Join-Path $InvokeDir $EnvPath }
    $EnvPath = [System.IO.Path]::GetFullPath($EnvPath)
    $EnvPrefix = $EnvPath
    $EnvPython = Join-Path $EnvPath 'Scripts\python.exe'

    if ((Test-Path $EnvPython) -and -not $Recreate) {
        # existing env: validate it instead of touching the base interpreter
        $ei = Get-PyInfo $EnvPython
        if (-not $ei) { Stop-Setup "Existing env at $EnvPath is broken (python.exe will not start)." "Re-run with -Recreate." }
        if (Test-IsCondaPrefix $EnvPath) { Stop-Setup "$EnvPath is a conda env, not a venv. Use -CondaEnvName, or pick a different -EnvPath." "" }
        if (Test-CondaMkl $ei.BasePrefix) { Stop-Setup "Existing env's base interpreter ($($ei.BasePrefix)) has conda numpy/MKL." "Re-run with -Recreate -Python <clean python 3.11>." }
        if ($ei.Minor -ne 11) { Write-Warn2 "Existing env is Python $($ei.Major).$($ei.Minor) (only 3.11 is verified)." }
        Write-Ok "Reusing existing venv: $EnvPath (Python $($ei.Major).$($ei.Minor))"
    }
    else {
        $BaseInfo = Select-Interpreter
        if (-not $BaseInfo) {
            # last resort: a clean python-only conda prefix
            $CondaExe = Find-Conda
            if ($CondaExe) {
                $cprefix = Join-Path $env:LOCALAPPDATA 'VideoComparator\py311'
                Write-Info "No Python 3.11 found; conda is available -> python-only interpreter at $cprefix"
                Set-CondaWritablePkgs $CondaExe
                if (-not (Test-Path (Join-Path $cprefix 'python.exe'))) {
                    Invoke-Native $CondaExe @('create', '-y', '-p', $cprefix, 'python=3.11', '--override-channels', '-c', 'conda-forge') -Mutating | Out-Null
                }
                if ($DryRun -and -not (Test-Path (Join-Path $cprefix 'python.exe'))) { $BaseInfo = @{ Major = 3; Minor = 11; Bits = 64; Prefix = $cprefix; BasePrefix = $cprefix; Exe = (Join-Path $cprefix 'python.exe') } }
                else { $BaseInfo = Get-PyInfo (Join-Path $cprefix 'python.exe') }
            }
        }
        if (-not $BaseInfo) {
            Stop-Setup "No usable Python 3.11 (64-bit) found." "Install it: https://www.python.org/downloads/release/python-3119/ (tick 'Add to PATH' and 'tcl/tk'), or run  winget install -e --id Python.Python.3.11  - then re-run, or pass -Python C:\path\to\python.exe."
        }
        Write-Ok "Base interpreter: $($BaseInfo.Exe) (Python $($BaseInfo.Major).$($BaseInfo.Minor) x64)"
    }
}

# --- free disk space. The full GPU+Neural stack is ~5 GB installed, but pip also unpacks the 2.5 GB torch
# wheel into %TEMP% and caches it. A full system drive shows up as "[Errno 28] No space left on device"
# or as a misleading "[WinError 32] ... pip-unpack-*.whl" error.
function Get-FreeGB([string]$Path) {
    try { $root = [System.IO.Path]::GetPathRoot([System.IO.Path]::GetFullPath($Path)); return [math]::Round(([System.IO.DriveInfo]$root).AvailableFreeSpace / 1GB, 1) } catch { return $null }
}
$needGB = 2; if ($Gpu) { $needGB = 9 }
$spaceTargets = @(@{ Name = 'environment'; Path = $(if ($EnvPath) { $EnvPath } else { $env:LOCALAPPDATA }) }, @{ Name = 'temp (%TEMP%)'; Path = $env:TEMP })
if ($env:PIP_CACHE_DIR) { $spaceTargets += @{ Name = 'pip cache'; Path = $env:PIP_CACHE_DIR } } else { $spaceTargets += @{ Name = 'pip cache'; Path = (Join-Path $env:LOCALAPPDATA 'pip') } }
foreach ($t in $spaceTargets) {
    $free = Get-FreeGB $t.Path
    if ($null -eq $free) { continue }
    if ($free -lt $needGB) {
        Stop-Setup "Only $free GB free on the drive of the $($t.Name) ($($t.Path)); about $needGB GB are needed for this profile." "Free disk space, or move things to a roomy drive:  set TEMP=D:\tmp & set TMP=D:\tmp & set PIP_CACHE_DIR=D:\pipcache  (before running) and/or pass -EnvPath D:\vc\.venv"
    }
    Write-Ok "Free space on $($t.Name) drive: $free GB (need ~$needGB GB)"
}

# --- NVIDIA / CUDA
if ($Gpu) {
    $smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $smi -and (Test-Path "$env:ProgramFiles\NVIDIA Corporation\NVSMI\nvidia-smi.exe")) { $smi = @{ Source = "$env:ProgramFiles\NVIDIA Corporation\NVSMI\nvidia-smi.exe" } }
    if (-not $smi) {
        Stop-Setup "nvidia-smi not found: no NVIDIA driver detected (needed for -Gpu / -Neural)." "Install the driver from https://www.nvidia.com/Download/index.aspx (Game Ready/Studio >= 560 supports CUDA 12.6). Or run without -Gpu for the CPU-only profile."
    }
    $name = Get-NativeOutput $smi.Source @('--query-gpu=name,driver_version,memory.total', '--format=csv,noheader')
    $banner = Get-NativeOutput $smi.Source @()
    $cudaVer = $null
    if ($banner -match 'CUDA Version:\s*([0-9]+\.[0-9]+)') { $cudaVer = [version]$Matches[1] }
    Write-Ok "GPU: $name"
    if ($cudaVer) {
        if ($cudaVer -lt [version]'12.6') { Write-Warn2 "Driver supports CUDA $cudaVer only; cu126 PyTorch wheels need a driver supporting CUDA >= 12.6 (driver >= 560). Update the NVIDIA driver, otherwise torch.cuda.is_available() will be False." }
        else { Write-Ok "Driver supports CUDA $cudaVer (>= 12.6 required for the cu126 wheels)" }
    }
    if ($env:CUDA_PATH) { Write-Ok "CUDA toolkit: CUDA_PATH=$env:CUDA_PATH" }
    else { Write-Warn2 "CUDA_PATH is not set (no CUDA toolkit installed). torch works without it (wheel bundles the runtime), but CuPy needs the CUDA 12.x toolkit (NVRTC/cuBLAS): https://developer.nvidia.com/cuda-12-6-0-download-archive  - or  pip install ""cupy-cuda12x[ctk]"" to get the runtime libs from pip." }
    $cud = Get-ChildItem 'C:\Program Files\NVIDIA\CUDNN' -Directory -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cud) { Write-Info "System cuDNN present ($($cud.Name)); not required for torch (wheel bundles cuDNN)." }
}

# --- ffmpeg / ffprobe (needed at RUNTIME, not for pip install)
$ffDirs = @("C:\ffmpeg-master-latest-win64-gpl-shared\bin", "C:\ffmpeg\bin", "$env:ProgramFiles\ffmpeg\bin", "${env:ProgramFiles(x86)}\ffmpeg\bin")
$ffmpeg = $null; $ffprobe = $null
foreach ($d in $ffDirs) { if (-not $ffmpeg -and (Test-Path "$d\ffmpeg.exe")) { $ffmpeg = "$d\ffmpeg.exe"; if (Test-Path "$d\ffprobe.exe") { $ffprobe = "$d\ffprobe.exe" } } }
if (-not $ffmpeg) { $c = Get-Command ffmpeg.exe -ErrorAction SilentlyContinue | Select-Object -First 1; if ($c) { $ffmpeg = $c.Source } }
if (-not $ffprobe) { $c = Get-Command ffprobe.exe -ErrorAction SilentlyContinue | Select-Object -First 1; if ($c) { $ffprobe = $c.Source } }
$FfmpegHelp = @"
         Get a FULL build with libvmaf (the Windows 'essentials' builds and conda's ffmpeg do NOT have it):
           * Gyan.dev FULL build :  winget install -e --id Gyan.FFmpeg            (adds ...\ffmpeg\bin to PATH)
           * BtbN gpl-shared     :  https://github.com/BtbN/FFmpeg-Builds/releases  -> ffmpeg-master-latest-win64-gpl-shared.zip
                                    (libvmaf + CUDA/NVDEC; extract to C:\ffmpeg-master-latest-win64-gpl-shared - the app finds this path automatically)
         Add to PATH (current user), then open a NEW terminal:
           [Environment]::SetEnvironmentVariable('Path', [Environment]::GetEnvironmentVariable('Path','User') + ';C:\ffmpeg-master-latest-win64-gpl-shared\bin', 'User')
"@
if (-not $ffmpeg -or -not $ffprobe) {
    Write-Warn2 "ffmpeg and/or ffprobe not found on PATH or in the standard folders. pip install does not need them but the app does.`n$FfmpegHelp"
}
else {
    Write-Ok "ffmpeg : $ffmpeg"
    Write-Ok "ffprobe: $ffprobe"
    $filters = Get-NativeOutput $ffmpeg @('-hide_banner', '-filters')
    if ($filters -and $filters -match 'libvmaf') { Write-Ok "ffmpeg has the libvmaf filter" }
    else { Write-Warn2 "This ffmpeg has NO libvmaf filter -> VMAF scores will be unavailable.`n$FfmpegHelp" }
    $hw = Get-NativeOutput $ffmpeg @('-hide_banner', '-hwaccels')
    if ($hw -and $hw -match '(?m)^\s*cuda\s*$') { Write-Ok "ffmpeg supports -hwaccel cuda (NVDEC)" }
    elseif ($Gpu) { Write-Warn2 "ffmpeg lacks the 'cuda' hwaccel (GPU decode falls back to CPU). BtbN gpl-shared builds include it." }
    else { Write-Info "ffmpeg lacks the 'cuda' hwaccel (only matters with GPU)." }
}

# --- MediaInfo (optional: pymediainfo wheel bundles MediaInfo.dll; the CLI is a bonus)
$mi = Get-Command mediainfo.exe -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $mi -and (Test-Path "$env:ProgramFiles\MediaInfoCLI\MediaInfo.exe")) { $mi = @{ Source = "$env:ProgramFiles\MediaInfoCLI\MediaInfo.exe" } }
if ($mi) { Write-Ok "MediaInfo CLI: $($mi.Source)" } else { Write-Info "MediaInfo CLI not installed (optional; pymediainfo bundles its own MediaInfo.dll). https://mediaarea.net/en/MediaInfo/Download/Windows" }

if ($OpenCVWheel -eq '' -or -not $OpenCVWheel) {
    Write-Info "OpenCV: CPU opencv-contrib-python will be used (pass -OpenCVWheel for the CUDA build)."
}

# ----------------------------------------------------------------------------- 2. create env
Write-Step "2/7  Create environment (pip-only)"
if (-not $UseConda) {
    if ($Recreate -and (Test-Path $EnvPath)) {
        Write-Info "-Recreate: removing $EnvPath"
        if (-not $DryRun) { Remove-Item -LiteralPath $EnvPath -Recurse -Force }
    }
    if (-not (Test-Path $EnvPython)) {
        Invoke-Native $BaseInfo.Exe @('-m', 'venv', $EnvPath) -Mutating | Out-Null
    }
    else { Write-Ok "venv already present - reusing" }
}
if ($DryRun -and -not (Test-Path $EnvPython)) { Write-Info "(dry-run) environment would be created at $EnvPrefix" }

$PipBase = @('-m', 'pip', '--disable-pip-version-check')
# pip with retries: antivirus (Windows Defender real-time scan) frequently locks the freshly unpacked
# multi-GB torch wheel -> "[WinError 32] The process cannot access the file ... pip-unpack-*.whl".
# That is transient; pip's cache makes the retry cheap.
function Invoke-Pip([string[]]$PipArgs, [switch]$AllowFail) {
    $max = 3
    for ($try = 1; $try -le $max; $try++) {
        $rc = Invoke-Native $EnvPython ($PipBase + $PipArgs) -Mutating -AllowFail
        if ($rc -eq 0) { return 0 }
        if ($try -lt $max) {
            Write-Warn2 "pip exited with $rc (attempt $try of $max) - retrying in 10 s. If this repeats: exclude the project/env folder and %TEMP% from antivirus real-time scanning, or free disk space."
            Start-Sleep -Seconds 10
        }
    }
    if (-not $AllowFail) { Stop-Setup "pip failed after $max attempts: $($PipArgs -join ' ')" "See the output above and the troubleshooting table in ENVIRONMENT_SETUP.md; re-run the script (it is idempotent)." }
    return $rc
}

# ----------------------------------------------------------------------------- 3. pip
Write-Step "3/7  Upgrade pip / setuptools / wheel"
# setuptools<82: torch pins it and openai-clip needs pkg_resources (removed in setuptools 82)
Invoke-Pip @('install', '--upgrade', 'pip', 'wheel', 'setuptools>=61,<82') | Out-Null

# --- a custom CUDA OpenCV that is already installed must survive re-runs: remember the wheel
# used last time (stored inside the env) and reinstall it in step 6 automatically.
$WheelMemo = Join-Path $EnvPrefix 'video_comparator_opencv_wheel.txt'
$StdOpenCV = @('opencv-python', 'opencv-python-headless', 'opencv-contrib-python', 'opencv-contrib-python-headless')
$PreOpenCV = @()
if (Test-Path $EnvPython) {
    $pj = Get-NativeOutput $EnvPython ($PipBase + @('list', '--format=json'))
    if ($pj) { try { $PreOpenCV = @((ConvertFrom-Json $pj) | ForEach-Object { $_.name.ToLowerInvariant().Replace('_', '-') } | Where-Object { $_ -like 'opencv*' }) } catch { } }
}
$PreCustom = @($PreOpenCV | Where-Object { $StdOpenCV -notcontains $_ })
if (-not $OpenCVWheel -and $PreCustom.Count -gt 0) {
    if ((Test-Path -LiteralPath $WheelMemo) -and (Test-Path -LiteralPath ((Get-Content -LiteralPath $WheelMemo -TotalCount 1)))) {
        $OpenCVWheel = (Get-Content -LiteralPath $WheelMemo -TotalCount 1)
        Write-Info "Custom OpenCV '$($PreCustom[0])' is installed; re-using its wheel from the previous run: $OpenCVWheel"
    }
    else {
        Write-Warn2 "Custom OpenCV '$($PreCustom[0])' is installed but its wheel path is unknown. This run may damage it (pip installs standard OpenCV wheels as dependencies). Pass -OpenCVWheel <wheel> to repair/keep it."
    }
}

# ----------------------------------------------------------------------------- 4. core
Write-Step "4/7  Install core requirements (requirements.txt)"
$coreReq = Join-Path $ProjectRoot 'requirements.txt'
if ($OpenCVWheel) {
    # Do not install CPU contrib just to remove it again; install core minus the opencv line.
    $tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("vc-core-" + [guid]::NewGuid().ToString('N') + '.txt')
    (Get-Content $coreReq | Where-Object { $_ -notmatch '^\s*opencv' }) | Set-Content -Encoding ascii $tmp
    $coreReq = $tmp
    Write-Info "(opencv line omitted: the CUDA wheel is installed in step 6)"
}
Invoke-Pip @('install', '-r', $coreReq) | Out-Null

# ----------------------------------------------------------------------------- 5. extras (ORDER MATTERS)
Write-Step "5/7  Install extras (order: gpu -> neural -> server -> dev)"
if ($Gpu) {
    Write-Info "GPU stack: torch/torchvision +cu126 from download.pytorch.org, then cupy-cuda12x"
    Invoke-Pip @('install', '-r', (Join-Path $ProjectRoot 'requirements-gpu.txt')) | Out-Null
}
if ($Neural) {
    Write-Info "Neural stack. NOTE: pyiqa installs opencv-python-headless and clobbers cv2 - fixed in step 6."
    Invoke-Pip @('install', '-r', (Join-Path $ProjectRoot 'requirements-neural.txt')) | Out-Null
}
if ($Server) {
    $rc = Invoke-Pip @('install', '-r', (Join-Path $ProjectRoot 'requirements-server.txt')) -AllowFail
    if ($rc -ne 0) {
        Write-Warn2 "requirements-server.txt failed (libtorrent may have no wheel for this platform). Retrying without libtorrent."
        $srv = Join-Path ([System.IO.Path]::GetTempPath()) ("vc-server-" + [guid]::NewGuid().ToString('N') + '.txt')
        (Get-Content (Join-Path $ProjectRoot 'requirements-server.txt') | Where-Object { $_ -notmatch '^\s*libtorrent' }) | Set-Content -Encoding ascii $srv
        Invoke-Pip @('install', '-r', $srv) | Out-Null
    }
}
if ($Dev) { Invoke-Pip @('install', '-r', (Join-Path $ProjectRoot 'requirements-dev.txt')) | Out-Null }
if (-not ($Gpu -or $Neural -or $Server -or $Dev)) { Write-Info "(no extras requested)" }

# ----------------------------------------------------------------------------- 6. OpenCV enforcement
Write-Step "6/7  Enforce exactly ONE OpenCV distribution"
# opencv-python / -headless / -contrib-python / -contrib-python-headless (and a custom CUDA build)
# all own the same cv2/ directory. Installing or uninstalling any of them corrupts the others, so:
#   1) uninstall everything we do NOT want, 2) force-reinstall the one we DO want with --no-deps.
$std = @('opencv-python', 'opencv-python-headless', 'opencv-contrib-python', 'opencv-contrib-python-headless')
$wantDist = 'opencv-contrib-python'
$wantSpec = @('opencv-contrib-python>=4.8.0,<5')
if ($OpenCVWheel) {
    $wantDist = ((Split-Path -Leaf $OpenCVWheel).Split('-')[0] -replace '_', '-').ToLowerInvariant()
    $wantSpec = @($OpenCVWheel)
}
$installedJson = $null
if (-not $DryRun -or (Test-Path $EnvPython)) { $installedJson = Get-NativeOutput $EnvPython ($PipBase + @('list', '--format=json')) }
$have = @()
if ($installedJson) { try { $have = @((ConvertFrom-Json $installedJson) | ForEach-Object { $_.name.ToLowerInvariant().Replace('_', '-') } | Where-Object { $_ -like 'opencv*' }) } catch { } }
Write-Info ("OpenCV distributions currently installed: " + $(if ($have) { $have -join ', ' } else { 'none' }))

# A pre-existing custom CUDA build is preserved on re-runs that do not pass -OpenCVWheel.
$customKept = $null
if (-not $OpenCVWheel) { $customKept = $have | Where-Object { $std -notcontains $_ } | Select-Object -First 1 }
if ($customKept) {
    $wantDist = $customKept
    Write-Info "Keeping existing custom OpenCV build '$customKept' (re-run with -OpenCVWheel to replace it)."
}
$unwanted = @($have | Where-Object { $_ -ne $wantDist })
$needInstall = ($have -notcontains $wantDist) -or ($unwanted.Count -gt 0) -or [bool]$OpenCVWheel
if ($unwanted.Count -gt 0) {
    Write-Info ("Uninstalling conflicting OpenCV packages: " + ($unwanted -join ', '))
    Invoke-Pip (@('uninstall', '-y') + $unwanted) | Out-Null
}
if ($needInstall -and -not $customKept) {
    Invoke-Pip (@('install', '--no-deps', '--force-reinstall') + $wantSpec) | Out-Null
    if ($OpenCVWheel -and -not $DryRun) { Set-Content -LiteralPath $WheelMemo -Value $OpenCVWheel -Encoding ascii }
    elseif (-not $OpenCVWheel -and -not $DryRun -and (Test-Path -LiteralPath $WheelMemo)) { Remove-Item -LiteralPath $WheelMemo -Force }
}
elseif ($customKept -and $unwanted.Count -gt 0) {
    # files of the custom build may have been overwritten/removed by the standard wheels -> reinstall it
    Write-Warn2 "Standard OpenCV wheels were present next to the custom build '$customKept'; its cv2 files may be damaged. Re-run with -OpenCVWheel <wheel> to reinstall it."
}
else { Write-Ok "OpenCV already correct ($wantDist)" }

# ----------------------------------------------------------------------------- 7. verify
Write-Step "7/7  Verify"
if ($DryRun) {
    Write-Info "(dry-run) would run: verify_env.py, check_installation.py$(if ($Dev) { ', pytest tests -q' })"
}
else {
    $flags = @(); if ($Gpu) { $flags += '--gpu' }; if ($Neural) { $flags += '--neural' }; if ($Server) { $flags += '--server' }
    $vrc = Invoke-Native $EnvPython (@((Join-Path $SetupDir 'verify_env.py')) + $flags) -AllowFail
    [void]$script:Summary.Add(("verify_env.py            : " + $(if ($vrc -eq 0) { 'PASS' } else { 'FAIL' })))

    # `pip check` always reports pyiqa/facexlib wanting opencv-python(-headless): expected, because cv2 is
    # deliberately provided by opencv-contrib-python / the CUDA wheel. Anything else is a real conflict.
    $pcOut = Get-NativeOutput $EnvPython @('-m', 'pip', 'check')
    $pcReal = @()
    if ($pcOut) { $pcReal = @($pcOut -split "`r?`n" | Where-Object { $_ -and $_ -notmatch 'No broken requirements' -and $_ -notmatch 'requires opencv-python' }) }
    if ($pcReal.Count -eq 0) { [void]$script:Summary.Add("pip check               : PASS (opencv-python metadata pins of pyiqa/facexlib ignored on purpose)") }
    else { Write-Host "  pip check reported:"; $pcReal | ForEach-Object { Write-Host "    $_" }; [void]$script:Summary.Add("pip check               : WARN ($($pcReal.Count) conflict line(s) above)") }

    $crc = Invoke-Native $EnvPython @((Join-Path $ProjectRoot 'check_installation.py')) -AllowFail
    [void]$script:Summary.Add(("check_installation.py  : " + $(if ($crc -eq 0) { 'PASS' } else { 'FAIL' })))

    $trc = $null
    if ($Dev) {
        $trc = Invoke-Native $EnvPython @('-m', 'pytest', 'tests', '-q') -AllowFail
        [void]$script:Summary.Add(("pytest tests -q         : " + $(if ($trc -eq 0) { 'PASS' } else { 'FAIL' })))
    }

    # remember the env for the launchers (setup\run_gui.*, setup\run_cli.bat)
    $pointer = Join-Path $SetupDir 'env.path'
    $lines = @("python=$EnvPython", "kind=$EnvKind", "prefix=$EnvPrefix")
    Set-Content -LiteralPath $pointer -Value $lines -Encoding ascii
    Write-Info "Launcher pointer written: $pointer"
}

# ----------------------------------------------------------------------------- summary
Write-Host ""
Write-Host "================================ SUMMARY ================================" -ForegroundColor Cyan
Write-Host "Environment : $EnvPrefix  ($EnvKind)"
Write-Host "Python      : $EnvPython"
Write-Host "Profile     : $($profileList -join ' + ')"
Write-Host ("OpenCV      : " + $(if ($OpenCVWheel) { "custom CUDA wheel ($wantDist)" } elseif ($customKept) { "custom build kept ($customKept)" } else { 'opencv-contrib-python (CPU)' }))
foreach ($s in $script:Summary) { Write-Host "  $s" }
if ($script:Warnings.Count -gt 0) {
    Write-Host ""
    Write-Host "Warnings ($($script:Warnings.Count)):" -ForegroundColor Yellow
    foreach ($w in $script:Warnings) { Write-Host "  - $($w.Split("`n")[0])" -ForegroundColor Yellow }
    Write-Host "  (full text above; see ENVIRONMENT_SETUP.md troubleshooting)"
}
if ($DryRun) { Write-Host "`nDRY RUN complete - nothing was changed." -ForegroundColor Yellow; exit 0 }
Write-Host ""
Write-Host "Launch GUI : setup\run_gui.bat      (or  powershell -File setup\run_gui.ps1)"
Write-Host "Run CLI    : setup\run_cli.bat video1.mkv video2.mkv"
$failed = @($script:Summary | Where-Object { $_ -match 'FAIL' }).Count
if ($failed -gt 0) { Write-Host "`nSetup finished WITH FAILURES - see ENVIRONMENT_SETUP.md (Troubleshooting)." -ForegroundColor Red; exit 2 }
Write-Host "`nSetup finished successfully." -ForegroundColor Green
exit 0
