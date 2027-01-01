<#
.SYNOPSIS
    Rebuild OpenCV (+contrib) with CUDA from scratch on Windows and package it as a pip wheel.

.DESCRIPTION
    Reproduces the build that produced the "opencv_cuda" wheel:
        OpenCV <ver> + opencv_contrib, Visual Studio 2022 x64, Release, shared libs (no opencv_world),
        WITH_CUDA / WITH_CUDNN / OPENCV_DNN_CUDA / WITH_NVCUVID / WITH_NVCUVENC / WITH_FFMPEG, CUDA_FAST_MATH,
        CUDA_ARCH_BIN = CUDA_ARCH_PTX = your GPU's compute capability, Python bindings for -PythonExe.

    Steps:  1 prerequisite checks (actionable messages)  2 get sources at the tag  3 CMake configure
            4 build Release  5 package_wheel.py -> <WorkDir>\wheelhouse\opencv_cuda-<ver>+cuXXX.smYY-cpXY-cpXY-win_amd64.whl
            6 print next steps (install + verify).

    Use -DryRun (or -WhatIf) to run ONLY the checks and print the commands that would be executed.
    Nothing is cloned, copied, configured, built or installed in dry-run mode.

    Expect 1-2 hours and ~35 GB of disk for a full build.

.PARAMETER OpenCVVersion
    Git tag of opencv and opencv_contrib. Default 4.10.0 (the version known to build with CUDA 12.x).
    NOTE: 4.10.0 does NOT compile with CUDA 13.x - install CUDA 12.x (side by side is fine) and use -CudaPath.

.PARAMETER WorkDir
    Where opencv\, opencv_contrib\, build\ and wheelhouse\ live. Default C:\opencv_build. Keep the path short
    (no spaces) - long paths break some CUDA/MSBuild steps.

.PARAMETER PythonExe
    REQUIRED. The python.exe the bindings are built for (64-bit, with numpy). The wheel only works with that
    Python minor version (cp311 for 3.11, ...). Prefer a python.org Python or a venv of it, not a conda env.

.PARAMETER CudaArch
    Compute capability, e.g. 8.6 or "7.5;8.6". Default: auto-detected with
    nvidia-smi --query-gpu=compute_cap. CUDA_ARCH_PTX is set to the highest value.

.PARAMETER Jobs
    Parallel compile jobs. Default: min(logical CPUs, RAM_GB / 2.5). nvcc needs ~2 GB per job.

.PARAMETER DryRun
    Run prerequisite checks and print the plan; change nothing.

.PARAMETER CudaPath
    CUDA toolkit root (default: $env:CUDA_PATH, else newest under Program Files\NVIDIA GPU Computing Toolkit\CUDA).

.PARAMETER CudnnRoot
    cuDNN install root (contains include\ and lib\). Default: auto-detect (CUDNN_PATH, Program Files\NVIDIA\CUDNN\v*,
    the CUDA dir). Without cuDNN the build proceeds with WITH_CUDNN=OFF unless -RequireCudnn is given.
    The app does not use cv2.dnn on the GPU, so cuDNN is optional for it.

.PARAMETER VideoCodecSdk
    Folder where you unpacked the NVIDIA Video Codec SDK (has Interface\nvcuvid.h and Lib\x64\nvcuvid.lib).
    Needed for cv2.cudacodec (NVDEC decode / NVENC encode). If found, the headers/libs are copied into the CUDA
    toolkit folder (OpenCV 4.10 only looks there) - this needs an elevated PowerShell. Without the SDK the build
    proceeds with WITH_NVCUVID=OFF / WITH_NVCUVENC=OFF unless -RequireNvdec is given.

.PARAMETER RequireCudnn / RequireNvdec
    Turn the corresponding warning into a failure.

.PARAMETER CleanBuild
    Delete <WorkDir>\build first.

.PARAMETER SkipWheel
    Do not call package_wheel.py after the build.

.PARAMETER MinFreeGB
    Required free disk space on the WorkDir drive (default 40; 5 when an existing finished build tree is reused).

.PARAMETER AllowUnsupportedCompiler
    Adds -allow-unsupported-compiler to nvcc (use when nvcc rejects a too-new Visual Studio).

.PARAMETER ExtraCMakeArgs
    Extra arguments appended to the cmake configure command, e.g. '-DENABLE_CUDA_FIRST_CLASS_LANGUAGE=ON'.

.PARAMETER Force
    Continue even when a prerequisite check FAILS (not recommended).

.EXAMPLE
    # check this machine, change nothing
    .\build_opencv_cuda.ps1 -PythonExe C:\Python311\python.exe -DryRun

.EXAMPLE
    # full build for the detected GPU, wheel lands in C:\opencv_build\wheelhouse
    .\build_opencv_cuda.ps1 -PythonExe C:\venvs\app\Scripts\python.exe

.EXAMPLE
    # build for an RTX 20xx and an RTX 30xx at once, with NVDEC support
    .\build_opencv_cuda.ps1 -PythonExe C:\Python311\python.exe -CudaArch "7.5;8.6" -VideoCodecSdk C:\NVIDIA\Video_Codec_SDK_12.2.72
#>
#Requires -Version 5.1
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$OpenCVVersion = '4.10.0',
    [string]$WorkDir = 'C:\opencv_build',
    [Parameter(Mandatory = $true)][string]$PythonExe,
    [string]$CudaArch = '',
    [int]$Jobs = 0,
    [switch]$DryRun,
    [string]$CudaPath = '',
    [string]$CudnnRoot = '',
    [string]$VideoCodecSdk = '',
    [switch]$RequireCudnn,
    [switch]$RequireNvdec,
    [switch]$CleanBuild,
    [switch]$SkipWheel,
    [int]$MinFreeGB = 40,
    [switch]$AllowUnsupportedCompiler,
    [string[]]$ExtraCMakeArgs = @(),
    [switch]$Force
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'
$script:Dry = ($DryRun.IsPresent -or $WhatIfPreference)
$script:Fails = New-Object System.Collections.Generic.List[string]
$script:Warns = New-Object System.Collections.Generic.List[string]
$script:ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

# ------------------------------------------------------------------------------------------------
# output helpers
# ------------------------------------------------------------------------------------------------
function Write-Section([string]$t) { Write-Host ''; Write-Host ('=== ' + $t + ' ' + ('=' * [Math]::Max(3, 74 - $t.Length))) -ForegroundColor Cyan }
function Write-Ok([string]$m)   { Write-Host ('[ OK ] ' + $m) -ForegroundColor Green }
function Write-Info([string]$m) { Write-Host ('[info] ' + $m) -ForegroundColor Gray }
function Write-Warn2([string]$m, [string]$fix = '') {
    Write-Host ('[WARN] ' + $m) -ForegroundColor Yellow
    if ($fix) { Write-Host ('       -> ' + $fix) -ForegroundColor Yellow }
    $script:Warns.Add($m)
}
function Write-Fail([string]$m, [string]$fix = '') {
    Write-Host ('[FAIL] ' + $m) -ForegroundColor Red
    if ($fix) { Write-Host ('       -> ' + $fix) -ForegroundColor Red }
    $script:Fails.Add($m)
}
function Cm([string]$p) { return ($p -replace '\\', '/') }   # CMake wants forward slashes

# Resolve a real executable. NOTE: a 0-byte stub such as C:\Windows\System32\cmake (no extension) can shadow the
# real cmake.exe in PowerShell, so always ask for *.exe and ignore empty files.
function Get-App([string]$name) {
    $c = Get-Command $name -CommandType Application -All -ErrorAction SilentlyContinue |
        Where-Object { $_.Source -and (Test-Path -LiteralPath $_.Source) -and ((Get-Item -LiteralPath $_.Source).Length -gt 0) } |
        Select-Object -First 1
    if ($c) { return $c.Source }
    return $null
}

# Run a native command, streaming output to the console and a log file. Honors dry-run.
function Invoke-Native([string]$Exe, [string[]]$ArgList, [string]$LogFile = '', [string]$Cwd = '') {
    Write-Host ''
    Write-Host ('> ' + $Exe) -ForegroundColor White
    foreach ($a in $ArgList) { Write-Host ('      ' + $a) -ForegroundColor DarkGray }
    if ($script:Dry) { Write-Host '      (dry run: not executed)' -ForegroundColor DarkYellow; return 0 }
    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'   # PS 5.1 turns native stderr into errors otherwise
    if ($Cwd) { Push-Location $Cwd }
    try {
        if ($LogFile) {
            & $Exe @ArgList 2>&1 | ForEach-Object { $_.ToString() } | Tee-Object -FilePath $LogFile -Append
        } else {
            & $Exe @ArgList 2>&1 | ForEach-Object { $_.ToString() }
        }
        return $LASTEXITCODE
    } finally {
        if ($Cwd) { Pop-Location }
        $ErrorActionPreference = $old
    }
}

function Get-VersionFromText([string]$text, [string]$pattern) {
    $m = [regex]::Match($text, $pattern)
    if ($m.Success) { return [version]$m.Groups[1].Value }
    return $null
}

# ------------------------------------------------------------------------------------------------
# banner
# ------------------------------------------------------------------------------------------------
Write-Host ''
Write-Host 'build_opencv_cuda.ps1 - OpenCV + CUDA rebuild for Windows' -ForegroundColor White
if ($script:Dry) { Write-Host '*** DRY RUN: checks only, nothing will be changed ***' -ForegroundColor Yellow }
Write-Info ("OpenCV {0} | WorkDir {1} | PythonExe {2}" -f $OpenCVVersion, $WorkDir, $PythonExe)

$WorkDir = [System.IO.Path]::GetFullPath($WorkDir)
$SrcDir = Join-Path $WorkDir 'opencv'
$ContribDir = Join-Path $WorkDir 'opencv_contrib'
$BuildDir = Join-Path $WorkDir 'build'
$WheelDir = Join-Path $WorkDir 'wheelhouse'
$LogFile = Join-Path $WorkDir 'build_opencv_cuda.log'

# ------------------------------------------------------------------------------------------------
# 1. prerequisites
# ------------------------------------------------------------------------------------------------
Write-Section '1. prerequisites'

# --- OS ---
if ([Environment]::Is64BitOperatingSystem) { Write-Ok ('Windows x64 (' + [Environment]::OSVersion.VersionString + ')') }
else { Write-Fail '32-bit Windows' 'OpenCV CUDA builds need 64-bit Windows.' }

# --- Visual Studio 2022 with the C++ workload ---
$vsPath = $null
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (Test-Path $vswhere) {
    $vsPath = (& $vswhere -latest -products '*' -version '[17.0,18.0)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null | Select-Object -First 1)
    if ($vsPath) {
        $vsVer = (& $vswhere -path $vsPath -property catalog_productDisplayVersion 2>$null | Select-Object -First 1)
        $msvc = Get-ChildItem (Join-Path $vsPath 'VC\Tools\MSVC') -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1
        Write-Ok ("Visual Studio 2022 {0} with C++ x64 tools (MSVC {1}) at {2}" -f $vsVer, $(if ($msvc) { $msvc.Name } else { '?' }), $vsPath)
        $sdk = & $vswhere -path $vsPath -requiresAny -requires Microsoft.VisualStudio.Component.Windows11SDK.22621 Microsoft.VisualStudio.Component.Windows11SDK.26100 Microsoft.VisualStudio.Component.Windows10SDK.19041 Microsoft.VisualStudio.Component.Windows10SDK.20348 -property installationPath 2>$null
        if (-not $sdk) { Write-Warn2 'No Windows 10/11 SDK component reported by vswhere' 'Visual Studio Installer -> Modify -> "Desktop development with C++" -> tick a Windows 10/11 SDK.' }
    } else {
        Write-Fail 'Visual Studio 2022 with the "Desktop development with C++" workload not found' 'Install Visual Studio 2022 (Community is free) and tick "Desktop development with C++" (MSVC v143 + Windows SDK). VS 2026 / Build Tools-only without the C++ x64 component do not work with CUDA 12.'
    }
} else {
    Write-Fail 'vswhere.exe not found - Visual Studio is not installed' 'winget install Microsoft.VisualStudio.2022.Community --override "--add Microsoft.VisualStudio.Workload.NativeDesktop --includeRecommended"'
}

# --- CMake >= 3.26 ---
$cmake = Get-App 'cmake.exe'
$cmakeVer = $null
if ($cmake) {
    $cmakeVer = Get-VersionFromText ((& $cmake --version 2>&1 | Out-String)) 'version (\d+\.\d+(\.\d+)?)'
    if ($cmakeVer -and $cmakeVer -ge [version]'3.26') { Write-Ok ("CMake {0} ({1})" -f $cmakeVer, $cmake) }
    else { Write-Fail ("CMake {0} is older than 3.26" -f $cmakeVer) 'winget install Kitware.CMake  (and make sure it is first on PATH)' }
} else {
    Write-Fail 'cmake.exe not found on PATH' 'winget install Kitware.CMake   (then open a new terminal)'
}

# --- git ---
$git = Get-App 'git.exe'
if ($git) { Write-Ok ((& $git --version) + ' (' + $git + ')') } else { Write-Fail 'git.exe not found' 'winget install Git.Git' }

# --- NVIDIA driver / GPU ---
$smi = Get-App 'nvidia-smi.exe'
$gpuNames = @(); $gpuCcs = @(); $driverVer = $null
if ($smi) {
    $rows = @(& $smi '--query-gpu=name,compute_cap,driver_version' '--format=csv,noheader' 2>$null)
    foreach ($r in $rows) {
        $p = $r -split ',\s*'
        if ($p.Count -ge 3) { $gpuNames += $p[0]; $gpuCcs += $p[1].Trim(); $driverVer = $p[2].Trim() }
    }
    if ($gpuNames.Count -gt 0) {
        Write-Ok ("NVIDIA driver {0}; GPU(s): {1}" -f $driverVer, (($gpuNames | ForEach-Object { $_ }) -join ' | '))
        if ($driverVer -and ([version]($driverVer -replace '^(\d+\.\d+).*', '$1')) -lt [version]'528.33') {
            Write-Warn2 ("Driver {0} is older than 528.33 (minimum for CUDA 12.x on Windows)" -f $driverVer) 'Update the NVIDIA driver (Game Ready / Studio / Data Center).'
        }
    } else { Write-Warn2 'nvidia-smi ran but reported no GPU' 'Check the driver; building is still possible when -CudaArch is given.' }
} else {
    Write-Warn2 'nvidia-smi.exe not found - no NVIDIA driver on this machine?' 'Install the NVIDIA driver. You can still compile by passing -CudaArch, but cannot run/verify the result here.'
}

# --- CUDA arch ---
if ($CudaArch) {
    $CudaArch = $CudaArch -replace ',', ';' -replace '\s', ''
    $CudaArch = (($CudaArch -split ';' | ForEach-Object { if ($_ -match '^(\d)(\d)$') { "$($Matches[1]).$($Matches[2])" } else { $_ } }) -join ';')
    Write-Info ("CUDA arch from -CudaArch: {0}" -f $CudaArch)
} elseif ($gpuCcs.Count -gt 0) {
    $CudaArch = (($gpuCcs | Select-Object -Unique | Sort-Object { [version]$_ }) -join ';')
    Write-Ok ("CUDA arch auto-detected from nvidia-smi: {0}" -f $CudaArch)
} else {
    Write-Fail 'Cannot determine the GPU compute capability' 'Pass -CudaArch (e.g. 8.6 for RTX 30xx, 8.9 for RTX 40xx, 12.0 for RTX 50xx, 7.5 for RTX 20xx / GTX 16xx). Table: https://developer.nvidia.com/cuda-gpus'
}
$archList = @()
if ($CudaArch) {
    if ($CudaArch -notmatch '^\d+\.\d+(;\d+\.\d+)*$') { Write-Fail ("Bad -CudaArch '{0}'" -f $CudaArch) 'Use e.g. 8.6 or "7.5;8.6".' }
    else { $archList = @($CudaArch -split ';' | Sort-Object { [version]$_ }) }
}
$archPtx = if ($archList.Count -gt 0) { $archList[-1] } else { '' }

# --- CUDA toolkit ---
$cudaRoot = $null
$cudaVer = $null
$cudaCandidates = @()
if ($CudaPath) { $cudaCandidates += $CudaPath }
if ($env:CUDA_PATH) { $cudaCandidates += $env:CUDA_PATH }
$pf = $env:ProgramFiles
$cudaCandidates += @(Get-ChildItem (Join-Path $pf 'NVIDIA GPU Computing Toolkit\CUDA') -Directory -Filter 'v*' -ErrorAction SilentlyContinue |
        Sort-Object { try { [version]($_.Name.TrimStart('v')) } catch { [version]'0.0' } } -Descending | ForEach-Object { $_.FullName })
foreach ($c in $cudaCandidates) {
    if ($c -and (Test-Path (Join-Path $c 'bin\nvcc.exe'))) { $cudaRoot = $c; break }
}
if ($cudaRoot) {
    $nvccOut = (& (Join-Path $cudaRoot 'bin\nvcc.exe') --version 2>&1 | Out-String)
    $cudaVer = Get-VersionFromText $nvccOut 'release (\d+\.\d+)'
    if (-not (Test-Path (Join-Path $cudaRoot 'include\cuda_runtime.h')) -or -not (Test-Path (Join-Path $cudaRoot 'lib\x64\cudart.lib'))) {
        Write-Fail ("CUDA toolkit at {0} is incomplete (cuda_runtime.h / cudart.lib missing)" -f $cudaRoot) 'Reinstall the CUDA Toolkit (full install, not only the runtime).'
    } elseif ($cudaVer -and $cudaVer.Major -ge 13) {
        Write-Fail ("CUDA {0} found, but OpenCV {1} does not compile with CUDA 13.x" -f $cudaVer, $OpenCVVersion) 'Install CUDA Toolkit 12.6 (side by side is fine) and pass -CudaPath "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6".'
    } elseif ($cudaVer -and $cudaVer -lt [version]'11.8') {
        Write-Fail ("CUDA {0} is too old" -f $cudaVer) 'Install CUDA Toolkit 12.x.'
    } else {
        Write-Ok ("CUDA toolkit {0} at {1}" -f $cudaVer, $cudaRoot)
        if ($env:CUDA_PATH -and ([System.IO.Path]::GetFullPath($env:CUDA_PATH).TrimEnd('\') -ne [System.IO.Path]::GetFullPath($cudaRoot).TrimEnd('\'))) {
            Write-Warn2 ("CUDA_PATH ({0}) differs from the toolkit being used ({1})" -f $env:CUDA_PATH, $cudaRoot) 'The build uses -CudaPath; make sure PATH does not put another CUDA bin\ first.'
        }
        if (-not $env:CUDA_PATH) { Write-Warn2 'CUDA_PATH environment variable is not set' 'The CUDA installer normally sets it; open a new terminal after installing.' }
    }
    # GPU generation vs toolkit
    if ($cudaVer -and $archList.Count -gt 0) {
        foreach ($a in $archList) {
            $av = [version]$a
            $need = if ($av -ge [version]'12.0') { [version]'12.8' } elseif ($av -ge [version]'10.0') { [version]'12.8' } elseif ($av -ge [version]'8.9') { [version]'11.8' } elseif ($av -ge [version]'8.0') { [version]'11.0' } else { [version]'9.0' }
            if ($cudaVer -lt $need) { Write-Fail ("GPU compute capability {0} needs CUDA >= {1}, found {2}" -f $a, $need, $cudaVer) 'Install a newer CUDA 12.x toolkit and pass -CudaPath.' }
        }
        if ($archList | Where-Object { [version]$_ -lt [version]'5.0' }) { Write-Fail 'Compute capability < 5.0 is not supported by CUDA 12.x' '' }
    }
} else {
    Write-Fail 'CUDA toolkit (nvcc.exe) not found' 'Install CUDA Toolkit 12.6: https://developer.nvidia.com/cuda-12-6-0-download-archive (custom install: CUDA > Development + Runtime + Visual Studio Integration). Then open a new terminal.'
}

# --- cuDNN (optional) ---
$cudnnInclude = $null; $cudnnLib = $null; $cudnnVer = $null; $useCudnn = $false
$cudnnRoots = @()
if ($CudnnRoot) { $cudnnRoots += $CudnnRoot }
if ($env:CUDNN_PATH) { $cudnnRoots += $env:CUDNN_PATH }
$cudnnRoots += @(Get-ChildItem (Join-Path $pf 'NVIDIA\CUDNN') -Directory -Filter 'v*' -ErrorAction SilentlyContinue |
        Sort-Object { try { [version]($_.Name.TrimStart('v')) } catch { [version]'0.0' } } -Descending | ForEach-Object { $_.FullName })
if ($cudaRoot) { $cudnnRoots += $cudaRoot }
$cudaMajor = if ($cudaVer) { [string]$cudaVer.Major } else { '12' }
foreach ($r in $cudnnRoots) {
    if (-not $r -or -not (Test-Path $r)) { continue }
    $incs = @(Get-ChildItem (Join-Path $r 'include') -Directory -Filter "$cudaMajor*" -ErrorAction SilentlyContinue | Sort-Object Name -Descending | ForEach-Object { $_.FullName }) + @((Join-Path $r 'include'))
    $libs = @(Get-ChildItem (Join-Path $r 'lib') -Directory -Filter "$cudaMajor*" -ErrorAction SilentlyContinue | Sort-Object Name -Descending | ForEach-Object { Join-Path $_.FullName 'x64' }) + @((Join-Path $r 'lib\x64'), (Join-Path $r 'lib'))
    $inc = $incs | Where-Object { (Test-Path (Join-Path $_ 'cudnn_version.h')) -or (Test-Path (Join-Path $_ 'cudnn.h')) } | Select-Object -First 1
    $lib = $libs | Where-Object { Test-Path (Join-Path $_ 'cudnn.lib') } | Select-Object -First 1
    if ($inc -and $lib) {
        $cudnnInclude = $inc; $cudnnLib = Join-Path $lib 'cudnn.lib'
        $hdr = Get-Content (Join-Path $inc $(if (Test-Path (Join-Path $inc 'cudnn_version.h')) { 'cudnn_version.h' } else { 'cudnn.h' })) -Raw
        $mj = [regex]::Match($hdr, '#define\s+CUDNN_MAJOR\s+(\d+)'); $mn = [regex]::Match($hdr, '#define\s+CUDNN_MINOR\s+(\d+)')
        if ($mj.Success) { $cudnnVer = [version]("{0}.{1}" -f $mj.Groups[1].Value, $(if ($mn.Success) { $mn.Groups[1].Value } else { '0' })) }
        break
    }
}
if ($cudnnInclude) {
    if ($cudnnVer -and $cudnnVer.Major -ge 8) { Write-Ok ("cuDNN {0}: include {1}, lib {2}" -f $cudnnVer, $cudnnInclude, $cudnnLib); $useCudnn = $true }
    else { Write-Warn2 ("cuDNN {0} found but OpenCV needs cuDNN 8 or 9" -f $cudnnVer) 'Install cuDNN 9 for CUDA 12: https://developer.nvidia.com/cudnn-downloads'; }
}
if (-not $useCudnn) {
    if ($RequireCudnn) { Write-Fail 'cuDNN not found (-RequireCudnn given)' 'Install cuDNN 9 for CUDA 12 (the Windows installer puts it under C:\Program Files\NVIDIA\CUDNN) or pass -CudnnRoot.' }
    else { Write-Warn2 'cuDNN not found - building WITHOUT cuDNN (cv2.dnn CUDA backend disabled)' 'Fine for this app (it only uses cv2.cuda filters / video). To enable: install cuDNN 9 for CUDA 12, or pass -CudnnRoot.' }
}

# --- NVIDIA Video Codec SDK (NVDEC / NVENC in cv2.cudacodec) ---
$nvdecReady = $false; $nvencReady = $false
$sdkNeedsCopy = $false; $sdkRoot = $null
if ($cudaRoot) {
    $haveHdr = (Test-Path (Join-Path $cudaRoot 'include\nvcuvid.h')) -and (Test-Path (Join-Path $cudaRoot 'include\cuviddec.h'))
    $haveLib = Test-Path (Join-Path $cudaRoot 'lib\x64\nvcuvid.lib')
    $haveEncHdr = Test-Path (Join-Path $cudaRoot 'include\nvEncodeAPI.h')
    $haveEncLib = Test-Path (Join-Path $cudaRoot 'lib\x64\nvencodeapi.lib')
    if ($haveHdr -and $haveLib) { $nvdecReady = $true; $nvencReady = ($haveEncHdr -and $haveEncLib) }
    else {
        $sdkCands = @()
        if ($VideoCodecSdk) { $sdkCands += $VideoCodecSdk }
        if ($env:VIDEO_CODEC_SDK) { $sdkCands += $env:VIDEO_CODEC_SDK }
        foreach ($base in @($WorkDir, 'C:\', 'C:\NVIDIA', (Join-Path $env:USERPROFILE 'Downloads'), $env:USERPROFILE, $pf)) {
            if ($base -and (Test-Path $base)) {
                $sdkCands += @(Get-ChildItem $base -Directory -Filter 'Video_Codec_SDK*' -ErrorAction SilentlyContinue | Sort-Object Name -Descending | ForEach-Object { $_.FullName })
            }
        }
        foreach ($c in $sdkCands) {
            if ($c -and (Test-Path (Join-Path $c 'Interface\nvcuvid.h')) -and (Test-Path (Join-Path $c 'Lib\x64\nvcuvid.lib'))) { $sdkRoot = $c; break }
        }
        if ($sdkRoot) {
            $sdkNeedsCopy = $true; $nvdecReady = $true
            $nvencReady = (Test-Path (Join-Path $sdkRoot 'Interface\nvEncodeAPI.h')) -and (Test-Path (Join-Path $sdkRoot 'Lib\x64\nvencodeapi.lib'))
            Write-Ok ("NVIDIA Video Codec SDK found at {0} -> will copy headers/libs into {1} (needs an elevated shell)" -f $sdkRoot, $cudaRoot)
            $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
            if (-not $isAdmin) { Write-Warn2 'Not running as Administrator - copying into Program Files will fail' 'Re-run this script from an elevated PowerShell, or copy Interface\*.h to <CUDA>\include and Lib\x64\*.lib to <CUDA>\lib\x64 yourself.' }
        }
    }
    if ($nvdecReady -and -not $sdkNeedsCopy) { Write-Ok ("Video Codec SDK headers+libs already in the CUDA folder (NVDEC: yes, NVENC: {0})" -f $nvencReady) }
    if (-not $nvdecReady) {
        $m = 'NVIDIA Video Codec SDK not found - cv2.cudacodec (NVDEC decode) will be compiled OUT (WITH_NVCUVID=OFF, WITH_NVCUVENC=OFF)'
        if ($RequireNvdec) { Write-Fail $m 'Download the SDK (free NVIDIA developer login) from https://developer.nvidia.com/video-codec-sdk , unpack it, and pass -VideoCodecSdk <folder>.' }
        else { Write-Warn2 $m 'The app falls back to ffmpeg/CPU decode, so this is optional. To enable: download https://developer.nvidia.com/video-codec-sdk , unpack, re-run with -VideoCodecSdk <folder> from an elevated shell. (The previous build on the old PC was made without it.)' }
    }
    foreach ($dll in 'nvcuvid.dll', 'nvEncodeAPI64.dll') {
        if (-not (Test-Path (Join-Path $env:SystemRoot "System32\$dll"))) { Write-Info ("{0} not in System32 (comes with the NVIDIA driver) - needed at run time for NVDEC/NVENC" -f $dll) }
    }
}

# --- Python ---
$py = $null
if (Test-Path -LiteralPath $PythonExe) {
    $tmpPy = Join-Path ([System.IO.Path]::GetTempPath()) ('ocvcuda_pyinfo_' + [guid]::NewGuid().ToString('N') + '.py')
    @'
import sys, os, json, sysconfig, glob
d = {}
d['version'] = '%d.%d.%d' % sys.version_info[:3]
d['tag'] = 'cp%d%d' % sys.version_info[:2]
d['bits'] = 64 if sys.maxsize > 2**32 else 32
d['exe'] = sys.executable
d['prefix'] = sys.prefix
d['base'] = sys.base_prefix
d['conda'] = os.path.isdir(os.path.join(sys.prefix, 'conda-meta')) or os.path.isdir(os.path.join(sys.base_prefix, 'conda-meta'))
d['venv'] = sys.prefix != sys.base_prefix
inc = sysconfig.get_config_var('INCLUDEPY') or os.path.join(sys.base_prefix, 'include')
d['include'] = inc
d['lib'] = os.path.join(sys.base_prefix, 'libs', 'python%d%d.lib' % sys.version_info[:2])
d['has_header'] = os.path.isfile(os.path.join(inc, 'Python.h'))
d['has_lib'] = os.path.isfile(d['lib'])
d['site'] = sysconfig.get_paths()['purelib']
import subprocess
d['numpy'] = None
try:
    # separate process: a broken numpy (e.g. conda env without activation) can hard-crash the interpreter
    r = subprocess.run([sys.executable, '-c', 'import numpy, json; print(json.dumps([numpy.__version__, numpy.get_include()]))'], capture_output=True, text=True)
    if r.returncode == 0:
        d['numpy'], d['numpy_include'] = json.loads(r.stdout.strip().splitlines()[-1])
        d['numpy_conda'] = bool(glob.glob(os.path.join(sys.prefix, 'conda-meta', 'numpy-[0-9]*.json')) or glob.glob(os.path.join(sys.base_prefix, 'conda-meta', 'numpy-[0-9]*.json')))
    else:
        d['numpy_err'] = (r.stderr or ('exit code %d' % r.returncode))[-300:]
except Exception as e:
    d['numpy_err'] = str(e)
print(json.dumps(d))
'@ | Set-Content -Path $tmpPy -Encoding ASCII
    $json = ''
    try {
        $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
        $oldPath = $env:PATH
        $pyDirProbe = Split-Path -Parent $PythonExe
        if (Test-Path (Join-Path $pyDirProbe 'conda-meta')) {   # emulate 'conda activate' so numpy/MKL DLLs resolve
            $env:PATH = (($pyDirProbe, (Join-Path $pyDirProbe 'Library\mingw-w64\bin'), (Join-Path $pyDirProbe 'Library\usr\bin'), (Join-Path $pyDirProbe 'Library\bin'), (Join-Path $pyDirProbe 'Scripts')) -join ';') + ';' + $env:PATH
        }
        $json = (& $PythonExe $tmpPy 2>&1 | Out-String).Trim()
        $env:PATH = $oldPath
        $ErrorActionPreference = $old
        $py = $json | ConvertFrom-Json
    } catch { $py = $null }
    if (-not $py) { Write-Fail ("Could not query {0}. Output was: {1}" -f $PythonExe, $json) 'Pass the full path to a working 64-bit python.exe.' }
    Remove-Item $tmpPy -ErrorAction SilentlyContinue
} else {
    Write-Fail ("PythonExe not found: {0}" -f $PythonExe) 'Pass -PythonExe with the full path of python.exe (3.9+ 64-bit, e.g. C:\Python311\python.exe or <venv>\Scripts\python.exe).'
}
if ($py) {
    if ($py.bits -ne 64) { Write-Fail '32-bit Python' 'Use a 64-bit Python.' }
    elseif ([version]$py.version -lt [version]'3.8') { Write-Fail ("Python {0} is too old" -f $py.version) 'Use Python 3.9 or newer.' }
    else { Write-Ok ("Python {0} x64 ({1}) -> wheel tag {2}-{2}-win_amd64" -f $py.version, $py.exe, $py.tag) }
    if (-not $py.has_header -or -not $py.has_lib) {
        Write-Fail ("Python development files missing (Python.h: {0}, {1}: {2})" -f $py.has_header, [System.IO.Path]::GetFileName($py.lib), $py.has_lib) 'Install Python from python.org (the default install includes include\ and libs\), not the Microsoft Store build.'
    }
    if ($py.numpy) {
        Write-Ok ("numpy {0} ({1})" -f $py.numpy, $py.numpy_include)
        if ([version]($py.numpy -replace '^(\d+\.\d+).*', '$1') -lt [version]'2.0') {
            Write-Warn2 ("numpy {0} < 2.0: the resulting wheel will NOT work with numpy 2.x" -f $py.numpy) 'pip install "numpy>=2.0,<3" into that Python first (numpy-2 headers produce a wheel that runs on numpy 1.26 AND 2.x).'
        }
    } else {
        Write-Fail ("numpy is not installed in {0}" -f $PythonExe) ('"{0}" -m pip install numpy' -f $PythonExe)
    }
    if ($py.conda) {
        $npConda = $py.PSObject.Properties['numpy_conda']
        if ($npConda -and $npConda.Value) {
            Write-Warn2 'This is a conda environment with CONDA numpy (MKL build)' 'conda numpy drags in MKL / libiomp5md.dll; mixing it with other OpenMP runtimes (torch, onnxruntime, ffmpeg-python deps) causes "OMP: Error #15 ... libiomp5md.dll already initialized". Prefer a python.org Python (or a venv of it) with pip numpy. If you must use conda: pip install numpy into the env, or `conda install "numpy>=2" nomkl`.'
        } else {
            Write-Warn2 'Python is a conda environment' 'Works, but keep conda\Library\bin out of PATH when you run the app (it contains its own ffmpeg, MKL and cuDNN copies).'
        }
    }
}

# --- disk ---
$driveRoot = [System.IO.Path]::GetPathRoot($WorkDir)
$needGB = $MinFreeGB
$pyds = @()
if (Test-Path (Join-Path $BuildDir 'lib\python3')) { $pyds = @(Get-ChildItem (Join-Path $BuildDir 'lib\python3') -Recurse -Filter 'cv2*.pyd' -ErrorAction SilentlyContinue) }
if ($pyds.Count -gt 0 -and -not $CleanBuild) { $needGB = [Math]::Min($MinFreeGB, 5); Write-Info 'existing finished build tree found - only incremental disk space is required' }
if ($driveRoot -and $driveRoot -notmatch '^\\\\') {
    $drv = Get-PSDrive -Name $driveRoot.Substring(0, 1) -ErrorAction SilentlyContinue
    if ($drv) {
        $freeGB = [Math]::Round($drv.Free / 1GB, 1)
        if ($freeGB -ge $needGB) { Write-Ok ("Disk: {0} GB free on {1} (need >= {2})" -f $freeGB, $driveRoot, $needGB) }
        else { Write-Fail ("Only {0} GB free on {1}; a full build needs >= {2} GB" -f $freeGB, $driveRoot, $needGB) 'Free up space, or pass -WorkDir on another drive (e.g. -WorkDir D:\opencv_build).' }
    }
}
if ($WorkDir -match '\s') { Write-Warn2 'WorkDir contains spaces' 'Use a short path without spaces, e.g. C:\opencv_build.' }
if ($WorkDir.Length -gt 40) { Write-Warn2 'WorkDir path is long' 'Windows 260-char path limits can break the build; prefer something short.' }

# --- RAM / jobs ---
$ramGB = [Math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
$cpus = [Environment]::ProcessorCount
if ($Jobs -le 0) { $Jobs = [Math]::Max(1, [Math]::Min($cpus, [int][Math]::Floor($ramGB / 2.5))) }
Write-Ok ("{0} logical CPUs, {1} GB RAM -> {2} parallel build jobs" -f $cpus, $ramGB, $Jobs)
if ($ramGB -lt 12) { Write-Warn2 ("Only {0} GB RAM" -f $ramGB) 'nvcc needs ~2 GB per job; use -Jobs 2 or 3 to avoid out-of-memory failures.' }

# --- existing sources ---
$needClone = @()
function Test-SourceTree([string]$dir, [string]$name, [bool]$checkVersionHpp) {
    if (-not (Test-Path $dir)) { Write-Info ("{0} not present -> will be cloned at tag {1}" -f $name, $OpenCVVersion); return $true }
    if ($checkVersionHpp) {
        $vh = Join-Path $dir 'modules\core\include\opencv2\core\version.hpp'
        if (Test-Path $vh) {
            $t = Get-Content $vh -Raw
            $ma = [regex]::Match($t, '#define\s+CV_VERSION_MAJOR\s+(\d+)').Groups[1].Value
            $mi = [regex]::Match($t, '#define\s+CV_VERSION_MINOR\s+(\d+)').Groups[1].Value
            $re = [regex]::Match($t, '#define\s+CV_VERSION_REVISION\s+(\d+)').Groups[1].Value
            $v = "$ma.$mi.$re"
            if ($v -eq $OpenCVVersion) { Write-Ok ("{0}: version.hpp says {1}" -f $name, $v); return $false }
            Write-Fail ("{0} at {1} is version {2}, not {3}" -f $name, $dir, $v, $OpenCVVersion) ("Delete it, choose another -WorkDir, or run: git -C `"$dir`" fetch --tags --depth 1 origin tag $OpenCVVersion; git -C `"$dir`" checkout $OpenCVVersion")
            return $false
        }
    }
    if ((Test-Path (Join-Path $dir '.git')) -and $git) {
        # -c safe.directory avoids git's "dubious ownership" refusal (tree created by Administrators / another user)
        # without touching the global git config.
        $safe = $dir -replace '\\', '/'
        $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
        $tag = (& $git -c "safe.directory=$safe" -C $dir describe --tags --exact-match HEAD 2>&1 | Out-String).Trim()
        $gitRc = $LASTEXITCODE
        $ErrorActionPreference = $old
        if ($gitRc -eq 0 -and $tag -eq $OpenCVVersion) { Write-Ok ("{0}: git tag {1}" -f $name, $tag); return $false }
        if ($gitRc -ne 0 -and $tag -match 'fatal: detected dubious|fatal: not a git|fatal: No names found|cannot describe|No tags can describe') {
            Write-Warn2 ("{0}: git cannot confirm the tag ({1})" -f $name, ($tag -split "`n")[0].Trim()) 'Make sure it is checked out at the release tag: git checkout 4.10.0'
            return $false
        }
        if ($gitRc -ne 0) {
            Write-Fail ("{0} is not at tag {1} (git: {2})" -f $name, $OpenCVVersion, ($tag -split "`n")[0].Trim()) ("git -C `"$dir`" fetch --depth 1 origin tag $OpenCVVersion ; git -C `"$dir`" checkout $OpenCVVersion")
            return $false
        }
        Write-Fail ("{0} is at tag '{1}', expected {2}" -f $name, $tag, $OpenCVVersion) ("git -C `"$dir`" fetch --depth 1 origin tag $OpenCVVersion ; git -C `"$dir`" checkout $OpenCVVersion")
        return $false
    }
    Write-Warn2 ("{0}: present but cannot verify it matches {1} (no git metadata)" -f $name, $OpenCVVersion) 'Make sure opencv and opencv_contrib come from the same release tag.'
    return $false
}
if ($git -or (Test-Path $SrcDir)) {
    if (Test-SourceTree $SrcDir 'opencv' $true) { $needClone += 'opencv' }
    if (Test-SourceTree $ContribDir 'opencv_contrib' $false) { $needClone += 'opencv_contrib' }
}

# --- existing build dir sanity ---
$cache = Join-Path $BuildDir 'CMakeCache.txt'
if ((Test-Path $cache) -and -not $CleanBuild) {
    $ct = Get-Content $cache -Raw
    $oldArch = [regex]::Match($ct, '(?m)^CUDA_ARCH_BIN:STRING=(.*)$').Groups[1].Value.Trim()
    $oldPy = [regex]::Match($ct, '(?m)^PYTHON3_EXECUTABLE:FILEPATH=(.*)$').Groups[1].Value.Trim()
    Write-Info ("existing build dir: CUDA_ARCH_BIN={0}, python={1}" -f $oldArch, $oldPy)
    if ($archList.Count -gt 0 -and $oldArch -and ($oldArch -ne ($archList -join ';'))) {
        Write-Warn2 ("existing build was configured for arch '{0}', you asked for '{1}'" -f $oldArch, ($archList -join ';')) 'Add -CleanBuild to rebuild every CUDA file for the new architecture (otherwise only changed files are recompiled).'
    }
    if ($py -and $oldPy -and ((Cm $oldPy).ToLower() -ne (Cm $py.exe).ToLower())) {
        Write-Warn2 'existing build dir was configured for a different Python' 'Add -CleanBuild to avoid mixing Python versions.'
    }
}

# ------------------------------------------------------------------------------------------------
# result of checks
# ------------------------------------------------------------------------------------------------
Write-Section 'check summary'
Write-Host ("{0} failure(s), {1} warning(s)" -f $script:Fails.Count, $script:Warns.Count)
foreach ($f in $script:Fails) { Write-Host ('  FAIL: ' + $f) -ForegroundColor Red }
foreach ($w in $script:Warns) { Write-Host ('  warn: ' + $w) -ForegroundColor Yellow }
if ($script:Fails.Count -gt 0 -and -not $Force) {
    if ($script:Dry) { Write-Host "`nDRY RUN finished: fix the FAIL items above before running without -DryRun." -ForegroundColor Yellow }
    else { Write-Host "`nAborting: fix the FAIL items above (or pass -Force to ignore them)." -ForegroundColor Red }
    # In dry-run we still print the plan below so you can review it.
    if (-not $script:Dry) { exit 1 }
}

# ------------------------------------------------------------------------------------------------
# 2. sources
# ------------------------------------------------------------------------------------------------
Write-Section '2. sources'
if ($script:Dry) { Write-Info 'dry run: no directories are created' }
elseif (-not (Test-Path $WorkDir)) { New-Item -ItemType Directory -Path $WorkDir | Out-Null }
if ($needClone -contains 'opencv') {
    $rc = Invoke-Native $git @('clone', '--branch', $OpenCVVersion, '--depth', '1', 'https://github.com/opencv/opencv.git', $SrcDir)
    if ($rc -ne 0) { throw "git clone opencv failed ($rc)" }
}
if ($needClone -contains 'opencv_contrib') {
    $rc = Invoke-Native $git @('clone', '--branch', $OpenCVVersion, '--depth', '1', 'https://github.com/opencv/opencv_contrib.git', $ContribDir)
    if ($rc -ne 0) { throw "git clone opencv_contrib failed ($rc)" }
}
if ($needClone.Count -eq 0) { Write-Ok 'sources already present at the right version' }

# Video Codec SDK -> into the CUDA folder (OpenCV 4.10 searches only there)
if ($sdkNeedsCopy) {
    Write-Info 'copying Video Codec SDK headers/libs into the CUDA toolkit folder'
    $copies = @(
        @{ From = (Join-Path $sdkRoot 'Interface\nvcuvid.h'); To = (Join-Path $cudaRoot 'include') },
        @{ From = (Join-Path $sdkRoot 'Interface\cuviddec.h'); To = (Join-Path $cudaRoot 'include') },
        @{ From = (Join-Path $sdkRoot 'Interface\nvEncodeAPI.h'); To = (Join-Path $cudaRoot 'include') },
        @{ From = (Join-Path $sdkRoot 'Lib\x64\nvcuvid.lib'); To = (Join-Path $cudaRoot 'lib\x64') },
        @{ From = (Join-Path $sdkRoot 'Lib\x64\nvencodeapi.lib'); To = (Join-Path $cudaRoot 'lib\x64') }
    )
    foreach ($c in $copies) {
        if (-not (Test-Path $c.From)) { Write-Info ("  (skip, not in SDK) {0}" -f $c.From); continue }
        Write-Host ("  copy {0} -> {1}" -f $c.From, $c.To)
        if (-not $script:Dry) {
            try { Copy-Item -LiteralPath $c.From -Destination $c.To -Force }
            catch { throw ("Cannot write to {0}: {1}`nRun this script from an elevated PowerShell, or copy the files manually." -f $c.To, $_.Exception.Message) }
        }
    }
}

# ------------------------------------------------------------------------------------------------
# 3. configure
# ------------------------------------------------------------------------------------------------
Write-Section '3. CMake configure'
if ($CleanBuild -and (Test-Path $BuildDir)) {
    Write-Info ("-CleanBuild: removing {0}" -f $BuildDir)
    if (-not $script:Dry) { Remove-Item -Recurse -Force $BuildDir }
}
$onOff = { param($b) if ($b) { 'ON' } else { 'OFF' } }
$cfg = New-Object System.Collections.Generic.List[string]
$cfg.AddRange([string[]]@('-S', $SrcDir, '-B', $BuildDir, '-G', 'Visual Studio 17 2022', '-A', 'x64'))
if ($vsPath) { $cfg.Add('-DCMAKE_GENERATOR_INSTANCE=' + (Cm $vsPath)) }
$cfg.AddRange([string[]]@(
        '-DCMAKE_BUILD_TYPE=Release',
        ('-DOPENCV_EXTRA_MODULES_PATH=' + (Cm (Join-Path $ContribDir 'modules'))),
        '-DBUILD_SHARED_LIBS=ON', '-DBUILD_opencv_world=OFF',
        '-DBUILD_TESTS=OFF', '-DBUILD_PERF_TESTS=OFF', '-DBUILD_EXAMPLES=OFF', '-DBUILD_DOCS=OFF', '-DBUILD_opencv_apps=OFF',
        '-DBUILD_JAVA=OFF', '-DBUILD_opencv_java=OFF', '-DBUILD_opencv_python2=OFF', '-DBUILD_opencv_python_tests=OFF',
        '-DOPENCV_ENABLE_NONFREE=OFF', '-DENABLE_FAST_MATH=ON', '-DCPU_BASELINE=SSE3',
        '-DWITH_FFMPEG=ON', '-DWITH_OPENCL=ON',
        '-DWITH_CUDA=ON', '-DCUDA_FAST_MATH=ON',
        ('-DCUDA_ARCH_BIN=' + ($archList -join ';')), ('-DCUDA_ARCH_PTX=' + $archPtx),
        ('-DWITH_CUDNN=' + (& $onOff $useCudnn)), ('-DOPENCV_DNN_CUDA=' + (& $onOff $useCudnn)),
        ('-DWITH_NVCUVID=' + (& $onOff $nvdecReady)), ('-DWITH_NVCUVENC=' + (& $onOff $nvencReady)),
        '-DBUILD_opencv_python3=ON'
    ))
if ($cudaRoot) { $cfg.Add('-DCUDA_TOOLKIT_ROOT_DIR=' + (Cm $cudaRoot)) }
if ($useCudnn) {
    $cfg.Add('-DCUDNN_INCLUDE_DIR=' + (Cm $cudnnInclude)); $cfg.Add('-DCUDNN_LIBRARY=' + (Cm $cudnnLib))
}
if ($py) {
    $cfg.Add('-DPYTHON3_EXECUTABLE=' + (Cm $py.exe)); $cfg.Add('-DPYTHON_DEFAULT_EXECUTABLE=' + (Cm $py.exe))
    $cfg.Add('-DPYTHON3_INCLUDE_DIR=' + (Cm $py.include)); $cfg.Add('-DPYTHON3_LIBRARY=' + (Cm $py.lib))
    if ($py.numpy) { $cfg.Add('-DPYTHON3_NUMPY_INCLUDE_DIRS=' + (Cm $py.numpy_include)) }
    $cfg.Add('-DPYTHON3_PACKAGES_PATH=' + (Cm $py.site))
}
if ($cmakeVer -and $cmakeVer -ge [version]'3.31') { $cfg.Add('-DCMAKE_POLICY_VERSION_MINIMUM=3.5') }   # CMake 4.x dropped compat with cmake_minimum_required < 3.5 used by bundled 3rd-party code
if ($AllowUnsupportedCompiler) { $cfg.Add('-DCUDA_NVCC_FLAGS=-allow-unsupported-compiler') }
foreach ($e in $ExtraCMakeArgs) { if ($e) { $cfg.Add($e) } }

if (-not $script:Dry -and -not (Test-Path $WorkDir)) { New-Item -ItemType Directory -Path $WorkDir | Out-Null }
$rc = Invoke-Native $cmake $cfg.ToArray() $LogFile
if ($rc -ne 0) {
    throw ("CMake configure failed ({0}). See {1}. Typical causes: nvcc rejects the Visual Studio version (use -AllowUnsupportedCompiler), CUDA not found (-CudaPath), no internet for the ffmpeg/ippicv downloads." -f $rc, $LogFile)
}
if (-not $script:Dry) {
    $summary = Select-String -Path $LogFile -Pattern 'NVIDIA CUDA|cuDNN:|NVCUVID|NVCUVENC|Found NVCUVID|Found NVCUVENC|Python 3:|Interpreter|numpy' -ErrorAction SilentlyContinue | Select-Object -Last 14
    foreach ($s in $summary) { Write-Info $s.Line.Trim() }
}

# ------------------------------------------------------------------------------------------------
# 4. build
# ------------------------------------------------------------------------------------------------
Write-Section ("4. build Release ({0} jobs)" -f $Jobs)
Write-Info 'this takes 1-2 hours on a fresh tree; it is safe to re-run (incremental).'
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$rc = Invoke-Native $cmake @('--build', $BuildDir, '--config', 'Release', '--parallel', "$Jobs") $LogFile
if ($rc -ne 0) { throw ("Build failed ({0}). Search {1} for 'error'. Out-of-memory / nvcc crashes: re-run with a lower -Jobs." -f $rc, $LogFile) }
if (-not $script:Dry) {
    Write-Ok ("build finished in {0:N0} min" -f $sw.Elapsed.TotalMinutes)
    $pyd = Get-ChildItem (Join-Path $BuildDir 'lib\python3') -Recurse -Filter 'cv2*.pyd' -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $pyd) { throw 'Build reported success but no cv2*.pyd was produced (python3 module not built?). Check the configure log for the "Python 3" section.' }
    Write-Ok ("python module: {0}" -f $pyd.FullName)
}

# ------------------------------------------------------------------------------------------------
# 5. wheel
# ------------------------------------------------------------------------------------------------
Write-Section '5. package wheel'
if ($SkipWheel) { Write-Info '-SkipWheel given' }
else {
    $pkg = Join-Path $script:ScriptDir 'package_wheel.py'
    if (-not (Test-Path $pkg)) { throw "package_wheel.py not found next to this script ($pkg)" }
    $rc = Invoke-Native $PythonExe @($pkg, '--build-dir', $BuildDir, '--out-dir', $WheelDir) $LogFile
    if ($rc -ne 0) { throw "package_wheel.py failed ($rc)" }
}

# ------------------------------------------------------------------------------------------------
# 6. next steps
# ------------------------------------------------------------------------------------------------
Write-Section '6. next steps'
if ($script:Dry) { Write-Host 'DRY RUN complete - nothing was changed. Remove -DryRun to build.' -ForegroundColor Yellow }
$wheelHint = Join-Path $WheelDir ('opencv_cuda-' + $OpenCVVersion + '+*.whl')
$pyShown = if ($py) { $py.exe } else { $PythonExe }
Write-Host @"

  1. Remove every pip OpenCV that would overwrite the CUDA build (they all own the same cv2/ folder):
       "$pyShown" -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless

  2. Install the wheel (no dependency resolution, so pip cannot pull opencv-python back in):
       "$pyShown" -m pip install --force-reinstall --no-deps "$wheelHint"

  3. Verify (functional parity GPU vs CPU, NVDEC probe, optional benchmark):
       "$pyShown" "$(Join-Path $script:ScriptDir 'verify_opencv_cuda.py')" --bench

  4. Packages such as pyiqa depend on opencv-python-headless: install them with  pip install --no-deps <pkg>
     and re-run step 3 afterwards - it fails loudly if a pip opencv-python* package came back.

  The wheel needs on the machine where it is installed: NVIDIA driver, CUDA $cudaMajor.x runtime DLLs
  (CUDA Toolkit), cuDNN $(if ($cudnnVer) { $cudnnVer.Major } else { '9' }).x, VC++ redistributable. See README_OPENCV_CUDA.md.
  Full log: $LogFile
"@

if ($script:Dry -and $script:Fails.Count -gt 0) { exit 1 }
exit 0
