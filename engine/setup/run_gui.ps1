<#
.SYNOPSIS  Launch the 4K Video Comparator GUI with the project's environment.
.DESCRIPTION
    Environment resolution: $env:VC_ENV  ->  setup\env.path (written by setup_windows.ps1)  ->  <project>\.venv
    For a (python-only) conda env the env's Library\bin etc. are put on PATH, which is what
    'conda activate' does; a venv needs nothing.
#>
param([Parameter(ValueFromRemainingArguments = $true)] [string[]]$Rest)
$root = Split-Path -Parent $PSScriptRoot
$py = $null; $kind = 'venv'; $prefix = $null
if ($env:VC_ENV) {
    $prefix = $env:VC_ENV
    $py = Join-Path $prefix 'Scripts\python.exe'
    if (-not (Test-Path $py)) { $py = Join-Path $prefix 'python.exe' }
}
elseif (Test-Path (Join-Path $PSScriptRoot 'env.path')) {
    foreach ($l in Get-Content (Join-Path $PSScriptRoot 'env.path')) {
        $k, $v = $l -split '=', 2
        switch ($k.ToLower()) { 'python' { $py = $v } 'kind' { $kind = $v } 'prefix' { $prefix = $v } }
    }
}
if (-not $py) { $py = Join-Path $root '.venv\Scripts\python.exe' }
if (-not (Test-Path $py)) { Write-Host "Python environment not found: $py`nRun setup\setup_windows.bat first." -ForegroundColor Red; exit 1 }
if ($kind -eq 'conda' -and $prefix) {
    $dirs = @($prefix, "$prefix\Library\mingw-w64\bin", "$prefix\Library\usr\bin", "$prefix\Library\bin", "$prefix\Scripts") | Where-Object { Test-Path $_ }
    $env:PATH = ($dirs -join ';') + ';' + $env:PATH
}
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONNOUSERSITE = '1'
# Tools placed next to the program by the single-file installer (installer\provision.ps1).
foreach ($d in @((Join-Path $root 'tools\bin'), (Join-Path $root 'ffmpeg\bin'))) { if (Test-Path $d) { $env:PATH = "$d;$env:PATH" } }
Set-Location $root
& $py (Join-Path $root 'video_comparator_gui.py') @Rest
exit $LASTEXITCODE
