@echo off
rem Internal helper: resolves the Python environment for the launchers.
rem Sets VC_PY (python.exe), VC_ROOT (project root). Order of precedence:
rem   1. %VC_ENV%                  - env directory chosen by the user
rem   2. setup\env.path            - written by setup_windows.ps1
rem   3. <project>\.venv
set "VC_ROOT=%~dp0.."
set "VC_PY="
set "VC_KIND=venv"
set "VC_PREFIX="
if not defined VC_ENV goto :nouser
set "VC_PREFIX=%VC_ENV%"
set "VC_PY=%VC_ENV%\Scripts\python.exe"
if not exist "%VC_PY%" set "VC_PY=%VC_ENV%\python.exe"
goto :found
:nouser
if exist "%~dp0env.path" (
  for /f "usebackq tokens=1,* delims==" %%a in ("%~dp0env.path") do (
    if /i "%%a"=="python" set "VC_PY=%%b"
    if /i "%%a"=="kind" set "VC_KIND=%%b"
    if /i "%%a"=="prefix" set "VC_PREFIX=%%b"
  )
)
if not defined VC_PY set "VC_PY=%~dp0..\.venv\Scripts\python.exe"
:found
if not exist "%VC_PY%" (
  echo ERROR: Python environment not found: %VC_PY%
  echo Run setup\setup_windows.bat first ^(add -Gpu -Neural for the full stack^).
  exit /b 1
)
rem Python-only conda env: python.exe needs the env's Library\bin on PATH (what 'conda activate' does).
if /i "%VC_KIND%"=="conda" (
  set "PATH=%VC_PREFIX%;%VC_PREFIX%\Library\mingw-w64\bin;%VC_PREFIX%\Library\usr\bin;%VC_PREFIX%\Library\bin;%VC_PREFIX%\Scripts;%PATH%"
)
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set PYTHONNOUSERSITE=1
rem Tools placed next to the program by the single-file installer (installer\provision.ps1).
if exist "%VC_ROOT%\ffmpeg\bin\ffmpeg.exe" set "PATH=%VC_ROOT%\ffmpeg\bin;%PATH%"
if exist "%VC_ROOT%\tools\bin" set "PATH=%VC_ROOT%\tools\bin;%PATH%"
exit /b 0
