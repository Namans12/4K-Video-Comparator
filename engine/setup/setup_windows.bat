@echo off
rem ==========================================================================
rem  One-click wrapper for setup_windows.ps1 (bypasses the ExecutionPolicy for
rem  this run only; nothing is changed system-wide).
rem  Usage:  setup\setup_windows.bat [-Gpu] [-Neural] [-Server] [-Dev]
rem                                  [-OpenCVWheel <path>] [-EnvPath <dir>]
rem                                  [-CondaEnvName <name>] [-Python <exe>]
rem                                  [-Recreate] [-DryRun]
rem ==========================================================================
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_windows.ps1" %*
set RC=%ERRORLEVEL%
if not "%RC%"=="0" (
  echo.
  echo Setup exited with code %RC%.
)
exit /b %RC%
