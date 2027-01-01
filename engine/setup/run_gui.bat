@echo off
rem Launch the 4K Video Comparator GUI with the project's environment.
setlocal
call "%~dp0_env.bat" || exit /b 1
cd /d "%VC_ROOT%"
"%VC_PY%" video_comparator_gui.py %*
if errorlevel 1 (
  echo.
  echo GUI exited with an error. Run:  "%VC_PY%" setup\verify_env.py --gpu --neural
  pause
)
