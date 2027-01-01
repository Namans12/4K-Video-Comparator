@echo off
rem Suite CLI:  setup\run_suite.bat facts FILES   (or score, rank, compare; devices and version need no files) [options]
rem Runs from the CALLER's current directory (relative file paths resolve there); PYTHONPATH makes
rem the videosuite package importable from any folder, so no cd is needed.
setlocal
call "%~dp0_env.bat" || exit /b 1
set "PYTHONPATH=%VC_ROOT%;%PYTHONPATH%"
"%VC_PY%" -m videosuite %*
exit /b %ERRORLEVEL%
