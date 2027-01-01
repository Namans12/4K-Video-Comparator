@echo off
rem CLI:  setup\run_cli.bat video1.mkv video2.mkv [--fast|--accurate] ...
rem Runs from the CALLER's current directory (relative video paths and the default
rem comparison_report.* outputs resolve there); config.yaml / models\ are located
rem relative to the code, so the working directory does not matter.
setlocal
call "%~dp0_env.bat" || exit /b 1
"%VC_PY%" "%VC_ROOT%\video_comparator.py" %*
exit /b %ERRORLEVEL%
