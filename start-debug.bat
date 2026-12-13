@echo off
rem Same as start.bat, but with a console window showing all log output (for troubleshooting).
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
"%~dp0.venv\Scripts\python.exe" "%~dp0meeting_copilot.py" %*
pause
