@echo off
rem Starts Meeting Copilot without a console window. Logs: %LOCALAPPDATA%\MeetingCopilot\log.txt
rem Optional: start.bat --title "Weekly sync" --context "C:\path\to\project-folder"
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0meeting_copilot.py" %*
