@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo Khong tim thay moi truong .venv. Hay cai dat moi truong du an truoc.
  pause
  exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" "%~dp0ung_dung_video.py"
