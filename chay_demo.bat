@echo off
rem Sets up the demo on first run, then starts it. Needs Python 3.10 - 3.13.
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo First run: creating the Python environment. This downloads several GB.
  py -3 -m venv .venv || python -m venv .venv
)
"%PY%" -c "import torch, torchvision" 2>nul
if errorlevel 1 (
  where nvidia-smi >nul 2>nul
  if errorlevel 1 (
    "%PY%" -m pip install torch==2.11.0 torchvision==0.26.0
  ) else (
    "%PY%" -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
  )
)
"%PY%" -c "import torch, torchvision, ultralytics, cv2, PIL, imageio_ffmpeg, huggingface_hub" 2>nul
if errorlevel 1 "%PY%" -m pip install -r requirements-demo.txt
"%PY%" demo\tai_trong_so.py
if errorlevel 1 (
  echo Demo weights are missing. See the message above.
  pause
  exit /b 1
)
start "" /min cmd /c "timeout /t 15 >nul & start http://127.0.0.1:8501"
"%PY%" demo\app.py
pause
