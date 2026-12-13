@echo off
setlocal
cd /d "%~dp0"
python run_2023.py %*
if errorlevel 1 (
  echo 2023 evaluation stopped. Preserve checkpoints and inspect ERROR.txt.
  exit /b 1
)
