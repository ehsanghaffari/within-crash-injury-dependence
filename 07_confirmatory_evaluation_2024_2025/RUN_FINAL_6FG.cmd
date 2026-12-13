@echo off
setlocal
cd /d "%~dp0"
python run_final_6fg.py %*
if errorlevel 1 (
  echo Final campaign stopped. Preserve checkpoints and inspect ERROR.txt.
  exit /b 1
)
