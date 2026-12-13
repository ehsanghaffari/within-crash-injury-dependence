@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>&1
if errorlevel 1 (
 echo Python not found. Activate the original v1.1 Python environment.
 exit /b 1
)
python -u run_recovery.py %*
set RC=%ERRORLEVEL%
if not "%RC%"=="0" echo Recovery failed or stopped. Original checkpoints have not been retrained or overwritten.
exit /b %RC%
