@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>&1
if errorlevel 1 (
 echo Python not found. Activate your previous pilot environment.
 exit /b 1
)
python -u run_step5.py %*
set RC=%ERRORLEVEL%
if not "%RC%"=="0" echo Step 5 failed or stopped. Preserve original and new checkpoints. See console and REVIEW_RESULTS.zip if created.
exit /b %RC%
