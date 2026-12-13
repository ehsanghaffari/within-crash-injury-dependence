@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>&1
if errorlevel 1 (
 echo Python not found. Activate the same environment used for Step 5.
 exit /b 1
)
python -u run_step6.py %*
set RC=%ERRORLEVEL%
if not "%RC%"=="0" echo Step 6 stopped. Preserve all checkpoints. Send REVIEW_RESULTS.zip or console traceback.
exit /b %RC%
