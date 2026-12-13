@echo off
setlocal
cd /d "%~dp0"
python -u run_step6_final.py %*
exit /b %ERRORLEVEL%
