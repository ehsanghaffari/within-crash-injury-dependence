@echo off
setlocal
cd /d "%~dp0"
echo =====================================================
echo PennDOT-MDT Phase 0 v0.4.2 - audit only (2016-2022)
echo No Montana, no 2023-2025, no model training.
echo =====================================================
where python >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not available on PATH. Activate your Python environment first.
    exit /b 1
)
python -c "import pandas, numpy; assert __import__('sys').version_info >= (3,9); print('pandas',pandas.__version__,'numpy',numpy.__version__)"
if errorlevel 1 (
    echo ERROR: install dependencies using python -m pip install -r requirements.txt
    exit /b 1
)
python -u "%~dp001_run_audit.py" %*
if errorlevel 1 (
    echo ERROR: audit failed. Check audit.log and run_metadata.json.
    exit /b 1
)
echo Audit finished. Review Output\Phase_0_PennDOT_Audit before training.
endlocal
