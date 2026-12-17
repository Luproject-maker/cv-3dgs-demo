@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Python environment missing. See README.md for setup.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -X utf8 viewer.py --open-browser
if errorlevel 1 pause
