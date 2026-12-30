@echo off
setlocal
cd /d "%~dp0"
py -3 -c "import sys" >nul 2>&1
if errorlevel 1 (
    python start.py
) else (
    py -3 start.py
)
if errorlevel 1 (
    echo Install Python 3.10 or newer and extract the complete ZIP into a folder.
    pause
)
endlocal
