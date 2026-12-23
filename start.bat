@echo off
rem Double-click to run. The first run creates .venv and installs the packages.
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    py -3 -m venv .venv 2>nul || python -m venv .venv
    if errorlevel 1 (
        echo Python 3.10 or newer is needed: https://www.python.org/downloads/
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check -e ".[dev,search]"
if errorlevel 1 (
    echo Installing the packages failed. Check the internet connection and the message above.
    pause
    exit /b 1
)

echo.
echo Health check: http://127.0.0.1:8000/health
echo Press Ctrl+C to stop.
echo.
".venv\Scripts\python.exe" -m app
pause
