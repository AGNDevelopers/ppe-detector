@echo off
rem Start PPE Detection and open it in the browser.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Python environment missing: see README.md "Setup on a new PC".
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -I ppe_web.py --open
pause
