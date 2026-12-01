@echo off
rem Start Label Studio (labelling PPE frames) and open it in the browser.
rem Login: .labelstudio\credentials.json. Stop it with: tools\labelstudio.py stop
cd /d "%~dp0"
if not exist ".venv-label\Scripts\label-studio.exe" (
  echo Label Studio is not installed. Run:
  echo   python -m venv .venv-label
  echo   .venv-label\Scripts\pip install label-studio
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -I tools\labelstudio.py start --open
pause
