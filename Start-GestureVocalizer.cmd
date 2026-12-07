@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Follow the Windows setup instructions in README.md first.
  exit /b 1
)
".venv\Scripts\python.exe" run.py --open
