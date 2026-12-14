@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Follow the Windows setup instructions in README.md first.
  exit /b 1
)
".venv\Scripts\python.exe" -I -S -c "pass" >nul 2>&1
if errorlevel 1 (
  powershell.exe -NoProfile -File "scripts\Repair-ProjectPython.ps1" -Target app
  if errorlevel 1 (
    pause
    exit /b 1
  )
)
".venv\Scripts\python.exe" run.py --open
