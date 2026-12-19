@echo off
setlocal
cd /d "%~dp0"
set "GV_CHECK="
if /i "%~1"=="--check" set "GV_CHECK=1"
if not exist ".venv\Scripts\python.exe" (
  echo Follow the Windows setup instructions in README.md first.
  goto failed
)
".venv\Scripts\python.exe" -I -S -c "pass" >nul 2>&1
if errorlevel 1 (
  powershell.exe -NoProfile -File "scripts\Repair-ProjectPython.ps1" -Target app
  if errorlevel 1 goto failed
)
if defined GV_CHECK (
  ".venv\Scripts\python.exe" -E -s run.py --check
) else (
  ".venv\Scripts\python.exe" -E -s run.py --open
)
if errorlevel 1 goto failed
exit /b 0

:failed
echo Gesture Vocalizer could not start. See the error above and README.md under Recovery.
if not defined GV_CHECK pause
exit /b 1
