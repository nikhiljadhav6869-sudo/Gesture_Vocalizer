@echo off
setlocal
cd /d "%~dp0.."
if not exist ".local\board-tools\Scripts\python.exe" (
  echo Follow the one-time PlatformIO setup in hardware\README.md first.
  pause
  exit /b 1
)
".local\board-tools\Scripts\python.exe" hardware\setup_glove.py
set "result=%errorlevel%"
pause
exit /b %result%
