@echo off
setlocal
cd /d "%~dp0"
title AI Patient Conversation Flow
if not exist ".venv\Scripts\python.exe" (
  echo ERROR: Python virtual environment is missing. Run START_BACKEND.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" "conversation_console.py"
echo.
echo Conversation viewer stopped.
pause
