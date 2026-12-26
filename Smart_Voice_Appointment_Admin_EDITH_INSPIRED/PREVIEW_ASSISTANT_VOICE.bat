@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
if not exist ".venv\Scripts\python.exe" (
  echo First run START_BACKEND.bat once to install packages.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" PREVIEW_ASSISTANT_VOICE.py
pause
