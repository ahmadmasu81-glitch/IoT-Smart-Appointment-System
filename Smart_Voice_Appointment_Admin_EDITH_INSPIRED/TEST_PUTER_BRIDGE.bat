@echo off
setlocal
cd /d "%~dp0"
title Smart Voice Appointment - Puter Gemini Bridge
set "PUTER_URL=http://127.0.0.1:8000/puter-bridge"
echo Opening Puter Gemini Bridge...
start "" "%PUTER_URL%"
echo.
echo In the browser:
echo  1. Click Enable Puter AI.
echo  2. Complete any temporary-account/authorization prompt.
echo  3. Click Test Gemini response.
echo.
echo This uses Puter.js. No Google Gemini API key is required.
echo Keep the page open during ESP32 use.
pause
