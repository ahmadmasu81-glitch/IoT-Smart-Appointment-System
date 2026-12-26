@echo off
setlocal
cd /d "%~dp0"
title Smart Voice Appointment - E.D.I.T.H.-Inspired Neural Voice + Puter Gemini

where py >nul 2>&1
if errorlevel 1 (
  echo ERROR: Python launcher ^(py^) not found. Install Python 3.11 or 3.12 and enable Add Python to PATH.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating Python virtual environment...
  py -3 -m venv .venv
  if errorlevel 1 (
    echo ERROR: Could not create virtual environment. Make sure Python 3.11 or 3.12 is installed.
    pause
    exit /b 1
  )
)

echo Installing/checking required packages...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo ERROR: Dependency installation failed. Check internet connection and CMD output above.
  pause
  exit /b 1
)

if not exist "backend\.env" copy "backend\.env.example" "backend\.env" >nul

echo.
echo Admin Dashboard on this PC: http://127.0.0.1:8000/admin
echo Android / same Wi-Fi: http://smartvoice.local:8000/admin
echo Admin username: admin
echo Admin password is configured in backend\.env. Default for local setup: ChangeMe123!
echo IMPORTANT: Change ADMIN_PASSWORD before allowing access from another device.
echo.
echo Starting E.D.I.T.H.-inspired backend on 0.0.0.0:8000 with mDNS hostname smartvoice.local
echo Puter.js Gemini generates the greeting and natural follow-up questions; Python validates every booking field and controls saving.
echo No Google Gemini API key is used. Keep the Puter bridge page open and click Enable Puter AI once. If Puter is offline, OPD booking continues with local backup questions; only unrelated questions say Gemini is not active.
echo The Puter bridge and admin webpage will open automatically when the backend is ready.
echo A second CMD window will show only the AI questions and patient answers.
if not exist "runtime" mkdir "runtime"
if exist "runtime\conversation_flow.log" del /q "runtime\conversation_flow.log"
type nul > "runtime\conversation_flow.log"
start "AI Patient Conversation Flow" "%~dp0SHOW_CONVERSATION_FLOW.bat"
start "Smart Voice Appointment Browser Launcher" /min "%~dp0OPEN_ADMIN_DASHBOARD.bat"
".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --log-level warning
pause
