@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
if not exist ".venv\Scripts\python.exe" (
  echo Python virtual environment not found.
  echo First run START_BACKEND.bat once to install dependencies.
  pause
  exit /b 1
)
set "PY=.venv\Scripts\python.exe"
echo ========================================================
echo SMART VOICE APPOINTMENT - LOCAL MOCK TEST SUITE
echo ========================================================
for %%T in (TEST_PUTER_OFFLINE_BOOKING_FALLBACK.py TEST_LOCAL_FLOW.py TEST_FLEXIBLE_PATIENT_ANSWER_LOGIC.py TEST_NLP_SLOT_FILLER.py TEST_NLP_FORM_FILL.py TEST_TIME_AMPM_MULTILINGUAL.py TEST_EXPECTED_ANSWER_ROUTING.py TEST_NATURAL_PUTER_CONVERSATION.py TEST_FULL_PUTER_VOICE_ASSISTANT.py TEST_PUTER_QUESTION_ROUTING.py TEST_PUTER_BRIDGE.py TEST_SLOT_VALIDATION.py TEST_ADMIN_DASHBOARD.py TEST_AUTO_OPEN_AND_REFRESH.py TEST_CONVERSATION_CONSOLE.py TEST_TTS_VOICE_PROFILE.py TEST_TTS_FILE_CACHE.py TEST_MDNS_HOSTNAME.py TEST_FIRMWARE_NO_STATIC_IPV4.py) do (
  echo.
  set "FAILING_TEST=%%T"
  echo [RUN] %%T
  "%PY%" "%%T"
  if errorlevel 1 goto :fail
)
echo.
echo ALL LOCAL MOCK TESTS PASSED.
echo Note: this does not replace a live Puter Gemini or hardware test.
pause
exit /b 0
:fail
echo.
echo TEST FAILED: %FAILING_TEST%
pause
exit /b 1
