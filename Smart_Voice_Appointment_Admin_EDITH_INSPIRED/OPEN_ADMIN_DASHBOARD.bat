@echo off
setlocal
set "HEALTH_URL=http://127.0.0.1:8000/health"
set "ADMIN_URL=http://127.0.0.1:8000/admin"
set "PUTER_URL=http://127.0.0.1:8000/puter-bridge"
for /L %%I in (1,1,60) do (
  powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $r=Invoke-WebRequest -Uri '%HEALTH_URL%' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 }; exit 1 } catch { exit 1 }" >nul 2>&1
  if not errorlevel 1 (
    start "" "%PUTER_URL%"
    timeout /t 2 /nobreak >nul
    start "" "%ADMIN_URL%"
    echo Puter Gemini Bridge opened at %PUTER_URL%
    echo Click "Enable Puter AI" once, then optionally click "Test Gemini response".
    exit /b 0
  )
  timeout /t 1 /nobreak >nul
)
echo Could not detect backend readiness within 60 seconds.
echo Open manually after checking backend logs:
echo %PUTER_URL%
echo %ADMIN_URL%
exit /b 1
