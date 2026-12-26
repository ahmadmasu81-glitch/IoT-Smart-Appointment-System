@echo off
setlocal
net session >nul 2>&1
if errorlevel 1 (
  echo ERROR: Right-click this file and choose "Run as administrator".
  pause
  exit /b 1
)
netsh advfirewall firewall add rule name="Smart Voice Appointment HTTP 8000" dir=in action=allow protocol=TCP localport=8000 profile=private
netsh advfirewall firewall add rule name="Smart Voice Appointment mDNS 5353" dir=in action=allow protocol=UDP localport=5353 profile=private
echo.
echo Firewall rules added for Private networks only.
echo Do not enable these rules on Public Wi-Fi networks.
pause
