@echo off
setlocal
ipconfig | findstr /i /c:"IPv4 Address" /c:"Wireless LAN adapter Wi-Fi"
echo.
echo Normal access: http://smartvoice.local:8000/admin
echo If mDNS does not work on a multi-adapter PC, put the Wi-Fi IPv4 shown above into MDNS_ADVERTISE_IP in backend\.env.
echo The ESP32 resolves smartvoice.local automatically; do not copy an IP into the firmware.
pause
