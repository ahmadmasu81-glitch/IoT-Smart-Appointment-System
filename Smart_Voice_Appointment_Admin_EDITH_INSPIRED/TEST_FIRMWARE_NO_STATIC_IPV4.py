"""Ensure ESP32 firmware never needs a manually edited server IPv4 address."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
SKETCH = ROOT / "firmware" / "SmartVoiceAppointment" / "SmartVoiceAppointment.ino"
source = SKETCH.read_text(encoding="utf-8")

assert 'const char* SERVER_HOSTNAME = "smartvoice";' in source
assert "MDNS.queryHost(SERVER_HOSTNAME, 2500)" in source
assert "backendIp.toString()" in source
assert "WiFi.localIP()" not in source[source.find("bool buildBackendUrl"):source.find("bool startConversationAndPlay")], (
    "Backend requests must use mDNS resolution, not the ESP32's own local IP."
)
assert not re.search(r"(?:SERVER_IP|SERVER_IPV4|BACKEND_IP)\s*=", source, re.IGNORECASE)
assert not re.search(r"\b(?:10|127|172|192)\.(?:[0-9]{1,3}\.){2}[0-9]{1,3}\b", source), (
    "A literal IPv4 address must not be hard-coded into the ESP32 sketch."
)

print("PASS: ESP32 firmware uses smartvoice.local mDNS; no server IPv4 edit is required.")
