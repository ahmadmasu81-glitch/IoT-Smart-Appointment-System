"""Mock-only tests for the stable smartvoice.local mDNS advertisement."""
import sys
import types
from unittest.mock import patch

# Reuse lightweight optional-dependency shims so this test can run in a minimal
# development environment without contacting Google/Edge speech services.
try:
    import speech_recognition  # noqa: F401
except ImportError:
    fake_sr = types.ModuleType("speech_recognition")
    class UnknownValueError(Exception): pass
    class RequestError(Exception): pass
    class AudioData:
        def __init__(self, frame_data, sample_rate, sample_width):
            self.frame_data = frame_data
            self.sample_rate = sample_rate
            self.sample_width = sample_width
    class Recognizer:
        operation_timeout = 0
        def recognize_google(self, audio_data, language="en-IN", show_all=False):
            raise UnknownValueError()
    fake_sr.UnknownValueError = UnknownValueError
    fake_sr.RequestError = RequestError
    fake_sr.AudioData = AudioData
    fake_sr.Recognizer = Recognizer
    sys.modules["speech_recognition"] = fake_sr

try:
    import edge_tts  # noqa: F401
except ImportError:
    sys.modules["edge_tts"] = None

import backend.main as backend

class FakeServiceInfo:
    def __init__(self, type_, name, **kwargs):
        self.type_ = type_
        self.name = name
        self.kwargs = kwargs

class FakeZeroconf:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.registered = None
        self.unregistered = None
        self.closed = False
    def register_service(self, info, **kwargs):
        self.registered = (info, kwargs)
    def unregister_service(self, info):
        self.unregistered = info
    def close(self):
        self.closed = True

fake_zc_module = types.SimpleNamespace(
    IPVersion=types.SimpleNamespace(V4Only="v4-only"),
    ServiceInfo=FakeServiceInfo,
    Zeroconf=FakeZeroconf,
)

with patch.dict(sys.modules, {"zeroconf": fake_zc_module}):
    with patch.object(backend, "log", lambda *args, **kwargs: None):
        old_enabled = backend.MDNS_ENABLED
        old_hostname = backend.MDNS_HOSTNAME
        old_ip = backend.MDNS_ADVERTISE_IP
        old_current_ip = backend.MDNS_CURRENT_IP
        try:
            backend.MDNS_ENABLED = True
            backend.MDNS_HOSTNAME = "smartvoice"
            backend.MDNS_ADVERTISE_IP = "192.168.50.10"
            assert backend._usable_private_ipv4("192.168.50.10")
            assert not backend._usable_private_ipv4("127.0.0.1")
            assert not backend._usable_private_ipv4("169.254.1.2")
            assert not backend._usable_private_ipv4("8.8.8.8")
            assert backend._discover_mdns_ipv4() == "192.168.50.10"

            assert backend.start_mdns_advertisement() is True
            zc = backend.MDNS_ZEROCONF
            info = backend.MDNS_SERVICE_INFO
            assert zc.kwargs["interfaces"] == ["192.168.50.10"]
            assert info.name == "Smart Voice Appointment._http._tcp.local."
            assert info.kwargs["server"] == "smartvoice.local."
            assert info.kwargs["port"] == 8000
            assert info.kwargs["properties"]["path"] == "/admin"
            assert backend.MDNS_CURRENT_IP == "192.168.50.10"

            # Simulate DHCP assigning a new address while the backend stays open.
            with patch.object(backend, "_discover_mdns_ipv4", return_value="192.168.50.11"):
                assert backend.refresh_mdns_advertisement() is True
            refreshed_zc = backend.MDNS_ZEROCONF
            assert refreshed_zc is not zc
            assert zc.unregistered is info
            assert zc.closed is True
            assert refreshed_zc.kwargs["interfaces"] == ["192.168.50.11"]
            assert backend.MDNS_CURRENT_IP == "192.168.50.11"
            assert backend.MDNS_SERVICE_INFO.kwargs["server"] == "smartvoice.local."

            backend.stop_mdns_advertisement()
            assert refreshed_zc.closed is True
            assert backend.MDNS_ZEROCONF is None

            backend.MDNS_HOSTNAME = "Bad Host"
            assert backend.start_mdns_advertisement() is False
            print("PASS: smartvoice.local advertises the current IPv4 and automatically refreshes after a DHCP change")
        finally:
            backend.stop_mdns_advertisement()
            backend.MDNS_ENABLED = old_enabled
            backend.MDNS_HOSTNAME = old_hostname
            backend.MDNS_ADVERTISE_IP = old_ip
            backend.MDNS_CURRENT_IP = old_current_ip
