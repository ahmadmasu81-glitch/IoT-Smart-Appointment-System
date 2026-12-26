"""Mock-only tests for the authenticated admin dashboard and appointment actions."""
import os
import sys
import tempfile
import types
from pathlib import Path
from datetime import timedelta

# This suite tests dashboard/database logic only; no live Google speech requests.
tmp = Path(tempfile.mkdtemp(prefix="sva_admin_test_"))
os.environ["DB_PATH"] = str(tmp / "admin-test.db")
os.environ["ADMIN_USERNAME"] = "test-admin"
os.environ["ADMIN_PASSWORD"] = "test-password-123"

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
    import gtts  # noqa: F401
except ImportError:
    fake_gtts = types.ModuleType("gtts")
    class gTTS:
        def __init__(self, text, lang="en", slow=False): self.text = text
        def write_to_fp(self, fp): fp.write(b"mock-mp3")
    fake_gtts.gTTS = gTTS
    sys.modules["gtts"] = fake_gtts

try:
    import imageio_ffmpeg  # noqa: F401
except ImportError:
    fake_ffmpeg = types.ModuleType("imageio_ffmpeg")
    fake_ffmpeg.get_ffmpeg_exe = lambda: "ffmpeg"
    sys.modules["imageio_ffmpeg"] = fake_ffmpeg

from fastapi.testclient import TestClient
import backend.main as backend

client = TestClient(backend.app)
AUTH = ("test-admin", "test-password-123")

with client:
    # Login protection
    assert client.get("/admin").status_code == 401
    page = client.get("/admin", auth=AUTH)
    assert page.status_code == 200, page.text[:200]
    assert "Appointment management" in page.text
    assert "exportCsv" in page.text
    assert 'id="view-device"' in page.text
    assert 'id="view-conversation"' in page.text

    assert client.get("/api/admin/device-info").status_code == 401
    device = client.get("/api/admin/device-info", auth=AUTH)
    assert device.status_code == 200, device.text
    assert "server_hostname" in device.json()
    assert "client_ip" in device.json()
    assert "cpu_count" in device.json() and "ram_total_bytes" in device.json()

    # Conversation Flow numbers events 1..N and masks mobile numbers.
    flow_log = tmp / "conversation_flow.log"
    flow_log.write_text(
        "[2026-12-07 10:00:00] [FIXED GREETING] Hello patient\n"
        "[2026-12-07 10:00:01] [PATIENT -> AI] My number is 9876543210\n"
        "[2026-12-07 10:00:02] [AI -> PATIENT] What is your concern?\n",
        encoding="utf-8",
    )
    backend.FLOW_LOG_PATH = flow_log
    assert client.get("/api/admin/conversation-flow").status_code == 401
    flow = client.get("/api/admin/conversation-flow", auth=AUTH)
    assert flow.status_code == 200, flow.text
    flow_items = flow.json()["items"]
    assert [item["reference_no"] for item in flow_items] == [1, 2, 3]
    assert "9876543210" not in flow.text and "[PHONE REDACTED]" in flow.text

    # Get a future date that is open in the current test schedule.
    appt_date = None
    for offset in range(1, 25):
        candidate = (backend.local_today() + timedelta(days=offset)).isoformat()
        if backend.opening_hours_for_date(candidate) is not None:
            appt_date = candidate
            break
    assert appt_date, "No open date in the configured schedule"

    now = backend.datetime.now().astimezone().isoformat(timespec="seconds")
    with backend.db_connection() as con:
        con.execute("""
            INSERT INTO appointments
            (booking_code, patient_name, phone, department, doctor, appointment_date,
             appointment_time, requested_datetime, reason, symptom_duration, first_visit,
             preferred_doctor, time_flexible, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, ("REQ-ADMIN-001", "Test Patient One", "9876543210", "General OPD", "To be assigned",
              appt_date, "10:00 AM", f"{appt_date} at 10:00 AM", "headache", "two days", "No",
              "No preference", "No", "PENDING_ASSIGNMENT", now))
        con.execute("""
            INSERT INTO slot_reservations (appointment_date, appointment_time, booking_code, status, created_at)
            VALUES (?, ?, ?, 'REQUESTED', ?)
        """, (appt_date, "10:00 AM", "REQ-ADMIN-001", now))
        con.execute("""
            INSERT INTO appointments
            (booking_code, patient_name, phone, department, doctor, appointment_date,
             appointment_time, requested_datetime, reason, symptom_duration, first_visit,
             preferred_doctor, time_flexible, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, ("REQ-ADMIN-002", "Test Patient Two", "9876543211", "General OPD", "To be assigned",
              appt_date, "10:30 AM", f"{appt_date} at 10:30 AM", "cough", "one day", "Yes",
              "No preference", "No", "PENDING_ASSIGNMENT", now))
        con.execute("""
            INSERT INTO slot_reservations (appointment_date, appointment_time, booking_code, status, created_at)
            VALUES (?, ?, ?, 'REQUESTED', ?)
        """, (appt_date, "10:30 AM", "REQ-ADMIN-002", now))

    stats = client.get("/api/admin/stats", auth=AUTH)
    assert stats.status_code == 200, stats.text
    assert stats.json()["total"] == 2
    assert stats.json()["pending"] == 2

    filtered = client.get("/api/admin/appointments?q=Test%20Patient%20One&page=1&page_size=10", auth=AUTH)
    assert filtered.status_code == 200, filtered.text
    assert filtered.json()["total"] == 1
    assert filtered.json()["items"][0]["booking_code"] == "REQ-ADMIN-001"

    # Doctor and room must be assigned before confirmation.
    bad_confirm = client.patch("/api/admin/appointments/REQ-ADMIN-001", auth=AUTH, json={"status": "CONFIRMED"})
    assert bad_confirm.status_code == 422, bad_confirm.text

    confirm = client.patch("/api/admin/appointments/REQ-ADMIN-001", auth=AUTH, json={
        "status": "CONFIRMED", "doctor": "Dr Test", "room_number": "OPD-01"
    })
    assert confirm.status_code == 200, confirm.text
    assert confirm.json()["status"] == "CONFIRMED"
    assert confirm.json()["doctor"] == "Dr Test"

    # Do not permit rescheduling onto another request's reserved slot.
    collision = client.patch("/api/admin/appointments/REQ-ADMIN-001", auth=AUTH, json={"appointment_time": "10:30 AM"})
    assert collision.status_code == 409, collision.text

    # CSV export contains authorized data and correct headers.
    exported = client.get("/api/admin/export.csv?q=Test", auth=AUTH)
    assert exported.status_code == 200, exported.text
    assert "booking_code" in exported.text and "REQ-ADMIN-001" in exported.text

    # Cancel releases the slot reservation.
    cancel = client.patch("/api/admin/appointments/REQ-ADMIN-002", auth=AUTH, json={"status": "CANCELLED"})
    assert cancel.status_code == 200, cancel.text
    with backend.db_connection() as con:
        released = con.execute("SELECT COUNT(*) FROM slot_reservations WHERE booking_code='REQ-ADMIN-002'").fetchone()[0]
    assert released == 0

    # Only confirmed appointments can be marked completed.
    completed = client.patch("/api/admin/appointments/REQ-ADMIN-001", auth=AUTH, json={"status": "COMPLETED"})
    assert completed.status_code == 200, completed.text
    assert completed.json()["status"] == "COMPLETED"

print("PASS: admin auth, dashboard, device information, conversation flow serial references, phone masking, filtering, stats, appointment actions, CSV export and availability rules")
