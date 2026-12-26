"""Local-only slot validation and duplicate-reservation tests. No Google API calls."""
from __future__ import annotations
import os
import sys
import tempfile
import types
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

# Keep test runs isolated from the user's real appointment database.
os.environ["DB_PATH"] = str(Path(tempfile.mkdtemp()) / "slot-validation-test.db")

class UnknownValueError(Exception):
    pass
class RequestError(Exception):
    pass
class AudioData:
    def __init__(self, frame_data, sample_rate, sample_width):
        self.frame_data = frame_data
class Recognizer:
    operation_timeout = 0
    def recognize_google(self, audio_data, language="en-IN", show_all=False):
        raise UnknownValueError()

fake = types.ModuleType("speech_recognition")
fake.Recognizer = Recognizer
fake.AudioData = AudioData
fake.UnknownValueError = UnknownValueError
fake.RequestError = RequestError
sys.modules["speech_recognition"] = fake

from fastapi.testclient import TestClient
import backend.main as backend

backend.text_to_pcm = lambda text, language: b"\x00\x00" * 200


def build_data(date_text: str, time_text: str, name: str) -> dict:
    return {
        "problem": "headache",
        "symptom_duration": "two days",
        "first_visit": "No",
        "patient_name": name,
        "phone": "9876543210",
        "preferred_doctor": "No preference",
        "appointment_date": date_text,
        "appointment_time": time_text,
        "time_flexible": "No",
        "requested_datetime": f"{date_text} at {time_text}",
    }


with TestClient(backend.app) as client:
    schedule = backend.load_schedule()
    assert schedule["mode"] == "DEMO"

    # Find a future open date with available slots using the same rules as production.
    target_date = None
    for offset in range(1, 45):
        candidate = (backend.local_today() + timedelta(days=offset)).isoformat()
        if backend.opening_hours_for_date(candidate) and backend.get_available_slots(candidate, limit=1):
            target_date = candidate
            break
    assert target_date, "demo schedule must yield a future available date"

    slots_before = backend.get_available_slots(target_date)
    assert slots_before, "expected unreserved slots on selected date"
    first_slot = slots_before[0]

    # API reports configured hours and only unreserved slots.
    response = client.get(f"/availability/{target_date}")
    assert response.status_code == 200
    payload = response.json()
    assert payload["is_open"] is True
    assert first_slot in payload["available_slots"]
    assert payload["real_hospital_schedule_connected"] is False

    # A malformed/out-of-hours or off-grid choice is rejected by schedule rules.
    assert backend.check_slot_availability(target_date, "7:00 PM") == "outside_hours"
    assert backend.check_slot_availability(target_date, "10:15 AM") == "off_interval"

    # Race two confirmations for the same slot. Exactly one should reserve it.
    def attempt(name: str):
        try:
            return ("saved", backend.save_request(build_data(target_date, first_slot, name)))
        except backend.SlotUnavailable as exc:
            return ("unavailable", exc.status)

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(attempt, ["Patient One", "Patient Two"]))
    assert sum(kind == "saved" for kind, _ in outcomes) == 1, outcomes
    assert sum(kind == "unavailable" and result == "booked" for kind, result in outcomes) == 1, outcomes
    assert first_slot not in backend.get_available_slots(target_date)

    # Endpoint returns the newly reserved slot as unavailable.
    after = client.get(f"/availability/{target_date}").json()
    assert first_slot not in after["available_slots"]

    # The conversational flow asks for another time rather than accepting a reserved slot.
    slot_state = backend.new_session()
    slot_state["step"] = "time"
    slot_state["data"].update(build_data(target_date, "", "Patient Three"))
    backend.sessions["slot-conflict-conversation"] = slot_state
    # Without the browser bridge, a local fallback still explains that the slot is unavailable.
    conflict_reply = backend.process_turn("slot-conflict-conversation", first_slot)
    assert "available times" in conflict_reply.lower() and "?" in conflict_reply
    assert slot_state["step"] == "time"
    assert slot_state["data"]["appointment_time"] == ""

    # Sunday is closed under the demonstration schedule, and a patient is asked again.
    sunday = None
    for offset in range(1, 15):
        candidate = (backend.local_today() + timedelta(days=offset)).isoformat()
        if backend.date_type.fromisoformat(candidate).strftime("%A") == "Sunday":
            sunday = candidate
            break
    assert sunday
    closed = client.get(f"/availability/{sunday}").json()
    assert closed["is_open"] is False
    assert closed["available_slots"] == []
    closed_state = backend.new_session()
    closed_state["step"] = "date"
    backend.sessions["closed-date-conversation"] = closed_state
    closed_reply = backend.process_turn("closed-date-conversation", sunday)
    assert "closed" in closed_reply.lower() and "?" in closed_reply
    assert closed_state["step"] == "date"
    assert closed_state["data"]["appointment_date"] == ""  # invalid date is not retained

print("PASS: schedule JSON validation, open/closed dates, slot listing endpoint, out-of-hours/off-grid rejection, conversational retries, and atomic duplicate-slot prevention under concurrent requests.")
