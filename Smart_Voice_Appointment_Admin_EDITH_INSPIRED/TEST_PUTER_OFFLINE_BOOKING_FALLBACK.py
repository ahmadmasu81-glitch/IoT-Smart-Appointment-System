"""Ensure OPD booking works without Puter; only side-questions announce Gemini is inactive."""
import os, sys, tempfile, types
from pathlib import Path
from datetime import timedelta
from urllib.parse import unquote

class UnknownValueError(Exception): pass
class RequestError(Exception): pass
class AudioData:
    def __init__(self, frame_data, sample_rate, sample_width):
        self.frame_data, self.sample_rate, self.sample_width = frame_data, sample_rate, sample_width
class Recognizer:
    operation_timeout = 0
    def recognize_google(self, *args, **kwargs): raise UnknownValueError()
fake_sr = types.ModuleType("speech_recognition")
fake_sr.Recognizer = Recognizer
fake_sr.AudioData = AudioData
fake_sr.UnknownValueError = UnknownValueError
fake_sr.RequestError = RequestError
sys.modules["speech_recognition"] = fake_sr
os.environ["DB_PATH"] = str(Path(tempfile.mkdtemp()) / "offline-booking.db")

from fastapi.testclient import TestClient
import backend.main as backend
backend.text_to_pcm = lambda text, language: b"\x00\x00" * 100
backend.init_db()
backend.init_schedule_config()
backend.PUTER_BRIDGE_LAST_SEEN = 0.0

# Without the Puter bridge, startup still speaks a usable greeting/opening question.
with TestClient(backend.app) as client:
    start = client.get("/start", headers={"X-Session-ID": "offline-start"})
    assert start.status_code == 200
    greeting = unquote(start.headers.get("X-Reply", ""))
    # X-Reply header is intentionally capped to 180 characters for the ESP32.
    assert "hello" in greeting.lower()
    assert "gemini is not active" not in greeting.lower()

    # A genuine side-question receives the exact offline notice and resumes the same field.
    side_id = "offline-side-question"
    side_state = backend.new_session()
    backend.sessions[side_id] = side_state
    original_step = side_state["step"]
    side_reply = backend.process_turn(side_id, "What time does the clinic open?")
    assert "gemini is not active right now" in side_reply.lower()
    assert "health concern" in side_reply.lower() and "?" in side_reply
    assert side_state["step"] == original_step
    assert not side_state["data"]["problem"]

    # A valid but locally corrected health answer advances without Puter.
    next_reply = backend.process_turn(side_id, "favour")
    assert side_state["step"] == "symptom_duration"
    assert "how long" in next_reply.lower() and "?" in next_reply
    assert "gemini is not active" not in next_reply.lower()

    # A wrong-type answer is a local retry, not a Gemini-inactive message.
    bad_reply = backend.process_turn(side_id, "purple")
    assert "gemini is not active" not in bad_reply.lower()
    assert "how long" in bad_reply.lower() and "?" in bad_reply
    assert side_state["step"] == "symptom_duration"

    # Complete a fresh booking while Puter remains disconnected.
    sid = "offline-complete-booking"
    state = backend.new_session()
    backend.sessions[sid] = state
    first_answers = [
        ("I have a fever", "symptom_duration"),
        ("Since yesterday", "first_visit"),
        ("no", "name"),
        ("Jamie Parker", "phone"),
        ("9876543210", "specific_doctor"),
        ("no", "date"),
    ]
    for answer, expected_step in first_answers:
        reply = backend.process_turn(sid, answer)
        assert state["step"] == expected_step, (answer, state["step"], expected_step)
        assert "?" in reply, (expected_step, reply)
        assert "gemini is not active" not in reply.lower()

    future_dates = backend.find_next_available_dates((backend.local_today() + timedelta(days=1)).isoformat(), limit=3)
    assert future_dates, "Need a future date in configured demo schedule"
    chosen_date = future_dates[0]
    slots = backend.get_available_slots(chosen_date, limit=3)
    assert slots, (chosen_date, slots)
    date_reply = backend.process_turn(sid, chosen_date)
    assert state["step"] == "time" and "?" in date_reply
    time_reply = backend.process_turn(sid, slots[0])
    assert state["step"] == "confirm" and "?" in time_reply
    saved_reply = backend.process_turn(sid, "yes")
    assert "reference number" in saved_reply.lower()
    assert backend.sessions[sid]["step"] == "problem"  # after save, a fresh session starts
    with backend.db_connection() as con:
        row = con.execute("SELECT patient_name, phone, status FROM appointments WHERE patient_name=?", ("Jamie Parker",)).fetchone()
    assert row and row["phone"] == "9876543210" and row["status"] == "PENDING_ASSIGNMENT"

print("PASS: with Puter disconnected, greeting and all required OPD booking steps work; valid answers advance, invalid answers retry locally, appointments save after explicit Yes, and only side-questions say Gemini is not active while resuming the pending field.")
