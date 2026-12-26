"""Integration test proving that one natural answer can fill multiple OPD fields safely."""
import os, sys, tempfile, types
from pathlib import Path

class UnknownValueError(Exception): pass
class RequestError(Exception): pass
class AudioData:
    def __init__(self, frame_data, sample_rate, sample_width): pass
class Recognizer:
    operation_timeout = 0
    def recognize_google(self, *args, **kwargs): raise UnknownValueError()
fake_sr = types.ModuleType("speech_recognition")
fake_sr.Recognizer = Recognizer
fake_sr.AudioData = AudioData
fake_sr.UnknownValueError = UnknownValueError
fake_sr.RequestError = RequestError
sys.modules["speech_recognition"] = fake_sr

os.environ["DB_PATH"] = str(Path(tempfile.mkdtemp()) / "nlp-form-fill.db")
from fastapi.testclient import TestClient
import backend.main as backend
backend.text_to_pcm = lambda text, language: b"\x00\x00" * 80
backend.init_db()
backend.init_schedule_config()
backend.call_puter_via_bridge = lambda turn, context, **kwargs: {
    "booking_transition": "Thanks for sharing that. Have you visited this hospital before?",
    "unexpected_answer": "Sorry, could you tell me that detail again?",
    "patient_question": "The configured schedule is a demo, so please check with the hospital.",
}.get(context.get("patient_turn_kind"), "Could you tell me a little more?")

sid = "nlp-multiple-fields"
state = backend.new_session()
backend.sessions[sid] = state
future_date = backend.find_next_available_dates((backend.local_today() + backend.timedelta(days=1)).isoformat(), limit=2)[0]
slots = backend.get_available_slots(future_date, limit=4)
assert slots, (future_date, slots)
# Build one natural sentence that explicitly states symptom, duration, name, phone and booking slot.
# Use a relative date for the NLP extractor and ensure it maps to the next calendar day in the test environment.
from datetime import timedelta
if future_date == (backend.local_today() + timedelta(days=1)).isoformat():
    date_phrase = "tomorrow"
else:
    date_phrase = future_date
utterance = (
    f"I have a fever for two days, my name is Jamie Parker, my mobile number is 9876543210, "
    f"and I need an appointment {date_phrase} at {slots[0]}"
)
# The final slot string might itself include the expected AM/PM (e.g. "9:00 AM").
reply = backend.process_turn(sid, utterance)
assert state["data"]["problem"].lower().startswith("i have a fever"), state["data"]
assert state["data"]["symptom_duration"].lower() == "for two days", state["data"]
assert state["data"]["patient_name"] == "Jamie Parker", state["data"]
assert state["data"]["phone"] == "9876543210", state["data"]
assert state["data"]["appointment_date"] == future_date, (state["data"], future_date)
assert state["data"]["appointment_time"] == slots[0], (state["data"], slots[0])
assert state["step"] == "first_visit", (state["step"], reply, state["data"])
assert state["data"]["first_visit"] == ""
assert state["question_count"] <= 10

# Out-of-order or multi-field details must never bypass final yes/no confirmation or create an appointment.
with TestClient(backend.app) as client:
    appointments = client.get("/appointments").json()["appointments"]
    assert appointments == [], appointments

print("PASS: a single free-form patient utterance filled validated problem, duration, name, full mobile, date and time; next missing field is asked; no booking is saved without all fields and final confirmation.")
