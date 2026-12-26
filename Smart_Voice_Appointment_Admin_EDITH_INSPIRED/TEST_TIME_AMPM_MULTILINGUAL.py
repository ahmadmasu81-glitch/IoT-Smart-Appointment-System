"""Regression tests for multilingual AM/PM detection and skipping redundant time questions."""
import json
import os
import sys
import tempfile
import types
from datetime import timedelta
from pathlib import Path

# Stub speech recognition so tests stay offline and deterministic.
class UnknownValueError(Exception):
    pass

class RequestError(Exception):
    pass

class AudioData:
    def __init__(self, *args, **kwargs):
        pass

class Recognizer:
    operation_timeout = 0
    def recognize_google(self, *args, **kwargs):
        raise UnknownValueError()

fake_sr = types.ModuleType("speech_recognition")
fake_sr.Recognizer = Recognizer
fake_sr.AudioData = AudioData
fake_sr.UnknownValueError = UnknownValueError
fake_sr.RequestError = RequestError
sys.modules["speech_recognition"] = fake_sr

test_root = Path(tempfile.mkdtemp())
os.environ["DB_PATH"] = str(test_root / "time-ampm-multilingual.db")
# Keep flow tests independent of the real day of week and of the demo schedule.
test_schedule = {
    "mode": "DEMO",
    "timezone": "Asia/Kolkata",
    "slot_interval_minutes": 30,
    "opening_hours": {day: {"open": "09:00", "close": "17:00"} for day in (
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
    )},
    "blocked_dates": [],
    "special_hours": {},
    "notes": "Temporary all-days-open schedule for local tests only.",
}
schedule_path = test_root / "clinic_schedule.json"
schedule_path.write_text(json.dumps(test_schedule), encoding="utf-8")
os.environ["CLINIC_SCHEDULE_PATH"] = str(schedule_path)
from backend import main as backend
from backend.multilingual_answers import normalize_answer_for_step, detect_time_period
from backend.nlp_slot_filler import analyze_utterance

backend.text_to_pcm = lambda text, language: b"\x00\x00" * 16
backend.init_db()
backend.init_schedule_config()

# Explicit AM/PM and natural dayparts are recognized in English, Gujarati and Hindi.
localized_times = {
    "દસ વાગ્યે એ એમ": "10 AM",
    "દસ વાગ્યે પી એમ": "10 PM",
    "૧૦ વાગ્યે એએમ": "10 AM",
    "સવારે 10 વાગ્યે": "10 AM",
    "બપોરે ત્રણ વાગ્યે": "3 PM",
    "સાંજે સાત વાગ્યે": "7 PM",
    "રાત્રે દસ વાગ્યે": "10 PM",
    "सुबह 10 बजे": "10 AM",
    "दोपहर 3 बजे": "3 PM",
    "शाम 7 बजे": "7 PM",
    "रात 10 बजे": "10 PM",
    "10 ए एम": "10 AM",
    "10 पी एम": "10 PM",
    "10 AM": "10 AM",
    "3 PM": "3 PM",
    "3:30 PM": "3:30 PM",
    "three thirty PM": "3:30 PM",
    "3:30 પી એમ": "3:30 PM",
}
for spoken, expected in localized_times.items():
    normalized = normalize_answer_for_step(spoken, "time")
    parsed, status, _ = backend.parse_appointment_time(normalized)
    expected_parsed, expected_status, _ = backend.parse_appointment_time(expected)
    assert status == "ok" and expected_status == "ok" and parsed == expected_parsed, (spoken, normalized, parsed, expected_parsed, status)

# The previous date answer may include a full appointment time; that must fill the
# time field and skip the separate time question.
appointment_date = (backend.local_today() + timedelta(days=1)).isoformat()

def make_state(step):
    state = backend.new_session()
    state["step"] = step
    state["specific_doctor_answered"] = True
    state["doctor_requested"] = False
    state["data"].update({
        "problem": "headache",
        "symptom_duration": "two days",
        "first_visit": "No",
        "patient_name": "Jamie Smith",
        "phone": "9876543210",
        "preferred_doctor": "No preference",
        "appointment_date": "",
        "appointment_time": "",
        "time_flexible": "UNKNOWN",
        "requested_datetime": "",
    })
    return state

# Gujarati date+time with explicit AM: the time is recognized during the date
# question and no second time/AM-PM question is asked.
sid_full_local = "prior-question-full-local-time"
state = make_state("date")
backend.sessions[sid_full_local] = state
reply = backend.process_turn(sid_full_local, "આવતીકાલે સવારે દસ વાગ્યે")
assert state["data"]["appointment_date"], state["data"]
assert state["data"]["appointment_time"] == "10:00 AM", state["data"]
assert state["step"] == "confirm", (state["step"], reply)

# Hindi full time spoken while answering the date question is also captured.
sid_full_hindi = "prior-question-full-hindi-time"
state = make_state("date")
backend.sessions[sid_full_hindi] = state
reply = backend.process_turn(sid_full_hindi, "tomorrow सुबह 10 बजे")
assert state["data"]["appointment_time"] == "10:00 AM", (state["data"], reply)
assert state["step"] == "confirm", (state["step"], reply)

# English combined date+time answer behaves the same as the Gujarati/Hindi forms.
sid_full_english = "prior-question-full-english-time"
state = make_state("date")
backend.sessions[sid_full_english] = state
reply = backend.process_turn(sid_full_english, "tomorrow at 10 AM")
assert state["data"]["appointment_time"] == "10:00 AM", (state["data"], reply)
assert state["step"] == "confirm", (state["step"], reply)

# A bare hour in the earlier date answer is preserved, and only the AM/PM
# clarification is asked (not the entire time question again).
sid_bare_local = "prior-question-bare-local-hour"
state = make_state("date")
backend.sessions[sid_bare_local] = state
reply = backend.process_turn(sid_bare_local, "આવતીકાલે દસ વાગ્યે")
assert state["data"]["appointment_date"], state["data"]
assert state["step"] == "time_period", (state["step"], reply)
assert "10 AM or 10 PM" in reply, reply

# The user can answer the clarification with Gujarati A-M letters.
reply = backend.process_turn(sid_bare_local, "એ એમ")
assert state["data"]["appointment_time"] == "10:00 AM", (state["data"], reply)
assert state["step"] == "confirm", (state["step"], reply)

# Hindi P-M letters also work on a pending hour and still pass the same slot check.
sid_hindi_period = "hindi-period-only"
state = make_state("time_period")
state["pending_time_hour"] = "3"
state["data"]["appointment_date"] = appointment_date
backend.sessions[sid_hindi_period] = state
reply = backend.process_turn(sid_hindi_period, "पी एम")
assert state["data"]["appointment_time"] == "3:00 PM", (state["data"], reply)
assert state["step"] == "confirm", (state["step"], reply)

# English letter spellings remain supported; a corrected complete time overrides
# the original pending hour instead of combining the old hour with the new period.
sid_corrected_time = "corrected-whole-time"
state = make_state("time_period")
state["pending_time_hour"] = "10"
state["data"]["appointment_date"] = appointment_date
backend.sessions[sid_corrected_time] = state
reply = backend.process_turn(sid_corrected_time, "3 PM")
assert state["data"]["appointment_time"] == "3:00 PM", (state["data"], reply)
assert state["step"] == "confirm", (state["step"], reply)

# When the current time question receives only an hour, ask only the period.
sid_bare = "current-time-bare-hour"
state = make_state("time")
state["data"]["appointment_date"] = appointment_date
backend.sessions[sid_bare] = state
reply = backend.process_turn(sid_bare, "10")
assert state["step"] == "time_period", (state["step"], reply)
assert "10 AM or 10 PM" in reply, reply

# NLU extracts multilingual complete and ambiguous appointment times from a
# combined date answer before the assistant reaches the time field.
for spoken, expected in [
    ("આવતીકાલે સવારે દસ વાગ્યે", "10 AM"),
    ("આવતીકાલે દસ વાગ્યે", "10"),
    ("tomorrow at 10 AM", "10 AM"),
    ("tomorrow at 10", "10"),
]:
    result = analyze_utterance(spoken, current_step="date")
    assert result.slots.get("appointment_time") == expected, (spoken, result.slots)
    assert result.slots.get("appointment_date") == "tomorrow", (spoken, result.slots)

assert detect_time_period("એ એમ") == "AM"
assert detect_time_period("पी एम") == "PM"
print("PASS: AM/PM detection works in English, Gujarati and Hindi; earlier full times skip the repeated time question; bare hours trigger only the AM/PM clarification; corrected times and slot validation remain intact.")
