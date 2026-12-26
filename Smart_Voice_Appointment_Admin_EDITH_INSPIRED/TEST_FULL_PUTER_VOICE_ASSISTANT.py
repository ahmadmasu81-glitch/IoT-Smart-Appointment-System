"""Tests for the bounded Puter-driven voice assistant; no external Puter calls."""
import os, sys, tempfile, types, copy
from pathlib import Path
from datetime import timedelta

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
os.environ["DB_PATH"] = str(Path(tempfile.mkdtemp()) / "full-puter-voice.db")
from fastapi.testclient import TestClient
import backend.main as backend
backend.text_to_pcm = lambda text, language: b"\x00\x00" * 100
backend.init_db()
backend.init_schedule_config()

PROMPTS = {
    "symptom_duration": "I understand. How long has this been going on—just today, a few days, or longer?",
    "first_visit": "Thank you for explaining. Have you been to this hospital before?",
    "name": "Thanks. Could I have the patient's full name, please?",
    "phone": "Thank you. What is the best ten-digit mobile number to reach you on?",
    "specific_doctor": "All right. Would you prefer a particular doctor?",
    "preferred_doctor": "Of course. What is the doctor's name, if you know it?",
    "date": "Thank you. What date would suit you for the appointment?",
    "time": "Great. What time would you prefer?",
    "confirm": "Let me read that back. Does everything sound right, and may I submit your appointment request?",
}
call_log = []
def fake_puter(question, context, **kwargs):
    call_log.append((question, copy.deepcopy(context), kwargs))
    kind = context.get("patient_turn_kind")
    if kind == "booking_transition":
        return PROMPTS.get(context.get("pending_booking_step"), "Thanks. What health concern would you like help with?")
    if kind == "unexpected_answer":
        return "Sorry, I didn't quite catch that detail."
    return "The configured schedule is an example, so the hospital must confirm actual hours."
backend.call_puter_via_bridge = fake_puter

# Full flow WITH doctor name must ask at most 10 unique booking questions.
sid = "full-ai-max-ten"
state = backend.new_session()
backend.sessions[sid] = state
future_dates = backend.find_next_available_dates((backend.local_today() + timedelta(days=1)).isoformat(), limit=3)
assert future_dates, "Demo schedule should have at least one future date"
selected_date = future_dates[0]
slots = backend.get_available_slots(selected_date, limit=3)
assert slots, (selected_date, slots)
selected_time = slots[0]
steps = [
    ("I have a fever", "symptom_duration"),
    ("Since yesterday", "first_visit"),
    ("no", "name"),
    ("Jamie Parker", "phone"),
    ("9876543210", "specific_doctor"),
    ("yes", "preferred_doctor"),
    ("Dr Patel", "date"),
    (selected_date, "time"),
    (selected_time, "confirm"),
]
for answer, expected_step in steps:
    calls_before = len(call_log)
    reply = backend.process_turn(sid, answer)
    assert state["step"] == expected_step, (answer, state["step"], expected_step)
    assert state["question_count"] <= 10, state["question_count"]
    assert state["step"] != "time_flexible"  # no extra routine question
    assert "?" in reply, (expected_step, reply)
    # Routine steps use fixed cached prompts; the personalized final read-back uses Puter.
    if expected_step == "confirm":
        assert len(call_log) == calls_before + 1
        assert call_log[-1][1].get("patient_turn_kind") == "booking_transition", call_log[-1][1]
    else:
        assert len(call_log) == calls_before
assert state["question_count"] == 10, state["asked_question_steps"]
assert state["asked_question_steps"] == ["problem", "symptom_duration", "first_visit", "name", "phone", "specific_doctor", "preferred_doctor", "date", "time", "confirm"]
assert state["data"]["phone"] == "9876543210"
assert state["data"]["appointment_date"] == selected_date
assert state["data"]["appointment_time"] == selected_time

# Side questions do not change the pending step or counted question list.
previous_step = state["step"]
previous_questions = list(state["asked_question_steps"])
prev_len = len(call_log)
reply = backend.process_turn(sid, "What time does the clinic open?")
assert state["step"] == previous_step
assert state["asked_question_steps"] == previous_questions
assert len(call_log) == prev_len + 2, call_log[prev_len:]
assert call_log[prev_len][1]["patient_turn_kind"] == "patient_question"
assert call_log[prev_len + 1][1]["patient_turn_kind"] == "booking_transition"
assert "submit" in reply.lower()

# Valid flow WITHOUT a particular doctor uses 9 questions, not 10.
sid2 = "full-ai-nine"
st2 = backend.new_session(); backend.sessions[sid2] = st2
responses = [
    "I have a headache", "for two days", "yes", "Alex Morgan", "9876543211", "no", selected_date, selected_time
]
expected = ["symptom_duration", "first_visit", "name", "phone", "specific_doctor", "date", "time", "confirm"]
for answer, next_step in zip(responses, expected):
    reply2 = backend.process_turn(sid2, answer)
    assert st2["step"] == next_step, (answer, st2["step"], next_step)
    assert st2["question_count"] <= 10
    assert "?" in reply2, (next_step, reply2)
assert st2["question_count"] == 9, (st2["question_count"], st2["asked_question_steps"])

# Broken/out-of-step Puter output must fall back to a safe prompt and keep the state.
real = backend.call_puter_via_bridge
backend.call_puter_via_bridge = lambda *args, **kwargs: "Here is a long answer with no booking question."
sid3 = "full-ai-fallback"
st3 = backend.new_session(); backend.sessions[sid3] = st3
fallback_reply = backend.process_turn(sid3, "I have a cough")
assert st3["step"] == "symptom_duration"
assert "how long" in fallback_reply.lower() and "?" in fallback_reply
assert "gemini is not active" not in fallback_reply.lower()  # normal booking works without Puter
backend.call_puter_via_bridge = real

with TestClient(backend.app) as client:
    status = client.get(f"/session/{sid2}")
    assert status.status_code == 200
    body = status.json()
    assert body["max_questions"] == 10
    assert body["question_count"] == 9
    health = client.get("/health").json()
    assert health["question_count_range"]["maximum"] == 10

print("PASS: fixed booking prompts bypass Puter for speed; dynamic confirmation and patient Q&A use Puter; fields remain Python-validated; max flow=10 (with doctor), normal flow=9, retries/side questions don't increase count, and session status exposes question count.")
