"""Mock tests for field-specific expected-answer validation and Puter bridge fallback."""
import os
import sys
import tempfile
import types
import copy
from pathlib import Path

# Stub Google STT so no network/audio device is needed for these tests.
class UnknownValueError(Exception): pass
class RequestError(Exception): pass
class AudioData:
    def __init__(self, frame_data, sample_rate, sample_width):
        self.frame_data, self.sample_rate, self.sample_width = frame_data, sample_rate, sample_width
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

os.environ["DB_PATH"] = str(Path(tempfile.mkdtemp()) / "expected-answer-routing.db")
from fastapi.testclient import TestClient
import backend.main as backend

backend.text_to_pcm = lambda text, language: b"\x00\x00" * 100
backend.init_db()
backend.init_schedule_config()

# Each step accepts the right answer type locally.
valid_answers = {
    "problem": "I have a headache",
    "symptom_duration": "for two days",
    "first_visit": "yes",
    "name": "Jamie Smith",
    "phone": "my mobile number is 9876543210",
    "specific_doctor": "no",
    "preferred_doctor": "Dr Patel",
    "date": "tomorrow",
    "time": "10 AM",
    "time_period": "AM",
    "time_flexible": "yes",
    "confirm": "yes",
}
for step, answer in valid_answers.items():
    assert backend.is_expected_answer(answer, step, {}), (step, answer)
assert backend.is_expected_answer("I have been feeling weak and tired", "problem", {})

# Wrong answer types for all 12 question variants are routed to Puter/Gemini and do not change state.
invalid_answers = {
    "problem": "purple",
    "symptom_duration": "the hospital closes at five",
    "first_visit": "maybe",
    "name": "tomorrow",
    "phone": "I will tell you later",
    "specific_doctor": "purple",
    "preferred_doctor": "maybe",
    "date": "next purple day",
    "time": "sometime after lunch",
    "time_period": "soon",
    "time_flexible": "maybe",
    "confirm": "maybe",
}
call_log = []
def fake_puter(turn, context, **kwargs):
    call_log.append((turn, copy.deepcopy(context)))
    step = context.get("pending_booking_step", "problem")
    prompts = {
        "problem": "Sorry, could you tell me a little about what has been bothering you?",
        "symptom_duration": "I see. When did this start, roughly?",
        "first_visit": "Have you visited this hospital before?",
        "name": "May I have the patient's full name, please?",
        "phone": "What is the best ten-digit number to reach you on?",
        "specific_doctor": "Would you like a particular doctor?",
        "preferred_doctor": "Which doctor would you prefer, if you know the name?",
        "date": "What day would work well for your appointment?",
        "time": "What time would suit you best?",
        "time_period": "Did you mean 10 AM or 10 PM?",
        "time_flexible": "Would another time on that day be okay?",
        "confirm": "Does everything sound right, and may I submit this request?",
    }
    if context.get("patient_turn_kind") in {"unexpected_answer", "patient_question"}:
        prefix = "The configured clinic schedule is a demo. " if context.get("patient_turn_kind") == "patient_question" else ""
        return prefix + prompts.get(step, "Could you tell me that detail again?")
    return prompts.get(step, "What health concern would you like help with today?")
backend.call_puter_via_bridge = fake_puter

for index, (step, answer) in enumerate(invalid_answers.items()):
    state = backend.new_session()
    state["step"] = step
    state["pending_time_hour"] = "10" if step == "time_period" else None
    state["data"].update({
        "problem": "headache", "symptom_duration": "two days", "first_visit": "No",
        "patient_name": "Jamie Smith", "phone": "9876543210", "preferred_doctor": "No preference",
        "appointment_date": "2026-10-20", "appointment_time": "10:00 AM", "time_flexible": "No",
        "requested_datetime": "2026-10-20 at 10:00 AM",
    })
    # Keep the field under test unfilled/invalid so the prompt accurately reflects it.
    clear_field = {
        "problem": "problem", "symptom_duration": "symptom_duration", "first_visit": "first_visit",
        "name": "patient_name", "phone": "phone", "specific_doctor": "preferred_doctor",
        "preferred_doctor": "preferred_doctor", "date": "appointment_date", "time": "appointment_time",
        "time_period": "appointment_time", "time_flexible": "time_flexible", "confirm": None,
    }[step]
    if clear_field:
        state["data"][clear_field] = ""
    sid = f"unexpected-{index}-{step}"
    backend.sessions[sid] = state
    before_data = copy.deepcopy(state["data"])
    before_step = state["step"]
    before_call_count = len(call_log)
    reply = backend.process_turn(sid, answer)
    assert len(call_log) == before_call_count + 1, (step, answer, call_log[before_call_count:])
    assert call_log[-1][1]["pending_booking_step"] == before_step
    assert call_log[-1][1]["patient_turn_kind"] == "unexpected_answer"
    assert state["step"] == before_step, (step, state["step"])
    assert state["data"] == before_data, (step, state["data"], before_data)
    assert "?" in reply, (step, reply)
    assert backend._is_valid_natural_transition(reply, step), (step, reply)

# A natural health answer is validated/stored first; the fixed prompt is returned without Puter.
call_log.clear()
state = backend.new_session()
backend.sessions["valid-problem-no-gemini"] = state
reply = backend.process_turn("valid-problem-no-gemini", "I have a sore throat")
assert call_log == []
assert state["step"] == "symptom_duration"
assert state["data"]["problem"] == "I have a sore throat"
assert state["question_count"] == 2
assert "how long" in reply.lower()

# An off-flow question is answered through Puter/Gemini, then the pending question resumes unchanged.
state = backend.new_session()
backend.sessions["side-question"] = state
reply = backend.process_turn("side-question", "What time does the clinic open?")
assert call_log[-1][1]["patient_turn_kind"] == "patient_question"
assert state["step"] == "problem" and state["data"]["problem"] == ""
assert "?" in reply and backend._is_valid_natural_transition(reply, "problem"), reply

# A mixed answer/side-question cannot be accepted as the appointment answer.
state = backend.new_session()
state["step"] = "confirm"
state["data"].update({
    "problem": "headache", "symptom_duration": "two days", "first_visit": "No",
    "patient_name": "Jamie Smith", "phone": "9876543210", "preferred_doctor": "No preference",
    "appointment_date": "2026-10-20", "appointment_time": "10:00 AM", "time_flexible": "No",
    "requested_datetime": "2026-10-20 at 10:00 AM",
})
backend.sessions["mixed-confirmation-question"] = state
before = copy.deepcopy(state["data"])
reply = backend.process_turn("mixed-confirmation-question", "Yes, but what time does the clinic open?")
assert state["step"] == "confirm" and state["data"] == before
assert call_log[-1][1]["patient_turn_kind"] == "patient_question"
assert "may i submit this request" in reply.lower()

print("PASS: answer types validated; wrong-type replies and patient questions use Puter; routine valid-answer transitions use fixed prompts; session data/step remain safe; interruptions resume the pending question; mixed yes-plus-question cannot confirm a booking.")
