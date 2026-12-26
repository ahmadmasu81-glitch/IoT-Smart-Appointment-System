"""Local-only tests for Puter.js Gemini Q&A routing; no real Puter calls are made."""
import os, sys, tempfile, types, time
from pathlib import Path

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
os.environ["DB_PATH"] = str(Path(tempfile.mkdtemp()) / "puter-q-routing.db")
from fastapi.testclient import TestClient
import backend.main as backend
backend.text_to_pcm = lambda text, language: b"\x00\x00" * 200
backend.init_db()
backend.init_schedule_config()

call_log = []
real_puter = backend.call_puter_via_bridge
def fake_puter(question, context, **kwargs):
    call_log.append((question, context))
    turn_kind = context.get("patient_turn_kind")
    if turn_kind == "unexpected_answer":
        return "Sorry, I didn't quite catch that detail."
    if turn_kind == "booking_transition":
        next_step = context.get("pending_booking_step")
        prompts = {
            "symptom_duration": "Thank you for sharing that. How long has this been going on—just today, a few days, or longer?",
            "first_visit": "I understand. Have you been to this hospital before?",
            "name": "Thanks. Could I have the patient's full name, please?",
            "phone": "Thank you. What is the best ten-digit mobile number to reach you on?",
            "specific_doctor": "Thanks. Would you prefer a particular doctor?",
            "preferred_doctor": "Of course. What is the doctor's name, if you know it?",
            "date": "All right. What date would suit you for the appointment?",
            "time": "Thank you. What time would you prefer?",
            "confirm": "Thanks for confirming those details. May I submit your appointment request now?",
        }
        return prompts.get(next_step, "Thanks for sharing. What health concern would you like help with?")
    step = context.get("pending_booking_step", "problem")
    prompts = {
        "problem": "What health concern would you like help with today?",
        "symptom_duration": "How long has this been happening?",
        "first_visit": "Have you visited this hospital before?",
        "name": "May I have the patient's full name?",
        "phone": "What is the best ten-digit number to reach you on?",
        "specific_doctor": "Would you prefer a particular doctor?",
        "preferred_doctor": "Which doctor would you like to see?",
        "date": "What date would work best?",
        "time": "What time would suit you?",
        "confirm": "Does everything look right, and may I submit this request?",
    }
    return "The schedule is a demo and the hospital must confirm actual hours. " + prompts.get(step, "What health concern would you like help with?")
backend.call_puter_via_bridge = fake_puter

# A side question uses the bridge and resumes the same pending step.
sid = "puter-interrupt-problem"
state = backend.new_session()
backend.sessions[sid] = state
reply = backend.process_turn(sid, "What time does the clinic open?")
assert len(call_log) == 1
assert "demo" in reply.lower()
assert any(term in reply.lower() for term in ("health problem", "health concern", "what's been bothering", "what is bothering")), reply
assert state["step"] == "problem" and state["data"]["problem"] == ""
assert call_log[0][1]["pending_booking_step"] == "problem"
assert "mobile_number_last_four_only" in call_log[0][1]["collected_booking_details"]

# A valid answer is stored by Python, then the pre-generated fixed question is used.
call_log.clear()
sid2 = "puter-normal-detail"
state2 = backend.new_session()
backend.sessions[sid2] = state2
reply2 = backend.process_turn(sid2, "I have a headache")
assert call_log == []  # routine booking transitions no longer wait for Puter
assert state2["data"]["problem"] == "I have a headache"
assert state2["step"] == "symptom_duration"
assert "how long" in reply2.lower()
assert state2["question_count"] == 2

# A side question at the phone field resumes the phone prompt with no state change.
sid3 = "puter-interrupt-phone"
state3 = backend.new_session()
state3["step"] = "phone"
state3["data"]["patient_name"] = "Jamie Smith"
backend.sessions[sid3] = state3
reply3 = backend.process_turn(sid3, "Why do you need my phone number?")
assert "Why do you need my phone number?" in call_log[-1][0]
assert "mobile-number prompt" not in call_log[-1][0]
assert state3["step"] == "phone"
assert "number to reach" in reply3.lower() or "ten-digit" in reply3.lower()

# Question mixed with yes cannot confirm a booking.
call_log.clear()
sid4 = "puter-mixed-confirmation-question"
state4 = backend.new_session()
state4["step"] = "confirm"
state4["data"].update({
    "problem": "headache", "symptom_duration": "two days", "first_visit": "No",
    "patient_name": "Jamie Smith", "phone": "9876543210", "preferred_doctor": "No preference",
    "appointment_date": "2026-10-20", "appointment_time": "10:00 AM", "time_flexible": "No",
    "requested_datetime": "2026-10-20 at 10:00 AM",
})
backend.sessions[sid4] = state4
before = dict(state4["data"])
reply4 = backend.process_turn(sid4, "Yes, but what time does the clinic open?")
assert len(call_log) == 1
assert state4["step"] == "confirm" and state4["data"] == before
assert "submit this request" in reply4.lower() or "may i submit" in reply4.lower()

# With no local Puter bridge, side Q&A falls back safely and booking step is unchanged.
backend.call_puter_via_bridge = real_puter
backend.PUTER_BRIDGE_LAST_SEEN = 0
sid5 = "puter-bridge-unavailable"
state5 = backend.new_session()
backend.sessions[sid5] = state5
reply5 = backend.process_turn(sid5, "Where is the hospital located?")
assert state5["step"] == "problem" and state5["data"]["problem"] == ""
assert "gemini is not active" in reply5.lower()
assert "health concern" in reply5.lower() and "?" in reply5
assert state5["step"] == "problem"  # outage fallback does not mutate booking state

# Expected booking details bypass the AI path, and varied patient question phrasings use Puter.
assert not backend.is_patient_question("tomorrow", "date", {})
assert not backend.is_patient_question("tomorrow?", "date", {})
assert not backend.is_patient_question("10 AM", "time", {})
assert not backend.is_patient_question("10 AM?", "time", {})
assert not backend.is_patient_question("Jamie Smith?", "name", {})
assert not backend.is_patient_question("I have a fever", "problem", {})
assert backend.is_patient_question("Can you tell me the opening hours", "date", {})
assert backend.is_patient_question("Yes, but what time does the clinic open", "confirm", {})
assert backend.is_patient_question("I have a fever, should I be worried", "problem", {})
assert backend.is_patient_question("What's the hospital's opening time", "problem", {})
assert backend.is_patient_question("Can I reschedule my appointment", "name", {})
assert backend.is_patient_question("I want to know if parking is available", "date", {})
assert backend.is_patient_question("the hospital closing time", "problem", {})
assert backend.is_patient_question("Does insurance cover this", "phone", {})
assert backend.is_patient_question("What happens if I miss my appointment", "confirm", {})

print("PASS: side-questions route to Puter; valid booking answers use fixed prompts without a model round-trip; booking state is preserved on interruptions; missing bridge falls back; mixed yes-plus-question cannot confirm a booking.")
