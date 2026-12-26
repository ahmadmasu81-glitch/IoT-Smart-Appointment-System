"""Local tests for AI-generated (not hard-coded) normal questions via Puter."""
import os, sys, tempfile, types, time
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
os.environ["DB_PATH"] = str(Path(tempfile.mkdtemp()) / "natural-puter.db")
from fastapi.testclient import TestClient
import backend.main as backend
backend.text_to_pcm = lambda text, language: b"\x00\x00" * 100
backend.init_db(); backend.init_schedule_config()

# Prompt should specify a slot goal, not hand Puter a hard-coded question to repeat.
state = backend.new_session()
ctx = backend._question_context(state, "Begin")
ctx["patient_turn_kind"] = "booking_transition"
prompt = backend._puter_prompt("The patient gave a valid answer.", ctx)
assert "target field" in prompt.lower() or "target field" in prompt.lower() or "field goal" in prompt.lower()
assert "pending_booking_prompt" not in prompt
assert "exact pending booking prompt" not in prompt.lower()
assert backend._is_valid_natural_transition("Thanks for sharing. What brings you in today?", "problem")
assert backend._is_valid_natural_transition("I understand. When would be a good day for your appointment?", "date")
assert backend._is_valid_natural_transition("Thanks. Would you be happy for me to send this request to the hospital?", "confirm")

# The welcome and opening question use a fixed, pre-generated speech file.
call_log = []
def fake_puter(turn, context, **kwargs):
    call_log.append((turn, dict(context)))
    kind = context.get("patient_turn_kind")
    step = context.get("pending_booking_step", "problem")
    natural_questions = {
        "problem": "Hi, welcome. I can help you arrange an appointment. What brings you in today?",
        "symptom_duration": "I see. When did this start, roughly?",
        "first_visit": "Have you visited this hospital before?",
        "name": "May I have the patient's full name, please?",
        "phone": "What is the best number to reach you on?",
        "specific_doctor": "Would you like a particular doctor?",
        "preferred_doctor": "Which doctor would you prefer, if you know the name?",
        "date": "What day would work well for your appointment?",
        "time": "What time would suit you best?",
        "confirm": "Does everything sound right, and may I submit this request?",
    }
    if kind == "greeting": return natural_questions["problem"]
    if kind == "booking_transition": return natural_questions.get(step, "What health concern can I help with?")
    return "The schedule is a demo, so the hospital should confirm the actual hours. " + natural_questions.get(step, "What health concern can I help with?")

backend.call_puter_via_bridge = fake_puter
backend.PUTER_BRIDGE_LAST_SEEN = time.monotonic()
with TestClient(backend.app) as client:
    response = client.get("/start", headers={"X-Session-ID":"natural-greeting"})
    assert response.status_code == 200
    state = backend.sessions["natural-greeting"]
    assert "health concern would you like help with today" in state["conversation_history"][-1]["text"].lower()
    assert call_log == []  # fixed welcome requires no model wording call
    assert state["step"] == "problem"
    # Natural answer should advance state, then use the cached fixed question.
    reply = backend.process_turn("natural-greeting", "I have had a headache for two days")
    assert state["data"]["problem"]
    # The local NLP slot filler also detected the duration from the same natural sentence.
    assert state["data"]["symptom_duration"]
    assert state["step"] == "first_visit"
    assert "?" in reply
    assert call_log == []  # regular booking transitions also bypass Gemini
    assert "visited this hospital" in reply.lower()
    # A side question should be answered and the same pending field resumed.
    previous_step = state["step"]
    reply = backend.process_turn("natural-greeting", "What time does the clinic open?")
    assert state["step"] == previous_step
    assert "demo" in reply.lower()
    assert call_log[-1][1]["patient_turn_kind"] == "patient_question"
    assert backend._is_valid_natural_transition(reply, previous_step) or "visited this hospital" in reply.lower()


# Python owns fixed booking prompts; Puter remains responsible for open-ended Q&A.
messages = backend.get_messages()
assert all("?" not in value for value in messages.values()), messages
assert not hasattr(backend, "_NEXT_QUESTION_MARKERS")
assert backend._is_valid_natural_transition("I understand. What day would work best for you?", "date")
assert backend._is_valid_natural_transition("No problem. Could you share the appointment time that suits you?", "time")

# A fresh Puter phrasing that would not have matched the old fixed phrase-marker list is accepted.
state_dynamic = backend.new_session()
state_dynamic["step"] = "confirm"
novel_wording = "Could you choose the calendar day that suits your schedule?"
real_call = backend.call_puter_via_bridge
backend.call_puter_via_bridge = lambda *args, **kwargs: novel_wording
assert backend._ai_transition_reply("dynamic-phrasing", "name", "Sam Example", state_dynamic, messages={**backend.get_messages()}) == novel_wording
backend.call_puter_via_bridge = real_call

print("PASS: fixed greeting and booking prompts bypass Puter; side questions remain AI-generated; dynamic confirmation accepts natural model phrasing; side questions preserve the pending booking step.")
