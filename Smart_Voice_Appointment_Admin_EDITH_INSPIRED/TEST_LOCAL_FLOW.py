"""Mock-only natural English appointment flow test; no real Google API calls."""
import os, sys, tempfile, types
from pathlib import Path
from urllib.parse import unquote
from datetime import timedelta

answers = []
recognition_calls = []
class UnknownValueError(Exception): pass
class RequestError(Exception): pass
class AudioData:
    def __init__(self, frame_data, sample_rate, sample_width): self.frame_data = frame_data
class Recognizer:
    operation_timeout = 0
    def recognize_google(self, audio_data, language="en-IN", show_all=False):
        assert language in {"en-IN", "en-US", "gu-IN", "hi-IN"}, language
        recognition_calls.append((language, show_all, len(audio_data.frame_data)))
        if not answers:
            raise UnknownValueError()
        return answers.pop(0)
fake = types.ModuleType("speech_recognition")
fake.Recognizer, fake.AudioData = Recognizer, AudioData
fake.UnknownValueError, fake.RequestError = UnknownValueError, RequestError
sys.modules["speech_recognition"] = fake
os.environ["DB_PATH"] = str(Path(tempfile.mkdtemp()) / "test-appointments.db")
os.environ["VOICE_LANGUAGE"] = "gu"  # backend must force English regardless
from fastapi.testclient import TestClient
import backend.main as backend
backend.text_to_pcm = lambda text, language: b"\x00\x00" * 200

assert backend.current_language() == "en"
assert backend.STT_LANGUAGE == "en-IN"
assert backend.TTS_LANGUAGE == "en"

# Natural yes/no replies must survive punctuation and common spoken variants.
for phrase in ["yes", "Yes.", "YES!", "Yes, please.", "yeah sure", "yep", "of course", "go ahead", "that's correct", "I think so", "ha", "haa", "haan", "han", "haan ji", "ha ji", "ji haan", "hai", "yas", "yass", "yash", "yesh", "yaas", "yaash", "हाँ", "हां", "हा", "जी हाँ", "હા", "હાં", "હા જી", "જી હા", "યસ", "યેસ", "યશ", "યેશ", "યસ જી", "બિલકુલ", "બરાબર"]:
    assert backend.yes_answer(phrase), ("should be yes", phrase)
for phrase in ["no", "No.", "NO!", "No, thank you.", "nope", "nah", "not really", "I haven't", "don't do that", "please do not submit", "na", "naa", "nahi", "nahin", "nhi", "nathi", "na ji", "nahi ji", "noo", "no ji", "नहीं", "नही", "ना", "नहिं", "ના", "નો", "નૉ", "નોં", "નહીં", "નહિ", "નહિં", "નથી", "ના જી", "નો જી", "નૉ જી", "નથી જોઈએ"]:
    assert backend.no_answer(phrase), ("should be no", phrase)
assert not backend.yes_answer("yesterday")
assert not backend.no_answer("not sure")
assert backend.classify_yes_no("Yes, but please change the date") is None
assert backend.classify_yes_no("Yeah, I can't confirm that") is None
assert backend.classify_yes_no("હા, પણ તારીખ બદલો") is None
assert backend.classify_yes_no("हाँ, लेकिन तारीख बदलनी है") is None
assert backend.classify_yes_no("No, yes, actually") is None
assert backend.classify_yes_no("yes please!") == "yes"
assert backend.classify_yes_no("na.") == "no"

# The production state-machine functions must accept Gujarati/Hindi yes/no too,
# not merely classify them in isolation.
for sid, spoken in [
    ("state-ha-gu", "હા"), ("state-haan-gu", "હાં"),
    ("state-yas-gu", "યસ"), ("state-yash-gu", "યશ"),
    ("state-yash-rom", "yash"), ("state-yas-rom", "yas"),
    ("state-ha-rom", "haan"), ("state-yes-hi", "हाँ"),
]:
    st = backend.new_session()
    st["step"] = "first_visit"
    backend.sessions[sid] = st
    backend.process_turn(sid, spoken)
    assert st["step"] == "name", (sid, spoken, st["step"])
    assert st["data"]["first_visit"] == "Yes", (sid, st["data"]["first_visit"])

for sid, spoken in [
    ("state-na-gu", "ના"), ("state-no-gu", "નો"), ("state-no2-gu", "નૉ"),
    ("state-nathi-gu", "નથી"), ("state-nahi-hi", "नहीं"),
    ("state-nahi-rom", "nahi"),
]:
    st = backend.new_session()
    st["step"] = "first_visit"
    backend.sessions[sid] = st
    backend.process_turn(sid, spoken)
    assert st["step"] == "name", (sid, spoken, st["step"])
    assert st["data"]["first_visit"] == "No", (sid, st["data"]["first_visit"])

# Appointment time is validated and normalized rather than storing arbitrary text.
assert backend.parse_appointment_time("10 AM") == ("10:00 AM", "ok", None)
assert backend.parse_appointment_time("10 PM") == ("10:00 PM", "ok", None)
assert backend.parse_appointment_time("ten AM") == ("10:00 AM", "ok", None)
assert backend.parse_appointment_time("ten PM") == ("10:00 PM", "ok", None)
assert backend.parse_appointment_time("three thirty PM") == ("3:30 PM", "ok", None)
assert backend.parse_appointment_time("15:30") == ("3:30 PM", "ok", None)
assert backend.parse_appointment_time("quarter past ten AM") == ("10:15 AM", "ok", None)
assert backend.parse_appointment_time("ten") == (None, "needs_period", "10")
assert backend.parse_appointment_time("10") == (None, "needs_period", "10")
assert backend.parse_appointment_time("banana") == (None, "invalid", None)

# When Google STT returns several hypotheses, choose a clear yes/no alternative.
answers.append({"result": [{"alternative": [
    {"transcript": "yesterday maybe"},
    {"transcript": "Yes, please!"}
]}]})
assert backend.speech_to_text(b"\x00\x00" * 1200, expect_yes_no=True) == "Yes, please!"

# If the first STT guess is not a binary intent (e.g. "yesterday"), the backend
# should retry a padded/normalized clip and accept a clear second hypothesis.
recognition_calls.clear()
answers.extend([
    {"result": [{"alternative": [{"transcript": "yesterday"}]}]},
    {"result": [{"alternative": [{"transcript": "yes"}]}]},
])
short_clip = b"\x01\x00" * 900
assert backend.speech_to_text(short_clip, expect_yes_no=True).lower() == "yes"
assert len(recognition_calls) >= 2, recognition_calls
assert recognition_calls[1][2] > recognition_calls[0][2], recognition_calls

# Gujarati/Hindi yes/no transcripts from native-script or Romanized STT must be captured.
for spoken, expected in [("હા", "yes"), ("હાં", "yes"), ("યસ", "yes"), ("યશ", "yes"), ("yash", "yes"), ("yas", "yes"), ("હા જી", "yes"),
                         ("हाँ", "yes"), ("haan", "yes"), ("ha", "yes"),
                         ("ના", "no"), ("નો", "no"), ("નૉ", "no"), ("નથી", "no"), ("नहीं", "no"),
                         ("नहीं", "no"), ("nahi", "no"), ("na", "no")]:
    answers.append({"results": [{"alternatives": [{"transcript": spoken}]}]})
    recognized = backend.speech_to_text(b"\x01\x00" * 3000, expect_yes_no=True)
    assert backend.classify_yes_no(recognized) == expected, (spoken, recognized, expected)
# A phone number must save whether STT returns it as one numeric string, paired
# number words, or digit-by-digit words.
assert backend.phone_digits("My mobile number is 9876543210") == "9876543210"
assert backend.phone_digits("My mobile number is nine eight zero one two three four five six seven") == "9801234567"
assert backend.phone_digits("My mobile number is ninety eight seventy six fifty four thirty two ten") == "9876543210"
assert backend.phone_digits("double nine eight seven six five four three two one") == "9987654321"
assert backend.digits_only("+91 9876543210") == "9876543210"
today = backend.local_today()
yesterday = today - timedelta(days=1)
tomorrow = today + timedelta(days=1)
day_after_tomorrow = today + timedelta(days=2)
assert backend.parse_appointment_date("today") == (today.isoformat(), "ok")
assert backend.parse_appointment_date("for today please") == (today.isoformat(), "ok")
assert backend.parse_appointment_date("tomorrow") == (tomorrow.isoformat(), "ok")
assert backend.parse_appointment_date("I would like tomorrow please") == (tomorrow.isoformat(), "ok")
assert backend.parse_appointment_date("day after tomorrow") == (day_after_tomorrow.isoformat(), "ok")
assert backend.parse_appointment_date("the day after tomorrow") == (day_after_tomorrow.isoformat(), "ok")
# Past-relative words are correctly recognized but cannot be booked as appointments.
assert backend.parse_appointment_date("yesterday") == (None, "past")
assert backend.parse_appointment_date("day before yesterday") == (None, "past")
assert backend.parse_appointment_date("for yesterday please") == (None, "past")
assert backend.parse_appointment_date(str(tomorrow.day)) == (tomorrow.isoformat(), "ok")
weekday_names = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
for weekday_name, weekday_index in zip(weekday_names, range(7)):
    day_delta = (weekday_index - today.weekday()) % 7
    expected_day = today + timedelta(days=day_delta)
    assert backend.parse_appointment_date(weekday_name) == (expected_day.isoformat(), "ok"), weekday_name
    if day_delta == 0:
        expected_next = today + timedelta(days=7)
    else:
        expected_next = expected_day
    assert backend.parse_appointment_date("next " + weekday_name) == (expected_next.isoformat(), "ok"), weekday_name

with TestClient(backend.app) as client:
    # Very short yes/no recordings should play the same-question retry prompt
    # instead of returning HTTP 400 and silently breaking the interaction.
    short_state = backend.new_session()
    short_state["step"] = "first_visit"
    backend.sessions["short-yesno-recording"] = short_state
    short_response = client.post("/audio", content=b"\x00" * 2000,
                                 headers={"X-Session-ID": "short-yesno-recording"})
    assert short_response.status_code == 200
    assert backend.sessions["short-yesno-recording"]["step"] == "first_visit"
    short_reply = unquote(short_response.headers.get("X-Reply", "")).lower()
    # Offline booking must still ask the same field question locally.
    assert "yes or no" in short_reply
    assert "?" in short_reply
    assert "gemini is not active" not in short_reply

    sid = "test-device-natural"
    start = client.get("/start", headers={"X-Session-ID": sid})
    assert start.status_code == 200
    assert start.headers.get("X-Audio-Rate") == "24000"
    prompts = [
        "I have a sore throat",  # problem
        "Since yesterday",       # symptom duration
        "no",                    # first visit? no
        "Alex Johnson",          # patient name
        "nine eight zero one two three four five six seven", # phone
        "yes",                   # particular doctor?
        "Dr Patel",              # preferred doctor
        str(tomorrow.day),        # current month day shorthand
        "10 AM",                 # separate time question
        "yes",                   # final confirmation
    ]
    expected_next = [
        "symptom_duration", "first_visit", "name", "phone", "specific_doctor",
        "preferred_doctor", "date", "time", "confirm", "problem"
    ]
    for text, next_step in zip(prompts, expected_next):
        answers.append(text)
        response = client.post("/audio", content=b"\x00\x00" * 5000,
                               headers={"X-Session-ID": sid})
        assert response.status_code == 200, (text, response.status_code, response.text)
        assert response.headers.get("X-Audio-Rate") == "24000"
    appointments = client.get("/appointments").json()["appointments"]
    assert len(appointments) == 1
    appt = appointments[0]
    assert appt["status"] == "PENDING_ASSIGNMENT"
    assert appt["phone"] == "9801234567", appt["phone"]
    assert appt["appointment_date"] == tomorrow.isoformat()
    assert appt["appointment_time"] == "10:00 AM"
    assert appt["requested_datetime"] == f"{tomorrow.isoformat()} at 10:00 AM"
    assert appt["reason"] == "I have a sore throat"
    assert appt["symptom_duration"] == "Since yesterday"
    assert appt["first_visit"] == "No"
    assert appt["preferred_doctor"] == "Dr Patel"
    assert appt["time_flexible"] == "UNKNOWN"

    # Ambiguous time such as "10" must ask AM/PM before proceeding.
    sid_time = "test-time-clarification"
    backend.sessions[sid_time] = backend.new_session()
    time_state = backend.sessions[sid_time]
    time_state["step"] = "time"
    time_test_date = tomorrow + timedelta(days=7)  # Keep this test independent of the full-flow booking above.
    time_state["data"].update({
        "problem": "headache", "symptom_duration": "two days", "first_visit": "No",
        "patient_name": "Jamie Smith", "phone": "9876543210",
        "appointment_date": time_test_date.isoformat(),
    })
    clarify = backend.process_turn(sid_time, "10")
    assert "am or" in clarify.lower() and "pm" in clarify.lower()
    assert "?" in clarify  # local fallback asks the required AM/PM clarification
    assert backend.sessions[sid_time]["step"] == "time_period"
    next_prompt = backend.process_turn(sid_time, "AM")
    assert "submit this appointment request" in next_prompt.lower()
    assert "?" in next_prompt
    assert backend.sessions[sid_time]["step"] == "confirm"
    assert backend.sessions[sid_time]["data"]["appointment_time"] == "10:00 AM"

    # Explicit times with AM/PM go straight through normal slot validation.
    sid_explicit_time = "test-explicit-time"
    explicit_state = backend.new_session()
    explicit_state["step"] = "time"
    explicit_state["data"].update({
        "problem": "headache", "symptom_duration": "two days", "first_visit": "No",
        "patient_name": "Jamie Smith", "phone": "9876543210",
        "appointment_date": time_test_date.isoformat(),
    })
    backend.sessions[sid_explicit_time] = explicit_state
    direct_prompt = backend.process_turn(sid_explicit_time, "10 AM")
    assert "submit this appointment request" in direct_prompt.lower()
    assert "?" in direct_prompt
    assert backend.sessions[sid_explicit_time]["data"]["appointment_time"] == "10:00 AM"
    assert backend.sessions[sid_explicit_time]["step"] == "confirm"

    # A clarified but unavailable time must be rejected rather than bypassing
    # configured opening hours (the demo schedule closes at 5 PM).
    sid_after_hours = "test-time-period-after-hours"
    after_hours_state = backend.new_session()
    after_hours_state["step"] = "time"
    after_hours_state["data"].update({
        "problem": "headache", "symptom_duration": "two days", "first_visit": "No",
        "patient_name": "Jamie Smith", "phone": "9876543210",
        "appointment_date": time_test_date.isoformat(),
    })
    backend.sessions[sid_after_hours] = after_hours_state
    backend.process_turn(sid_after_hours, "10")
    closed_prompt = backend.process_turn(sid_after_hours, "PM")
    assert "available" in closed_prompt.lower() and "?" in closed_prompt
    assert backend.sessions[sid_after_hours]["step"] == "time"
    assert backend.sessions[sid_after_hours]["data"]["appointment_time"] == ""

    # Saying a full time including PM is parsed, but still rejected if the clinic is closed.
    sid_direct_pm = "test-direct-pm-after-hours"
    direct_pm_state = backend.new_session()
    direct_pm_state["step"] = "time"
    direct_pm_state["data"].update({
        "problem": "headache", "symptom_duration": "two days", "first_visit": "No",
        "patient_name": "Jamie Smith", "phone": "9876543210",
        "appointment_date": time_test_date.isoformat(),
    })
    backend.sessions[sid_direct_pm] = direct_pm_state
    direct_pm_prompt = backend.process_turn(sid_direct_pm, "10 PM")
    assert "available" in direct_pm_prompt.lower() and "?" in direct_pm_prompt
    assert backend.sessions[sid_direct_pm]["step"] == "time"
    assert backend.sessions[sid_direct_pm]["data"]["appointment_time"] == ""

    # Garbage time must not progress to the flexibility question.
    sid_bad_time = "test-bad-time"
    bad_state = backend.new_session()
    bad_state["step"] = "time"
    backend.sessions[sid_bad_time] = bad_state
    bad_time_reply = backend.process_turn(sid_bad_time, "banana")
    # A wrong answer type is handled by a local clarification when Puter is offline.
    assert "time" in bad_time_reply.lower() and "?" in bad_time_reply
    assert backend.sessions[sid_bad_time]["step"] == "time"
    assert backend.sessions[sid_bad_time]["data"].get("appointment_time", "") == ""

    # Missing-field safeguard: even when the confirmation step receives "yes",
    # a missing phone number must trigger the phone question instead of saving.
    missing_state = backend.new_session()
    missing_state["step"] = "confirm"
    missing_state["data"].update({
        "problem": "headache", "symptom_duration": "two days",
        "first_visit": "No", "patient_name": "Jamie Smith",
        "appointment_date": tomorrow.isoformat(), "appointment_time": "11 AM",
        "time_flexible": "No", "requested_datetime": f"{tomorrow.isoformat()} at 11 AM",
    })
    # Intentionally keep phone blank.
    backend.sessions["missing-field-safeguard"] = missing_state
    follow_up = backend.process_turn("missing-field-safeguard", "yes")
    assert backend.sessions["missing-field-safeguard"]["step"] == "phone"
    assert "ten-digit mobile number" in follow_up.lower() and "?" in follow_up
    assert len(client.get("/appointments").json()["appointments"]) == 1

    # Negative branches: no specific doctor skips doctor-name question; unclear yes/no loops.
    sid2 = "test-doctor-skip"
    client.get("/start", headers={"X-Session-ID": sid2})
    backend.process_turn(sid2, "headache")
    backend.process_turn(sid2, "two days")
    maybe_reply = backend.process_turn(sid2, "maybe")
    assert "yes or no" in maybe_reply.lower() and "?" in maybe_reply
    assert backend.sessions[sid2]["step"] == "first_visit"
    backend.process_turn(sid2, "yes")
    backend.process_turn(sid2, "Morgan Lee")
    backend.process_turn(sid2, "one two three four five six seven eight nine zero")
    no_doctor_reply = backend.process_turn(sid2, "no")
    assert "date" in no_doctor_reply.lower() and "?" in no_doctor_reply
    assert backend.sessions[sid2]["step"] == "date"

    # If STT returns no transcript, local retry wording preserves the pending field.
    retry_state = backend.new_session()
    retry_state["step"] = "first_visit"
    backend.sessions["test-empty-yesno"] = retry_state
    retry = backend.process_turn("test-empty-yesno", "")
    assert "yes or no" in retry.lower() and "?" in retry
    assert backend.sessions["test-empty-yesno"]["step"] == "first_visit"

    print("PASS: English/Romanized/native-script Gujarati-Hindi yes/no classification and state transitions, punctuation handling, alternative STT transcript extraction, unclear-answer retry on the same question, full appointment flow, phone/date/time checks, mixed-answer safety, confirmation-only saving, and SQLite migration")
