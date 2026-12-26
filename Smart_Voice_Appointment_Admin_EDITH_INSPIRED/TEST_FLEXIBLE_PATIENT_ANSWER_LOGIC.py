"""Regression tests for varied patient wording in English, Hindi and Gujarati.

All network-facing voice/Gemini pieces are mocked; these tests exercise local NLP,
normalization, slot validation, and the rules that decide whether a field may be filled.
"""
from __future__ import annotations
import os
import sys
import tempfile
import types
from pathlib import Path

# Provide a small SpeechRecognition stub so the backend can be tested offline.
class UnknownValueError(Exception):
    pass
class RequestError(Exception):
    pass
class AudioData:
    def __init__(self, *args, **kwargs):
        self.frame_data = args[0] if args else b""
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
os.environ["DB_PATH"] = str(Path(tempfile.mkdtemp()) / "flexible-answer-test.db")

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "backend"))
from nlp_slot_filler import analyze_utterance
from multilingual_answers import normalize_answer_for_step
from backend import main as app

# Health concern can be expressed with many natural phrasings.
problem_cases = [
    "I have a fever", "Fever for two days", "I get fever every evening",
    "My head hurts", "My head is hurting", "My head is spinning",
    "My stomach hurts", "My back aches", "I feel like vomiting",
    "મને તાવ અને ખાંસી છે", "મને પેટમાં ગેસ થાય છે", "માથું દુખે છે",
    "मुझे तीन दिन से बुखार है", "मेरे पेट में दर्द है", "मुझे चक्कर आते हैं",
]
for utterance in problem_cases:
    normalized = app.normalize_step_answer(utterance, "problem")
    assert app.is_expected_answer(normalized, "problem", {}), ("problem", utterance, normalized)

# Duration can be a full sentence, a fragment, localized, approximate, or a count.
duration_cases = [
    ("for two days", "for two days"), ("around a week", "around a week"),
    ("thoda time se", "for some time"), ("do hafte se", "for two weeks"),
    ("છેલ્લા ત્રણ દિવસથી", "for three days"), ("ગઈકાલથી", "since yesterday"),
    ("तीन दिन से", "for three days"), ("पिछले तीन दिनों से", "for three days"),
]
for utterance, expected in duration_cases:
    normalized = app.normalize_step_answer(utterance, "symptom_duration")
    assert normalized == expected, ("duration", utterance, normalized, expected)
    assert app.is_expected_answer(normalized, "symptom_duration", {}), ("duration-valid", utterance, normalized)

# Names may be plain names or labelled in different scripts.
name_cases = [
    ("Riya Patel", "Riya Patel"),
    ("My name is Riya Patel", "Riya Patel"),
    ("મારું નામ રિયા પટેલ છે", "રિયા પટેલ"),
    ("नाम रिया पटेल है", "रिया पटेल"),
    ("मेरा नाम राहुल शर्मा है", "राहुल शर्मा"),
]
for utterance, expected in name_cases:
    normalized = normalize_answer_for_step(utterance, "name")
    assert normalized == expected, ("name", utterance, normalized, expected)
    assert app.is_expected_answer(normalized, "name", {}), ("name-valid", utterance, normalized)

# Mobile number capture: numeric, spoken digits, Romanized and native-script forms.
phone_cases = [
    ("My mobile number is 9876543210", "9876543210"),
    ("my number is nine eight seven six five four three two one zero", "9876543210"),
    ("मेरा मोबाइल नंबर नौ आठ सात छह पांच चार तीन दो एक शून्य", "9876543210"),
    ("મારો મોબાઇલ નંબર નવ આઠ સાત છ પાંચ ચાર ત્રણ બે એક શૂન્ય", "9876543210"),
    ("મારો નંબર ૯૮૭૬૫૪૩૨૧૦ છે", "9876543210"),
    ("my number is double nine eight seven six five four three two one", "9987654321"),
]
for utterance, expected in phone_cases:
    normalized = app.normalize_step_answer(utterance, "phone")
    assert normalized == expected, ("phone", utterance, normalized, expected)
    assert app.is_expected_answer(normalized, "phone", {}), ("phone-valid", utterance, normalized)

# First-visit yes/no and locale aliases.
for utterance in ["Yes, I have", "yeah, I have been here before", "હા, હું પહેલા આવ્યો છું", "हां, मैं पहले आया हूं", "Yash"]:
    assert app.classify_yes_no(utterance) == "yes", ("yes", utterance, app.classify_yes_no(utterance))
for utterance in ["No, this is my first time", "ના", "નહીં", "नहीं", "Nahi"]:
    assert app.classify_yes_no(utterance) == "no", ("no", utterance, app.classify_yes_no(utterance))
assert app.classify_yes_no("Yes, but change the date") is None
assert app.classify_yes_no("હા, પણ તારીખ બદલો") is None

# Doctor preference in conversational style, plus native language/no preference variants.
for utterance, expected_slot in [
    ("doctor Patel please", "Dr Patel"), ("Dr Shah", "Dr Shah"),
    ("I want Dr Patel", "Dr Patel"), ("મને ડૉક્ટર પટેલ જોઈએ", "Dr પટેલ"),
]:
    result = analyze_utterance(utterance, current_step="specific_doctor")
    assert result.slots.get("specific_doctor") == "Yes", ("doctor-choice", utterance, result)
    assert result.slots.get("preferred_doctor") == expected_slot, ("doctor-name", utterance, result)
    assert app.is_expected_answer(utterance, "specific_doctor", {})
for utterance in ["no preference", "any doctor is fine", "કોઈપણ ડૉક્ટર ચાલશે", "किसी भी डॉक्टर से काम चलेगा"]:
    normalized = app.normalize_step_answer(utterance, "specific_doctor")
    assert app.is_expected_answer(normalized, "specific_doctor", {}), ("doctor-no-pref", utterance, normalized)

# Relative/flexible dates and common time wording.
for phrase, expected in [
    ("today", "today"), ("tomorrow", "tomorrow"), ("day after tomorrow", "day after tomorrow"),
    ("પરમદિવસે", "day after tomorrow"), ("આવતા સોમવારે", "next Monday"), ("अगले सोमवार", "next Monday"),
]:
    normalized = app.normalize_step_answer(phrase, "date")
    assert normalized.lower() == expected.lower(), ("date-normalize", phrase, normalized, expected)
    assert app.is_expected_answer(normalized, "date", {}), ("date-valid", phrase, normalized)
for phrase, expected in [
    ("10 AM", "10:00 AM"), ("ten in the morning", "10:00 AM"),
    ("સવારે દસ વાગ્યે", "10:00 AM"), ("બપોરે સાડા ત્રણ વાગ્યે", "3:30 PM"),
    ("शाम साढ़े सात बजे", "7:30 PM"),
]:
    normalized = app.normalize_step_answer(phrase, "time")
    parsed = app.parse_appointment_time(normalized)
    assert parsed[0] == expected and parsed[1] == "ok", ("time", phrase, normalized, parsed, expected)
assert app.parse_appointment_time(app.normalize_step_answer("10", "time"))[1] == "needs_period"

# Combined details are extracted but questions do not fill unrelated slots.
combined = analyze_utterance(
    "I have a fever for two days, my name is Jamie Parker, my mobile number is 9876543210, and I need an appointment tomorrow at 10 AM",
    current_step="problem",
)
for key, expected in {
    "problem": "I have a fever", "symptom_duration": "for two days", "patient_name": "Jamie Parker",
    "phone": "9876543210", "appointment_date": "tomorrow", "appointment_time": "10 AM",
}.items():
    assert combined.slots.get(key) == expected, ("combined", key, expected, combined.slots)
side_question = analyze_utterance("What time does the clinic open tomorrow?", current_step="date")
assert side_question.intent == "patient_question" and not side_question.slots, side_question

print("PASS: flexible answer logic covers symptoms, duration, names, phone formats, yes/no, doctor preference, relative/local dates, time phrases, combined-slot filling and side-question safety.")
