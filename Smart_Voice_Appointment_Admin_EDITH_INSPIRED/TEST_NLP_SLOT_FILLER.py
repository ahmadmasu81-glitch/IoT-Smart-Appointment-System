"""Local tests for the OPD natural-language intent and entity slot-filling module."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / "backend"))
from nlp_slot_filler import analyze_utterance

cases = [
    ("I have a fever for two days", "problem", {
        "problem": "I have a fever", "symptom_duration": "for two days",
    }),
    ("My name is Jamie Parker and my mobile number is 9876543210", "name", {
        "patient_name": "Jamie Parker", "phone": "9876543210",
    }),
    ("I need an appointment tomorrow at 10 AM. My name is Jamie Parker and my mobile number is 9876543210", "problem", {
        "patient_name": "Jamie Parker", "phone": "9876543210", "appointment_date": "tomorrow", "appointment_time": "10 AM",
    }),
    ("I am Alex Smith and I have a fever", "problem", {
        "patient_name": "Alex Smith", "problem": "I have a fever",
    }),
    ("I want to see Dr Patel on Friday at 10 AM", "specific_doctor", {
        "specific_doctor": "Yes", "preferred_doctor": "Dr Patel", "appointment_date": "Friday", "appointment_time": "10 AM",
    }),
    ("My mobile number is nine eight zero one two three four five six seven", "phone", {
        "phone": "9801234567",
    }),
    ("No preference", "preferred_doctor", {
        "specific_doctor": "No", "preferred_doctor": "No preference",
    }),
    ("I have a fever, should I be worried?", "problem", {
        "problem": "I have a fever",
    }),
    ("tomorrow at 10 AM", "date", {
        "appointment_date": "tomorrow", "appointment_time": "10 AM",
    }),
    ("What time does the clinic open tomorrow?", "date", {}),
    ("10 AM", "time", {"appointment_time": "10 AM"}),
    ("10", "time", {}),
]

for utterance, step, expected in cases:
    result = analyze_utterance(utterance, current_step=step)
    for key, value in expected.items():
        assert result.slots.get(key) == value, (utterance, step, key, value, result)
    if not expected:
        assert not result.slots, (utterance, step, result)
    for key in result.slots:
        assert result.slot_confidence.get(key, 0) >= 0.80, (utterance, result)

# A question is still a question even if it includes a time/date phrase; don't fill a slot by accident.
question = analyze_utterance("What time does the clinic open tomorrow?", current_step="date")
assert question.intent == "patient_question" and not question.slots, question

print(f"PASS: {len(cases)} NLP examples cover symptoms, duration, name, mobile, doctor, date/time, natural language, side-question intent, and AM/PM ambiguity.")
