"""Verify persistent fixed-question audio reuse without calling a live TTS service."""
import os
import sys
import tempfile
import types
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
os.environ["DB_PATH"] = str(Path(tempfile.mkdtemp()) / "tts-cache-test.db")

import backend.main as backend

backend.TTS_CACHE_DIR = Path(tempfile.mkdtemp()) / "tts_cache"
backend.text_to_pcm.cache_clear()
prompt = next(iter(backend.FIXED_BOOKING_QUESTION_TEXTS))
expected_pcm = b"\x01\x00" * 160
calls = []

def fake_generate(text):
    calls.append(text)
    return expected_pcm

backend._generate_tts_pcm = fake_generate
first = backend.text_to_pcm(prompt, "en")
assert first == expected_pcm
assert calls == [prompt]
cache_file = backend._fixed_question_cache_path(prompt, "en")
assert cache_file is not None and cache_file.is_file()
assert cache_file.read_bytes() == expected_pcm

# Clearing only the in-memory cache simulates a server restart; disk audio wins.
backend.text_to_pcm.cache_clear()
def tts_must_not_run(_text):
    raise AssertionError("TTS should not run when a saved fixed-question file exists")
backend._generate_tts_pcm = tts_must_not_run
second = backend.text_to_pcm(prompt, "en")
assert second == expected_pcm

# Personalized/dynamic replies are generated on demand and never written to disk.
backend.text_to_pcm.cache_clear()
dynamic_calls = []
def dynamic_generate(text):
    dynamic_calls.append(text)
    return expected_pcm
backend._generate_tts_pcm = dynamic_generate
dynamic_text = "Alex, your appointment request is for Friday at ten AM."
assert backend.text_to_pcm(dynamic_text, "en") == expected_pcm
assert dynamic_calls == [dynamic_text]
assert len(list(backend.TTS_CACHE_DIR.glob("*.pcm"))) == 1

status = backend.fixed_question_audio_status()
assert status["cached_questions"] == 1
assert status["total_fixed_prompts"] == len(backend.FIXED_TTS_TEXTS)
assert backend.FIXED_GREETING_TEXT in backend.FIXED_TTS_TEXTS

print("PASS: first fixed question is synthesized and saved; after in-memory cache reset the PCM file is reused without TTS; fixed greeting is included; personalized dynamic speech is not persisted.")
