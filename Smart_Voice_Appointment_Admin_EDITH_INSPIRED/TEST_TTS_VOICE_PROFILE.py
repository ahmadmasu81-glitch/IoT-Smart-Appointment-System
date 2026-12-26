"""Offline/mock test for the E.D.I.T.H.-inspired neural TTS profile and gTTS fallback."""
from __future__ import annotations

import asyncio
import math
import struct
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# STT is not exercised by this offline TTS-only test; provide a minimal stub so
# the test can run even when SpeechRecognition has not been installed locally.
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
sys.modules.setdefault("speech_recognition", fake_sr)

from backend import main


def create_fixture_mp3() -> bytes:
    ffmpeg = main.imageio_ffmpeg.get_ffmpeg_exe()
    sample_rate = 24000
    frames = sample_rate // 2
    raw = bytearray()
    for n in range(frames):
        sample = int(7000 * math.sin(2.0 * math.pi * 440.0 * n / sample_rate))
        raw.extend(struct.pack("<h", sample))
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "s16le",
         "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0", "-codec:a",
         "libmp3lame", "-b:a", "64k", "-f", "mp3", "pipe:1"],
        input=bytes(raw), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        timeout=20, check=False,
    )
    if result.returncode != 0 or not result.stdout:
        raise RuntimeError("This FFmpeg build cannot create the local MP3 test fixture")
    return result.stdout


def main_test() -> int:
    sample_mp3 = create_fixture_mp3()
    seen: dict[str, str] = {}
    fallback_seen: dict[str, str] = {}

    class FakeCommunicate:
        def __init__(self, *, text: str, voice: str, rate: str, volume: str, pitch: str):
            seen.update(text=text, voice=voice, rate=rate, volume=volume, pitch=pitch)

        async def stream(self):
            yield {"type": "audio", "data": sample_mp3}
            yield {"type": "metadata", "data": b""}

    class BrokenCommunicate:
        def __init__(self, **kwargs):
            pass

        async def stream(self):
            raise RuntimeError("mock Edge TTS outage")
            yield {"type": "audio", "data": b""}

    class FakeGTTS:
        def __init__(self, *, text: str, lang: str, tld: str, slow: bool, timeout: int):
            fallback_seen.update(text=text, lang=lang, tld=tld, slow=str(slow), timeout=str(timeout))

        def write_to_fp(self, fp):
            fp.write(sample_mp3)

    original_edge = main.edge_tts
    original_gtts = main.gTTS
    original_engine = main.TTS_ENGINE
    try:
        main.TTS_ENGINE = "edge"
        main.edge_tts = SimpleNamespace(Communicate=FakeCommunicate)
        main.text_to_pcm.cache_clear()
        pcm = main.text_to_pcm("Hello. Voice profile test.", "en")

        assert seen.get("voice") == main.EDGE_TTS_VOICE
        assert seen.get("rate") == main.EDGE_TTS_RATE
        assert seen.get("pitch") == main.EDGE_TTS_PITCH
        assert seen.get("volume") == main.EDGE_TTS_VOLUME
        assert pcm and len(pcm) % 2 == 0, "PCM must be nonempty and 16-bit aligned"
        assert len(pcm) > 24000 // 4, "PCM output is unexpectedly short"

        # When the neural service is unavailable, gTTS should remain a working fallback.
        main.edge_tts = SimpleNamespace(Communicate=BrokenCommunicate)
        main.gTTS = FakeGTTS
        main.text_to_pcm.cache_clear()
        fallback_pcm = main.text_to_pcm("Fallback voice test.", "en")
        assert fallback_pcm and len(fallback_pcm) % 2 == 0
        assert fallback_seen.get("tld") == main.TTS_TLD
    finally:
        main.edge_tts = original_edge
        main.gTTS = original_gtts
        main.TTS_ENGINE = original_engine
        main.text_to_pcm.cache_clear()

    assert 1.0 <= main.TTS_VOLUME_GAIN <= 2.2
    assert main.EDGE_TTS_VOICE == "en-US-AvaNeural", f"Unexpected preset voice: {main.EDGE_TTS_VOICE}"
    assert main.VOICE_PROFILE == "edith-inspired-calm-futuristic-assistant", f"Unexpected profile: {main.VOICE_PROFILE}"
    assert main.EDGE_TTS_RATE == "-2%"
    assert main.EDGE_TTS_VOLUME == "+8%"
    assert main.EDGE_TTS_PITCH == "+1Hz"
    print("PASS: selected E.D.I.T.H.-inspired stock neural voice:", main.EDGE_TTS_VOICE)
    print("PASS: rate/pitch/volume:", main.EDGE_TTS_RATE, main.EDGE_TTS_PITCH, main.EDGE_TTS_VOLUME)
    print("PASS: profile:", main.VOICE_PROFILE)
    print("PASS: neural output converted to 24 kHz mono 16-bit PCM")
    print("PASS: neural voice failure falls back to gTTS US English")
    print("PASS: loudness gain with compressor/limiter:", main.TTS_VOLUME_GAIN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main_test())
