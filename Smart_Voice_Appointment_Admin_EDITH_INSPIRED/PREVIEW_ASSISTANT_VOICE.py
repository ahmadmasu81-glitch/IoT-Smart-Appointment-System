"""Generate a short voice preview PCM/WAV from the configured TTS pipeline."""
from __future__ import annotations
import struct
import wave
from pathlib import Path
from backend import main

ROOT = Path(__file__).resolve().parent
TEXT = "Hello. I am your appointment assistant. I can help you arrange a hospital appointment. Let us begin. What health concern would you like help with today?"

try:
    pcm = main.text_to_pcm(TEXT, "en")
except Exception as exc:
    print(f"Voice preview failed: {type(exc).__name__}: {exc}")
    print("Check internet access; Edge TTS should fall back to gTTS when possible.")
    raise SystemExit(1)

out = ROOT / "runtime" / "voice_preview.wav"
out.parent.mkdir(parents=True, exist_ok=True)
with wave.open(str(out), "wb") as wav:
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(main.RATE_OUT)
    wav.writeframes(pcm)
print(f"Voice preview saved: {out}")
print(f"Profile: {main.VOICE_PROFILE}")
print("Style: clear, composed and lightly futuristic; E.D.I.T.H.-inspired broad traits, not an exact voice clone.")
print(f"Primary neural voice: {main.EDGE_TTS_VOICE}; rate={main.EDGE_TTS_RATE}; pitch={main.EDGE_TTS_PITCH}; volume={main.EDGE_TTS_VOLUME}")
print("Open the WAV file to listen. This preview file is not part of the distributed ZIP.")
