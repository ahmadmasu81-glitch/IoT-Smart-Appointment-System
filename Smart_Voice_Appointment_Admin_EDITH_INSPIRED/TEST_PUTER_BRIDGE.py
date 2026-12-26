"""Test the local Puter.js browser bridge queue without calling an external AI model."""
import os, sys, tempfile, types, threading, time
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
os.environ["DB_PATH"] = str(Path(tempfile.mkdtemp()) / "puter-bridge.db")
from fastapi.testclient import TestClient
import backend.main as backend
backend.init_db()
backend.init_schedule_config()
backend.PUTER_BRIDGE_TOKEN = "test-bridge-token"
backend.PUTER_BRIDGE_TIMEOUT = 5
backend.PUTER_BRIDGE_LAST_SEEN = 0

with TestClient(backend.app) as client:
    page = client.get("/puter-bridge")
    assert page.status_code == 200, page.text
    assert "https://js.puter.com/v2/" in page.text
    assert 'model: "google/gemini-3.8-flash"' in page.text or "google/gemini-3.8-flash" in page.text
    assert "test-bridge-token" in page.text
    assert "GEMINI_API_KEY" not in page.text

    headers = {"X-Puter-Bridge-Token": backend.PUTER_BRIDGE_TOKEN}
    bad = client.get("/api/puter/next-job", headers={"X-Puter-Bridge-Token":"wrong"})
    assert bad.status_code == 403

    backend.PUTER_BRIDGE_LAST_SEEN = time.monotonic()
    result_holder = {}
    def worker():
        try:
            result_holder["answer"] = backend.call_puter_via_bridge(
                "What time does the clinic open?",
                {"patient_turn_kind":"patient_question", "pending_booking_step":"problem", "pending_booking_prompt":"What health problem do you have?", "expected_answer_type":"symptom", "clinic_schedule":{"mode":"DEMO"}},
            )
        except Exception as exc:
            result_holder["error"] = str(exc)
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    job = None
    for _ in range(50):
        response = client.get("/api/puter/next-job", headers=headers)
        assert response.status_code == 200, response.text
        job = response.json().get("job")
        if job:
            break
        time.sleep(0.05)
    assert job is not None, "queued job not delivered to bridge"
    assert job["model"] == "google/gemini-3.8-flash"
    assert "What time does the clinic open?" in job["prompt"]
    posted = client.post(f"/api/puter/jobs/{job['job_id']}/result", headers=headers, json={"answer":"The demo schedule lists opening hours, but the hospital must confirm them."})
    assert posted.status_code == 200, posted.text
    thread.join(timeout=2)
    assert not thread.is_alive(), "worker didn't receive the Puter bridge result"
    assert "demo schedule" in result_holder.get("answer", "").lower(), result_holder

print("PASS: local Puter bridge serves its page, checks token, queues a job, accepts browser result, and unblocks backend; no external Gemini API call or API key used.")
