"""Test the second CMD conversation log path and quiet dashboard polling."""
from __future__ import annotations

import os
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent
backend_source = (ROOT / "backend" / "main.py").read_text(encoding="utf-8")
launcher = (ROOT / "START_BACKEND.bat").read_text(encoding="utf-8")
viewer_bat = (ROOT / "SHOW_CONVERSATION_FLOW.bat").read_text(encoding="utf-8")
viewer_py = (ROOT / "conversation_console.py").read_text(encoding="utf-8")

# Static guardrails for Windows launch + middleware behavior.
assert "FLOW_LOG_PATH" in backend_source
assert 'if conversation:' in backend_source and 'fp.write(line + "\\n")' in backend_source
assert 'start "AI Patient Conversation Flow" "%~dp0SHOW_CONVERSATION_FLOW.bat"' in launcher
assert 'runtime\\conversation_flow.log' in launcher
assert 'AI / PATIENT CONVERSATION FLOW' in viewer_py
assert 'path in quiet_paths and request.method == "GET"' in backend_source
assert "conversation_console.py" in viewer_bat

# Exercise the real log() function while isolating all generated DB/log files
# in a temp directory, then verify only conversation-tagged events reach the tail log.
with tempfile.TemporaryDirectory(prefix="sva-flow-log-test-") as td:
    tmp = Path(td)
    os.environ["DB_PATH"] = str(tmp / "appointments.db")
    os.environ["CONVERSATION_LOG_PATH"] = str(tmp / "conversation_flow.log")
    # This test exercises only logging, so provide a tiny STT stub when the
    # optional speech_recognition package is not installed in the test runner.
    sr_stub = types.ModuleType("speech_recognition")
    class _UnknownValueError(Exception):
        pass
    class _RequestError(Exception):
        pass
    class _Recognizer:
        operation_timeout = 0
    class _AudioData:
        def __init__(self, frame_data, sample_rate, sample_width):
            self.frame_data = frame_data
            self.sample_rate = sample_rate
            self.sample_width = sample_width
    sr_stub.UnknownValueError = _UnknownValueError
    sr_stub.RequestError = _RequestError
    sr_stub.Recognizer = _Recognizer
    sr_stub.AudioData = _AudioData
    sys.modules.setdefault("speech_recognition", sr_stub)
    sys.path.insert(0, str(ROOT))
    from backend import main as backend  # noqa: E402

    backend.log("AI -> PATIENT", "What health problem can I help with?", conversation=True)
    backend.log("PATIENT -> AI", "I have a headache.", conversation=True)
    backend.log("HTTP", "GET /api/admin/stats status=200", conversation=False)
    data = (tmp / "conversation_flow.log").read_text(encoding="utf-8")
    assert "[AI -> PATIENT] What health problem can I help with?" in data
    assert "[PATIENT -> AI] I have a headache." in data
    assert "api/admin/stats" not in data

print("PASS: START_BACKEND opens a second CMD; the live tail contains AI questions/patient answers only; routine dashboard/health polling is excluded from conversation logs.")
