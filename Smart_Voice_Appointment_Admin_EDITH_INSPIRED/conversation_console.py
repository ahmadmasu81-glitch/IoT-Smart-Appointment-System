"""Tail the dedicated AI/patient conversation log in a second Windows CMD window."""
from __future__ import annotations

import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG_SETTING = os.getenv("CONVERSATION_LOG_PATH", "runtime/conversation_flow.log").strip() or "runtime/conversation_flow.log"
LOG_PATH = Path(LOG_SETTING)
if not LOG_PATH.is_absolute():
    LOG_PATH = ROOT / LOG_PATH


def main() -> int:
    print("=" * 68, flush=True)
    print("SMART VOICE APPOINTMENT - AI / PATIENT CONVERSATION FLOW", flush=True)
    print("=" * 68, flush=True)
    print("This window shows AI questions and patient answers only.", flush=True)
    print("Admin webpage auto-refresh / HTTP request messages are excluded.", flush=True)
    print(f"Log file: {LOG_PATH}", flush=True)
    print("Waiting for the first conversation event...\n", flush=True)

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.touch(exist_ok=True)
    with LOG_PATH.open("r", encoding="utf-8", errors="replace") as fp:
        # The launcher clears this log each time it starts, so read from the
        # beginning to avoid missing an event if the first request arrives fast.
        fp.seek(0)
        while True:
            line = fp.readline()
            if line:
                print(line.rstrip("\r\n"), flush=True)
                continue
            time.sleep(0.15)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nConversation viewer stopped.", flush=True)
