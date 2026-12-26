# Smart Voice Appointment — Puter Gemini + E.D.I.T.H.-Inspired Voice Edition

A Windows-first voice appointment receptionist for **ESP32 DevKit V1**, with English Google Web Speech recognition, an E.D.I.T.H.-inspired clear US-English female neural voice preset with gTTS fallback, a Python/FastAPI booking backend, SQLite persistence, a browser admin dashboard, and conditional Gemini Q&A through **Puter.js**.

## Important change in this edition

- The backend no longer calls Google's Gemini REST API directly.
- There is **no `GEMINI_API_KEY` setting** and no Google Gemini API key is required.
- A local browser page at `http://127.0.0.1:8000/puter-bridge` loads `https://js.puter.com/v2/` and calls `puter.ai.chat()` using `google/gemini-3.8-flash`.
- The Python backend detects broad spoken question intent. Side-questions and field-mismatched answers are routed to Puter Gemini. Routine booking questions use pre-generated audio files so they are not delayed by another model wording request.
- Python remains authoritative for data extraction, validation, slot availability, question order, and booking save/confirmation. Puter answers patient side-questions and helps with dynamic validation/confirmation wording, but cannot mutate or submit appointment data.
- The flow asks 6-10 unique booking questions: problem, symptom duration, previous visit, name, mobile number, doctor preference (and doctor name only if requested), date, time, and final confirmation. Time-period clarification and question retries do not add new unique booking fields.
- After a side-question response, the exact pending appointment field is resumed. Existing collected details and state are preserved.

Puter.js runs in the browser, so **the Puter Gemini Bridge browser tab must stay open**. On first run, click **Enable Puter AI**. The page tries Puter's temporary-user sign-in flow so you don't need a Google Gemini API key; Puter may still show an authorization/sign-in prompt. Click **Test Gemini response** to verify that the browser can get a response from the selected model.

## E.D.I.T.H.-inspired assistant voice

The voice preset has been changed from the earlier lower-pitched Jarvis-inspired style to an original, clear, composed, lightly futuristic US-English assistant style. It uses Microsoft Edge neural TTS `en-US-AvaNeural`, slightly slower pacing, a small pitch lift, clearer upper frequencies, level compression, output gain, and a limiter. The audio is still returned as **24 kHz mono signed 16-bit PCM** expected by the ESP32.

This is an **inspired style, not an exact reproduction or clone** of the original E.D.I.T.H. film voice. The selected neural TTS voice is a separately available stock voice; it is not the character voice. If Edge TTS is unavailable, the project falls back to gTTS US English, which may sound different because gTTS cannot select the same neural voice.

Default settings in `backend/.env.example`:

```dotenv
TTS_ENGINE=edge
EDGE_TTS_VOICE=en-US-AvaNeural
EDGE_TTS_RATE=-2%
EDGE_TTS_VOLUME=+8%
EDGE_TTS_PITCH=+1Hz
VOICE_PROFILE=edith-inspired-calm-futuristic-assistant
TTS_TLD=com
TTS_PITCH_FACTOR=1.02
TTS_VOLUME_GAIN=1.85
```

- `EDGE_TTS_VOICE` selects the primary neural voice. The current preset uses `en-US-AvaNeural`.
- `EDGE_TTS_RATE=-2%` gives measured pacing; `EDGE_TTS_PITCH=+1Hz` lightly lifts the tone without an exaggerated effect.
- `EDGE_TTS_VOLUME=+8%` and `TTS_VOLUME_GAIN=1.85` increase perceived loudness with a limiter to help avoid digital clipping. Physical volume is still limited by the MAX98357A, speaker, supply and enclosure.
- `TTS_PITCH_FACTOR=1.02` applies only to gTTS fallback audio.
- No Edge TTS API key is needed, but internet access is required. If Edge TTS fails, the backend logs a fallback event and tries gTTS.

Change settings in `backend/.env` and restart the backend. To preview the selected voice, run `PREVIEW_ASSISTANT_VOICE.bat`; it writes `runtime/voice_preview.wav`. This is a backend-only change, so the ESP32 `.ino` does not need to be re-uploaded.

See `EDITH_INSPIRED_VOICE_GUIDE_GUJARATI.txt` for Gujarati setup notes.

## Quick start on Windows

1. Extract this project to a writable folder.
2. Double-click `START_BACKEND.bat`.
3. The batch file creates `.venv`, installs `requirements.txt` (including Edge TTS), copies `backend/.env.example` to `backend/.env` if needed, and starts FastAPI.
4. When the backend is ready, the browser opens the **Puter Gemini Bridge** and Admin Dashboard. On the Puter Bridge page, click **Enable Puter AI** once, then optionally click **Test Gemini response**.
5. Keep that bridge tab open while the ESP32 runs. The Admin Dashboard uses the same SQLite database as the backend and refreshes appointments automatically.
6. Open `firmware/SmartVoiceAppointment/SmartVoiceAppointment.ino` in Arduino IDE only if you need to update the ESP32 firmware. Backend-only changes do not require an `.ino` re-upload. The separate audio hardware test is `firmware/AudioHardwareTest/AudioHardwareTest.ino`; do not open or compile both sketches together.

### Arduino IDE firmware compile settings

- Board package: **esp32 by Espressif Systems, version 2.0.17**. This firmware uses the legacy ESP-IDF I2S driver (`driver/i2s.h`); Arduino-ESP32 Core 3.x replaced that I2S API, so the old sketch will not compile unchanged on Core 3.x.
- Board: **ESP32 Dev Module**.
- Open the main sketch from its matching folder: `firmware/SmartVoiceAppointment/SmartVoiceAppointment.ino`.
- The audio hardware test is a separate sketch. Open it separately from `firmware/AudioHardwareTest/AudioHardwareTest.ino` when testing the microphone and speaker.
- The firmware uses ESP32 core-provided Wi-Fi, HTTP, LittleFS, and I2S headers; no extra Arduino Library Manager libraries are required.
- For exact steps, see `firmware/ARDUINO_COMPILE_FIX.txt`.

Stable Local Wi-Fi address (mDNS — no manually maintained IPv4)
-----------------------------------------------------------------
The backend automatically advertises `smartvoice.local` on the PC's active LAN interface. Use:

- On this PC: `http://127.0.0.1:8000/admin`
- On Android / another device on the same Wi-Fi: `http://smartvoice.local:8000/admin`
- Health check from the same Wi-Fi: `http://smartvoice.local:8000/health`

The hostname stays the same if the router changes the PC's IPv4 lease. The backend discovers the current private IPv4 at startup and checks it every 15 seconds, refreshing the mDNS advertisement when DHCP changes the address. The ESP32 main firmware uses `MDNS.queryHost("smartvoice", ...)` before each request to resolve the current address; no server IPv4 is stored in the `.ino`, and no firmware edit/re-upload is required after a DHCP address change. The initial firmware upload still requires setting the Wi-Fi SSID/password once.

Requirements and limitations:

1. Start the PC backend before resetting the ESP32. Keep the PC and ESP32/Android on the same normal Wi-Fi/LAN (not a guest network with client isolation).
2. Android should use Wi-Fi with mobile data/VPN temporarily disabled for the first hostname test. Android's current DNS resolver supports `.local` mDNS lookups, but VPN/mobile-data paths may not resolve `.local`.
3. If Windows Defender Firewall blocks discovery or HTTP, right-click `ALLOW_FIREWALL_SMARTVOICE.bat` and choose Run as administrator while connected to a Private network. It adds only UDP 5353 and TCP 8000 rules for Private profiles.
4. If the PC has multiple network adapters or a VPN, set `MDNS_ADVERTISE_IP=YOUR_WIFI_IPV4` in `backend/.env`, matching the PC's Wi-Fi adapter address. Do not change `MDNS_HOSTNAME=smartvoice` unless you also update the ESP32 `SERVER_HOSTNAME`.
5. This is a local-network hostname, not an Internet/public domain. It does not need port forwarding. For access away from this Wi-Fi, use a separately secured VPN/tunnel deployment rather than exposing the admin dashboard publicly.

The required Python package `zeroconf` is installed by `START_BACKEND.bat` from `requirements.txt`.

URLs:

- Admin dashboard: `http://127.0.0.1:8000/admin`
- Puter Gemini bridge: `http://127.0.0.1:8000/puter-bridge`
- Health: `http://127.0.0.1:8000/health`
- API docs: `http://127.0.0.1:8000/docs`
- Configured availability: `http://127.0.0.1:8000/availability/YYYY-MM-DD`

## Configure `.env`

`backend/.env` is for local backend settings, not for a Gemini key. The relevant AI setting is:

```dotenv
PUTER_MODEL=google/gemini-3.8-flash
PUTER_BRIDGE_TIMEOUT=45
```

No Google Gemini API key is used or needed by this project. Do not add a Gemini key to the ESP32 firmware. Puter.js performs the model call from the local browser and handles its own account/authorization model.

Other settings include `ADMIN_USERNAME`, `ADMIN_PASSWORD`, `DB_PATH`, `CLINIC_SCHEDULE_PATH`, `STT_LANGUAGE`, `TTS_LANGUAGE`, and `CONVERSATION_LOG_PATH`. The default admin login is for local development only; change `ADMIN_PASSWORD` before letting another device access patient records.

## Voice question flow

The startup greeting uses pre-generated fixed audio. Puter answers genuine patient side-questions. The normal fixed booking prompts are spoken from pre-generated PCM audio, without waiting for Gemini to rewrite each prompt. The first run prepares these files in the background; later runs reuse them from `runtime/tts_cache/`. If a file is missing or invalid, the backend generates it with Edge TTS (gTTS fallback) and saves it. Personalized confirmation read-backs and dynamic answers are synthesized on demand and are not persisted, to avoid saving patient-specific audio. Invalid answers still receive a field-specific clarification; only a genuine unrelated patient question gets the spoken notice “Gemini is not active right now” when the model is unavailable. Python owns slot validation, date/time checks, question limits, and final save authorization. The booking data model is deliberately bounded to 6-10 required/conditional question steps:

1. Health problem.
2. How long the problem has been present.
3. Previous hospital visit (Yes/No).
4. Patient name.
5. Ten-digit mobile number.
6. Doctor preference (Yes/No), then doctor name only if requested.
7. Appointment date.
8. Appointment time.
9. Read-back confirmation.

A patient who requests a specific doctor gets one additional doctor-name question, so the longest normal path is 10 unique booking questions. A path without a named doctor uses 9. AM/PM clarification, retries, and patient side-questions do not count as new booking fields. The cache contains only generic fixed prompts; changing confirmation details, patient names, symptoms, and phone information are never stored in disk audio files. Cache readiness is shown at `/tts/cache/status` and in `/health`. Dates support today/tomorrow, weekdays, day numbers and full dates in `Asia/Kolkata`. Times are normalized in English, Gujarati, Hindi, and common Romanized speech. If a complete AM/PM time was already supplied in an earlier answer, the separate time question is skipped; if only an hour was supplied, the assistant asks only whether it means AM or PM. Gujarati/Hindi letter-name forms such as “એ એમ” / “पी एम” are accepted. Gujarati/Hindi spoken Yes/No variants are supported even though the spoken AI voice remains English. Full mobile numbers are saved as text, but console conversation logs only show the last four digits.

## Local NLP intent detection and OPD slot filling

`backend/nlp_slot_filler.py` adds a lightweight local NLP pipeline for appointment intake. It is a deterministic rule-and-pattern extractor rather than a trained neural network, so it runs locally with no API key or extra model download. It classifies an utterance as a booking-slot fill, patient side-question, mixed question plus details, or unclassified, and proposes fields such as:

- Health problem/symptom and symptom duration.
- Patient name and a complete labelled 10-digit mobile number (including spoken English digit words).
- Previous hospital visit, doctor preference, and preferred doctor name.
- Appointment date and time, including phrases such as “tomorrow at 10 AM” when the active booking step makes the context clear.
- Time flexibility and question intent.

The backend validates every candidate again before saving it. One natural utterance can fill multiple missing fields, for example “I have a fever for two days, my name is Jamie Parker, my mobile number is 9876543210, and I need an appointment tomorrow at 10 AM.” It then skips fields already captured and asks the next missing question. The parser avoids extracting a date/time from a side question such as “What time does the clinic open tomorrow?” and never treats a parsed set of details as final confirmation.

Run the NLP tests with:

```bat
.venv\Scripts\python.exe TEST_NLP_SLOT_FILLER.py
.venv\Scripts\python.exe TEST_NLP_FORM_FILL.py
```

This local module improves structured field extraction but is not a medically trained model and does not diagnose patients. Puter Gemini remains responsible for answering patient side-questions, while the Python backend owns appointment data validation and booking state.

## Conditional Puter Gemini Q&A

When the patient asks a side question (for example, “What time does the clinic open?”) or gives a reply that does not match the expected field, the backend creates a queued job. The local Puter bridge handles side questions and dynamic clarification/confirmation wording. Routine next booking prompts are fixed and use the pre-generated audio cache:

```js
puter.ai.chat(prompt, {
  model: 'google/gemini-3.8-flash',
  normalize: true,
  max_tokens: 180
})
```

Puter's result is returned to the Python backend. On patient side-questions, Puter answers and resumes the same pending booking field. On valid booking answers, Python validates and stores the field, then plays the cached fixed question audio. Missing files are generated automatically. Personalized confirmation read-backs and patient-specific replies use on-demand TTS. If Puter is unavailable, fixed booking prompts still work; a separate patient question gets the Gemini-inactive notice plus the pending booking question. Puter cannot submit, confirm, cancel, or edit an appointment. The backend still validates fields, checks configured slots, and saves a request only after a clear final Yes. The flow is bounded to 10 unique booking questions.

The conversation has bounded state: the backend chooses the next missing field; routine questions use audio cache files while Puter handles open-ended patient questions and dynamic clarification/confirmation replies. The bridge API is restricted to loopback requests and uses a per-run random token. If Puter is offline, fixed prompts still play from cache and booking continues; for unrelated questions only, the user hears that Gemini is not active and the current booking question is repeated. No failure path skips validation or creates a booking without explicit confirmation.

## Two CMD windows

`START_BACKEND.bat` opens:

- Main CMD: backend/startup/errors.
- **AI Patient Conversation Flow** CMD: `[AI -> PATIENT]`, `[PATIENT -> AI]`, booking/validation events, and Puter job status. Dashboard polling is not written to that conversation log.

It also opens the Puter bridge browser page and the admin dashboard.


## General patient question routing

The backend detects broad spoken questions, including common contractions (for example, "what's the hospital opening time"), indirect questions, questions mixed into a valid-looking answer, and short clinic-related question fragments even when STT omits punctuation. Valid answers for the current booking field stay on the regular booking path. Side-questions and mismatched answers go to Puter Gemini. After Gemini replies, the exact pending booking prompt is repeated and the session state is preserved. Gemini itself cannot change appointment data or submit a booking.

See `ANY_QUESTION_TO_GEMINI.txt` for examples. The Puter bridge tab must be open and enabled for live Gemini answers.

## Admin Dashboard

Dashboard features include overview cards, search/filter, appointment details, edit/reschedule, doctor and room assignment, confirm/reject/cancel/complete, slot-availability view, CSV export, a Device page (server/client IP, hostname, OS, CPU, RAM, disk, browser, timezone and screen details), and a live Conversation Flow page. Conversation entries use simple serial reference numbers (1, 2, 3 ... N); phone-like mobile numbers are masked in the flow view. Patient records require HTTP Basic authentication. Avoid exposing this development HTTP server directly to the public internet; use HTTPS and stronger production authentication for real patient data.

## Clinic schedule limitation

Edit `backend/clinic_schedule.json`. The included hours are explicitly a **DEMO schedule**, not verified hospital hours. Replace it with the actual approved clinic schedule before using slot checks. There is no live hospital/doctor roster integration in this package; accepted voice requests remain `PENDING_ASSIGNMENT` until the hospital assigns a doctor and confirms the final slot.

## Tests

From the project folder, with the virtual environment created by `START_BACKEND.bat`:

```bat
.venv\Scripts\python.exe -m py_compile backend\main.py backend\nlp_slot_filler.py
.venv\Scripts\python.exe TEST_NLP_SLOT_FILLER.py
.venv\Scripts\python.exe TEST_NLP_FORM_FILL.py
.venv\Scripts\python.exe TEST_LOCAL_FLOW.py
.venv\Scripts\python.exe TEST_SLOT_VALIDATION.py
.venv\Scripts\python.exe TEST_EXPECTED_ANSWER_ROUTING.py
.venv\Scripts\python.exe TEST_PUTER_QUESTION_ROUTING.py
.venv\Scripts\python.exe TEST_TTS_FILE_CACHE.py
.venv\Scripts\python.exe TEST_PUTER_BRIDGE.py
.venv\Scripts\python.exe TEST_ADMIN_DASHBOARD.py
.venv\Scripts\python.exe TEST_AUTO_OPEN_AND_REFRESH.py
.venv\Scripts\python.exe TEST_CONVERSATION_CONSOLE.py
.venv\Scripts\python.exe TEST_FULL_PUTER_VOICE_ASSISTANT.py
```

The test suite uses mocked speech/model responses; it does not call an external Puter model. A live model test is available in the Puter bridge page's **Test Gemini response** button.

## Speech service note

`SpeechRecognition.recognize_google()` and `gTTS` use unofficial public Google web endpoints instead of official Google Cloud STT/TTS APIs. They require internet access and may be rate-limited or changed upstream.


## Dynamic Puter question system

See `DYNAMIC_PUTER_QUESTION_SYSTEM.txt`. The welcome and routine booking questions use fixed pre-generated audio; Puter remains active for open-ended questions and dynamic clarification/confirmation replies.

## Flexible patient answer logic (multi-language input)

The backend and `backend/nlp_slot_filler.py` are designed to accept different natural
phrasing instead of requiring one exact response. They normalize common English,
Hindi, Gujarati, Romanized Gujarati/Hindi, numeric and spoken digit forms; extract
multiple explicit slots from one utterance; distinguish appointment answers from
side-questions; validate fields before changing state; and ask for clarification instead
of saving a value of the wrong type. See `FLEXIBLE_PATIENT_ANSWER_LOGIC_GUJARATI.txt`
for examples and limitations. Use `TEST_ALL_LOCAL.bat` to run the offline/mock regression
suite after the first setup.


## Puter offline fallback

See `PUTER_OFFLINE_BOOKING_FALLBACK_GUJARATI.txt` for the no-Puter behavior and a quick manual test: regular booking continues with local fallback questions; only an unrelated patient question triggers “Gemini is not active right now,” followed by the same pending booking question.
