#include <WiFi.h>
#include <ESPmDNS.h>
#include <HTTPClient.h>
#include <LittleFS.h>
#include <math.h>
#include "driver/i2s.h"

// Smart Voice Appointment - ESP32 DevKit V1
// Startup: after Wi-Fi connects, request and play the AI greeting from backend /start.
// Interaction: press and HOLD button while speaking; RELEASE to upload the complete turn.
// Audio is filtered with a DC blocker + gentle quiet-block gate before English Google speech recognition.
// Audio is buffered in LittleFS so longer answers do not need a huge RAM allocation.
// INMP441 input: 16 kHz mono PCM, 16-bit. Backend TTS output: 24 kHz mono PCM, 16-bit.

const char* WIFI_SSID = "vivo";                 // Your Wi-Fi / phone-hotspot name
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD"; // Enter your Wi-Fi password here
// Resolve the PC's stable mDNS hostname on every request, so a changing router
// IPv4 lease does not require editing or re-uploading this ESP32 sketch.
const char* SERVER_HOSTNAME = "smartvoice"; // resolves smartvoice.local
const uint16_t SERVER_PORT = 8000;
const char* SESSION_ID = "esp32-reception-01";

#define BUTTON_PIN 32 // Normally-open pushbutton from GPIO32 to GND
#define STATUS_LED_PIN 2 // Onboard LED if fitted on this DevKit V1 board

// INMP441 I2S microphone -- ESP32 DevKit V1 wiring
#define MIC_BCLK  26  // INMP441 SCK / SCLK
#define MIC_WS    25  // INMP441 WS / LRCLK
#define MIC_DOUT  33  // INMP441 SD / DOUT

// MAX98357A I2S amplifier -- ESP32 DevKit V1 wiring
#define SPK_BCLK  27  // MAX98357A BCLK
#define SPK_LRC   14  // MAX98357A LRC / LRCLK
#define SPK_DIN   22  // MAX98357A DIN

#define SAMPLE_RATE_IN  16000
#define SAMPLE_RATE_OUT 24000
#define MIC_CAPTURE_GAIN 1.5f  // Reduce to 1.0 if loud speech clips; try 2.0 only if input is very quiet.
#define MAX_RECORDING_MS 40000UL  // Flash partition safety limit (~1.28 MB raw PCM)
#define MIN_RECORDING_MS 350UL
#define RECORD_FILE "/patient_audio.pcm"
#define MAX_UPLOAD_BYTES 2000000UL

bool backendSessionStarted = false;

// DevKit V1 normally has a single-color onboard LED on GPIO2 (if fitted).
// The LED turns ON for recording/errors and OFF for ready/upload states.
// RGB colors from the previous S3 firmware are reduced to this simple indicator.
void setStatusLed(uint8_t r, uint8_t g, uint8_t b) {
  bool redOrErrorState = (r > g && r > b);
  digitalWrite(STATUS_LED_PIN, redOrErrorState ? HIGH : LOW);
}

bool configureMic() {
  i2s_config_t cfg = {};
  cfg.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX);
  cfg.sample_rate = SAMPLE_RATE_IN;
  cfg.bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT;
  cfg.channel_format = I2S_CHANNEL_FMT_ONLY_LEFT;
  cfg.communication_format = I2S_COMM_FORMAT_STAND_I2S;
  cfg.intr_alloc_flags = ESP_INTR_FLAG_LEVEL1;
  cfg.dma_buf_count = 8;
  cfg.dma_buf_len = 512;
  cfg.use_apll = false;
  cfg.tx_desc_auto_clear = false;
  cfg.fixed_mclk = 0;
  esp_err_t err = i2s_driver_install(I2S_NUM_0, &cfg, 0, nullptr);
  if (err != ESP_OK) {
    Serial.printf("Mic I2S install error: %d\n", (int)err);
    return false;
  }

  i2s_pin_config_t pins = {};
  pins.mck_io_num = I2S_PIN_NO_CHANGE;
  pins.bck_io_num = MIC_BCLK;
  pins.ws_io_num = MIC_WS;
  pins.data_out_num = I2S_PIN_NO_CHANGE;
  pins.data_in_num = MIC_DOUT;
  err = i2s_set_pin(I2S_NUM_0, &pins);
  if (err != ESP_OK) {
    Serial.printf("Mic I2S pin error: %d\n", (int)err);
    i2s_driver_uninstall(I2S_NUM_0);
    return false;
  }
  i2s_zero_dma_buffer(I2S_NUM_0);
  Serial.println("Microphone I2S ready.");
  return true;
}

bool configureSpeaker() {
  i2s_config_t cfg = {};
  cfg.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_TX);
  cfg.sample_rate = SAMPLE_RATE_OUT;
  cfg.bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT;
  cfg.channel_format = I2S_CHANNEL_FMT_ONLY_LEFT;
  cfg.communication_format = I2S_COMM_FORMAT_STAND_I2S;
  cfg.intr_alloc_flags = ESP_INTR_FLAG_LEVEL1;
  cfg.dma_buf_count = 8;
  cfg.dma_buf_len = 512;
  cfg.use_apll = false;
  cfg.tx_desc_auto_clear = true;
  cfg.fixed_mclk = 0;
  esp_err_t err = i2s_driver_install(I2S_NUM_1, &cfg, 0, nullptr);
  if (err != ESP_OK) {
    Serial.printf("Speaker I2S install error: %d\n", (int)err);
    return false;
  }

  i2s_pin_config_t pins = {};
  pins.mck_io_num = I2S_PIN_NO_CHANGE;
  pins.bck_io_num = SPK_BCLK;
  pins.ws_io_num = SPK_LRC;
  pins.data_out_num = SPK_DIN;
  pins.data_in_num = I2S_PIN_NO_CHANGE;
  err = i2s_set_pin(I2S_NUM_1, &pins);
  if (err != ESP_OK) {
    Serial.printf("Speaker I2S pin error: %d\n", (int)err);
    i2s_driver_uninstall(I2S_NUM_1);
    return false;
  }
  i2s_zero_dma_buffer(I2S_NUM_1);
  Serial.println("Speaker I2S ready.");
  return true;
}

// Record while button remains held. Audio is written to flash in short chunks,
// avoiding a large dynamic RAM buffer on the ESP32 DevKit V1.
bool recordWhileHeld() {
  if (LittleFS.exists(RECORD_FILE)) LittleFS.remove(RECORD_FILE);
  File file = LittleFS.open(RECORD_FILE, FILE_WRITE);
  if (!file) {
    Serial.println("ERROR: Could not create recording file in LittleFS.");
    setStatusLed(255, 80, 0);
    return false;
  }

  i2s_zero_dma_buffer(I2S_NUM_0);
  int32_t raw[256];
  int16_t pcm[256];
  // DC/high-pass filter state, reset per recording.
  float previousInput = 0.0f;
  float previousOutput = 0.0f;
  size_t recordedBytes = 0;
  unsigned long recordStarted = millis();
  bool writeFailed = false;

  setStatusLed(255, 0, 0);
  Serial.println("Recording English speech with DC filter + gentle noise gate... hold, speak, then release.");

  while (digitalRead(BUTTON_PIN) == LOW && (millis() - recordStarted) < MAX_RECORDING_MS) {
    size_t bytesRead = 0;
    esp_err_t err = i2s_read(I2S_NUM_0, raw, sizeof(raw), &bytesRead, pdMS_TO_TICKS(50));
    if (err != ESP_OK || bytesRead == 0) continue;

    int samples = bytesRead / sizeof(int32_t);
    double energy = 0.0;
    for (int i = 0; i < samples; ++i) {
      // INMP441 commonly places its signed 24-bit sample in a 32-bit I2S word.
      float input = (float)(raw[i] >> 16);
      // First-order DC blocker/high-pass filter (~low-frequency rumble reduction).
      float filtered = input - previousInput + 0.995f * previousOutput;
      previousInput = input;
      previousOutput = filtered;
      // Mild digital gain improves low-level voice capture; clip safely.
      filtered *= MIC_CAPTURE_GAIN;

      if (filtered > 32767.0f) filtered = 32767.0f;
      if (filtered < -32768.0f) filtered = -32768.0f;
      pcm[i] = (int16_t)filtered;
      energy += (double)pcm[i] * (double)pcm[i];
    }

    // Gentle block noise gate: suppresses room noise between words without
    // hard-zeroing quiet speech. Stronger stationary noise reduction is done
    // on the backend before Google English speech recognition receives the audio.
    float blockRms = samples > 0 ? sqrtf((float)(energy / samples)) : 0.0f;
    float gate = 1.0f;
    if (blockRms < 220.0f) {
      gate = 0.18f;
    } else if (blockRms < 650.0f) {
      gate = 0.18f + 0.82f * ((blockRms - 220.0f) / 430.0f);
    }
    if (gate < 0.999f) {
      for (int i = 0; i < samples; ++i) {
        pcm[i] = (int16_t)((float)pcm[i] * gate);
      }
    }

    size_t chunkBytes = (size_t)samples * sizeof(int16_t);
    size_t written = file.write((const uint8_t*)pcm, chunkBytes);
    recordedBytes += written;
    if (written != chunkBytes) {
      writeFailed = true;
      Serial.println("ERROR: Flash storage filled or audio write failed.");
      break;
    }
  }

  // If the safety limit was reached while the button was still down, wait for release
  // so one hold can never accidentally trigger a second recording.
  bool limitReached = (millis() - recordStarted) >= MAX_RECORDING_MS;
  while (digitalRead(BUTTON_PIN) == LOW) delay(10);
  setStatusLed(0, 0, 40); // recording stopped; upload/AI processing
  file.flush();
  file.close();

  unsigned long duration = millis() - recordStarted;
  Serial.printf("Recording stopped: %lu ms, %u bytes.\n", duration, (unsigned int)recordedBytes);
  Serial.println("Button released. This answer will now be sent to the English Google STT/TTS backend.");
  if (limitReached) Serial.println("Maximum recording duration reached (40 seconds). Audio will be sent now.");

  if (writeFailed || recordedBytes == 0) {
    LittleFS.remove(RECORD_FILE);
    Serial.println("Recording failed; please press and hold the button to try again.");
    setStatusLed(255, 80, 0);
    return false;
  }
  if (duration < MIN_RECORDING_MS || recordedBytes < 8000) {
    LittleFS.remove(RECORD_FILE);
    Serial.println("Recording was too short. Press and hold the button, speak, then release.");
    setStatusLed(0, 80, 30);
    return false;
  }
  if (recordedBytes > MAX_UPLOAD_BYTES) {
    LittleFS.remove(RECORD_FILE);
    Serial.println("Recording too large for backend. Please make a shorter recording.");
    setStatusLed(255, 80, 0);
    return false;
  }
  return true;
}

void playHttpPcmBody(HTTPClient& http) {
  WiFiClient* stream = http.getStreamPtr();
  int remaining = http.getSize();
  i2s_set_clk(I2S_NUM_1, SAMPLE_RATE_OUT, I2S_BITS_PER_SAMPLE_16BIT, I2S_CHANNEL_MONO);

  uint8_t buffer[2049];
  uint8_t carry = 0;
  bool hasCarry = false;
  while ((remaining > 0) || (remaining == -1 && http.connected())) {
    int available = stream->available();
    if (available > 0) {
      size_t toRead = min((size_t)available, (size_t)2048);
      size_t prefix = hasCarry ? 1 : 0;
      int n = stream->readBytes(buffer + prefix, toRead);
      if (n <= 0) continue;
      if (hasCarry) {
        buffer[0] = carry;
        hasCarry = false;
      }
      size_t total = (size_t)n + prefix;
      if (total % 2 != 0) {
        carry = buffer[total - 1];
        hasCarry = true;
        --total;
      }
      if (total > 0) {
        size_t written = 0;
        size_t offset = 0;
        while (offset < total) {
          size_t chunk = min((size_t)2048, total - offset);
          esp_err_t err = i2s_write(I2S_NUM_1, buffer + offset, chunk, &written, portMAX_DELAY);
          if (err != ESP_OK || written == 0) break;
          offset += written;
        }
      }
      if (remaining > 0) remaining -= n;
    } else {
      if (!http.connected() && remaining > 0) {
        Serial.println("WARNING: Audio response ended before all bytes were received.");
        break;
      }
      if (remaining == 0) break;
      delay(2);
    }
  }
}

bool buildBackendUrl(const char* path, String& url) {
  IPAddress backendIp;
  for (uint8_t attempt = 0; attempt < 3; ++attempt) {
    backendIp = MDNS.queryHost(SERVER_HOSTNAME, 2500);
    if (backendIp != IPAddress(0, 0, 0, 0)) break;
    Serial.printf("mDNS lookup attempt %u failed for %s.local\n", (unsigned int)(attempt + 1), SERVER_HOSTNAME);
    delay(350);
  }
  if (backendIp == IPAddress(0, 0, 0, 0)) {
    Serial.printf("ERROR: Could not find %s.local. Check that the PC backend is running and both devices use the same Wi-Fi.\n", SERVER_HOSTNAME);
    return false;
  }
  url = String("http://") + backendIp.toString() + ":" + String(SERVER_PORT) + path;
  Serial.printf("Backend mDNS resolved: %s.local -> %s\n", SERVER_HOSTNAME, backendIp.toString().c_str());
  return true;
}

bool startConversationAndPlay() {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("Wi-Fi disconnected; cannot get the greeting.");
    setStatusLed(255, 80, 0);
    return false;
  }
  String startUrl;
  if (!buildBackendUrl("/start", startUrl)) {
    setStatusLed(255, 80, 0);
    return false;
  }

  HTTPClient http;
  http.setTimeout(60000);
  http.begin(startUrl);
  const char* responseHeaders[] = {"X-Reply", "X-Audio-Rate"};
  http.collectHeaders(responseHeaders, 2);
  http.addHeader("X-Session-ID", SESSION_ID);
  Serial.println("Requesting startup greeting: Hello, I am your appointment booking system...");
  int status = http.GET();
  if (status != HTTP_CODE_OK) {
    Serial.printf("Greeting HTTP error: %d, %s\n", status, http.getString().c_str());
    http.end();
    setStatusLed(255, 80, 0);
    return false;
  }
  Serial.println("Startup greeting received; playing it through the speaker now.");
  setStatusLed(0, 0, 40);
  playHttpPcmBody(http);
  http.end();
  setStatusLed(0, 80, 30);
  delay(350);
  setStatusLed(0, 30, 35);
  return true;
}

bool sendRecordingToBackend() {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("Wi-Fi disconnected. Recording remains in flash, reconnect and retry by resetting the device.");
    setStatusLed(255, 80, 0);
    return false;
  }

  File audioFile = LittleFS.open(RECORD_FILE, FILE_READ);
  if (!audioFile) {
    Serial.println("ERROR: Could not reopen the recorded audio file.");
    setStatusLed(255, 80, 0);
    return false;
  }
  size_t audioSize = audioFile.size();
  if (audioSize < 8000 || audioSize > MAX_UPLOAD_BYTES) {
    Serial.printf("ERROR: Invalid audio size: %u bytes.\n", (unsigned int)audioSize);
    audioFile.close();
    LittleFS.remove(RECORD_FILE);
    setStatusLed(255, 80, 0);
    return false;
  }

  String audioUrl;
  if (!buildBackendUrl("/audio", audioUrl)) {
    Serial.println("Recording is retained in flash. Reset after the backend/mDNS becomes available to retry.");
    setStatusLed(255, 80, 0);
    return false;
  }

  HTTPClient http;
  http.setTimeout(60000);
  http.begin(audioUrl);
  const char* responseHeaders[] = {"X-Transcript", "X-Reply", "X-Audio-Rate"};
  http.collectHeaders(responseHeaders, 3);
  http.addHeader("Content-Type", "application/octet-stream");
  http.addHeader("X-Session-ID", SESSION_ID);
  Serial.printf("Uploading %u bytes to English Google STT/TTS backend...\n", (unsigned int)audioSize);

  // HTTPClient streams from File rather than loading the full recording into RAM.
  int status = http.sendRequest("POST", &audioFile, audioSize);
  audioFile.close();
  if (status != HTTP_CODE_OK) {
    Serial.printf("Backend HTTP error: %d, %s\n", status, http.getString().c_str());
    http.end();
    Serial.println("The recording file was retained in flash, but a new recording will replace it.");
    setStatusLed(255, 80, 0);
    return false;
  }

  String transcript = http.header("X-Transcript");
  String nextReply = http.header("X-Reply");
  if (transcript.length()) Serial.printf("Google STT transcript (English): %s\n", transcript.c_str());
  if (nextReply.length()) Serial.printf("Next assistant question/reply: %s\n", nextReply.c_str());
  Serial.println("Answer received. Playing the next AI question/reply...");
  playHttpPcmBody(http);
  http.end();
  LittleFS.remove(RECORD_FILE);
  Serial.println("AI turn complete. Wait until speech ends, then press and HOLD the button, answer, and RELEASE it to send the next turn.");
  setStatusLed(0, 80, 30);
  delay(350);
  setStatusLed(0, 30, 35);
  return true;
}

void setup() {
  Serial.begin(115200);
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  pinMode(STATUS_LED_PIN, OUTPUT);
  digitalWrite(STATUS_LED_PIN, LOW);
  setStatusLed(0, 0, 40);

  if (!LittleFS.begin(true)) {
    Serial.println("ERROR: LittleFS could not be mounted. Check ESP32 partition scheme.");
    while (true) delay(1000);
  }

  if (!configureMic()) {
    Serial.println("FATAL: Microphone I2S setup failed. Check GPIO26/25/33 and the board package.");
    while (true) delay(1000);
  }
  if (!configureSpeaker()) {
    Serial.println("FATAL: Speaker I2S setup failed. Check GPIO27/14/22 and amplifier wiring.");
    while (true) delay(1000);
  }

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to Wi-Fi");
  unsigned long wifiStartedAt = millis();
  while (WiFi.status() != WL_CONNECTED) {
    setStatusLed(0, 0, 40);
    delay(500);
    Serial.print(".");
    if (millis() - wifiStartedAt >= 30000UL) {
      Serial.println();
      Serial.println("FATAL: Wi-Fi connection timed out.");
      Serial.println("Check WIFI_SSID and WIFI_PASSWORD near the top of this sketch, then upload again.");
      setStatusLed(255, 0, 0);
      while (true) delay(1000);
    }
  }
  Serial.println();
  Serial.print("ESP32 IP: ");
  Serial.println(WiFi.localIP());
  if (!MDNS.begin("smartvoice-device")) {
    Serial.println("WARNING: ESP32 mDNS client could not initialize. smartvoice.local lookup may fail.");
  } else {
    Serial.println("mDNS client ready; backend hostname: smartvoice.local");
  }
  setStatusLed(0, 80, 30);
  Serial.println("Startup flow: AI speaks its greeting and first question -> HOLD button and speak -> RELEASE to upload -> AI processes the answer and asks the next question.");

  delay(400);
  backendSessionStarted = startConversationAndPlay();
  if (!backendSessionStarted) {
    Serial.println("Could not play greeting. Check backend/API; the device will still accept recordings.");
  }
}

void loop() {
  static unsigned long lastPressMs = 0;
  if (digitalRead(BUTTON_PIN) == LOW && millis() - lastPressMs > 250) {
    lastPressMs = millis();
    // Debounce and require the button to still be down, then record until release.
    delay(25);
    if (digitalRead(BUTTON_PIN) == LOW) {
      bool recorded = recordWhileHeld();
      if (recorded) {
        sendRecordingToBackend();
      }
      // Ignore a held/released contact until the next distinct press.
      while (digitalRead(BUTTON_PIN) == LOW) delay(10);
    }
  }
  delay(5);
}
