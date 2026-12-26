#include <Arduino.h>
#include <math.h>
#include "driver/i2s.h"

// ESP32 DevKit V1
// INMP441 + MAX98357A + Speaker + Push Button
// No Wi-Fi or Gemini API required.

#define BUTTON_PIN 32
#define LED_PIN      2

// INMP441 microphone pins
#define MIC_BCLK    26
#define MIC_WS      25
#define MIC_DOUT    33

// MAX98357A amplifier pins
#define SPK_BCLK    27
#define SPK_LRC     14
#define SPK_DIN     22

#define SAMPLE_RATE 16000
#define FRAMES      256
#define MIC_GAIN    2

static int32_t micBuffer[FRAMES];
static int16_t speakerBuffer[FRAMES * 2];

bool micReady = false;
bool speakerReady = false;

// ==================================================
// MICROPHONE SETUP
// ==================================================

bool setupMicrophone() {
  i2s_config_t cfg = {};
  cfg.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX);
  cfg.sample_rate = SAMPLE_RATE;
  cfg.bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT;
  cfg.channel_format = I2S_CHANNEL_FMT_ONLY_LEFT;
  cfg.communication_format = I2S_COMM_FORMAT_STAND_I2S;
  cfg.intr_alloc_flags = ESP_INTR_FLAG_LEVEL1;
  cfg.dma_buf_count = 8;
  cfg.dma_buf_len = FRAMES;
  cfg.use_apll = false;
  cfg.tx_desc_auto_clear = false;
  cfg.fixed_mclk = 0;

  esp_err_t err = i2s_driver_install(I2S_NUM_0, &cfg, 0, nullptr);
  if (err != ESP_OK) {
    Serial.printf("MIC driver install error: %d\n", (int)err);
    return false;
  }

  i2s_pin_config_t pins = {};
  // Critical fix: don't let the legacy driver default MCLK to GPIO0.
  pins.mck_io_num = I2S_PIN_NO_CHANGE;
  pins.bck_io_num = MIC_BCLK;
  pins.ws_io_num = MIC_WS;
  pins.data_out_num = I2S_PIN_NO_CHANGE;
  pins.data_in_num = MIC_DOUT;

  err = i2s_set_pin(I2S_NUM_0, &pins);
  if (err != ESP_OK) {
    Serial.printf("MIC pin configuration error: %d\n", (int)err);
    i2s_driver_uninstall(I2S_NUM_0);
    return false;
  }

  i2s_zero_dma_buffer(I2S_NUM_0);
  Serial.println("Microphone ready.");
  return true;
}

// ==================================================
// SPEAKER SETUP
// ==================================================

bool setupSpeaker() {
  i2s_config_t cfg = {};
  cfg.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_TX);
  cfg.sample_rate = SAMPLE_RATE;
  cfg.bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT;
  cfg.channel_format = I2S_CHANNEL_FMT_RIGHT_LEFT;
  cfg.communication_format = I2S_COMM_FORMAT_STAND_I2S;
  cfg.intr_alloc_flags = ESP_INTR_FLAG_LEVEL1;
  cfg.dma_buf_count = 8;
  cfg.dma_buf_len = FRAMES;
  cfg.use_apll = false;
  cfg.tx_desc_auto_clear = true;
  cfg.fixed_mclk = 0;

  esp_err_t err = i2s_driver_install(I2S_NUM_1, &cfg, 0, nullptr);
  if (err != ESP_OK) {
    Serial.printf("Speaker driver install error: %d\n", (int)err);
    return false;
  }

  i2s_pin_config_t pins = {};
  // Critical fix: don't let the legacy driver default MCLK to GPIO0.
  pins.mck_io_num = I2S_PIN_NO_CHANGE;
  pins.bck_io_num = SPK_BCLK;
  pins.ws_io_num = SPK_LRC;
  pins.data_out_num = SPK_DIN;
  pins.data_in_num = I2S_PIN_NO_CHANGE;

  err = i2s_set_pin(I2S_NUM_1, &pins);
  if (err != ESP_OK) {
    Serial.printf("Speaker pin configuration error: %d\n", (int)err);
    i2s_driver_uninstall(I2S_NUM_1);
    return false;
  }

  i2s_zero_dma_buffer(I2S_NUM_1);
  Serial.println("Speaker ready.");
  return true;
}

// ==================================================
// SPEAKER BEEP TEST
// ==================================================

void playTone(uint16_t frequency, uint16_t durationMs) {
  uint32_t totalFrames = ((uint32_t)SAMPLE_RATE * durationMs) / 1000;
  uint32_t sampleIndex = 0;

  while (totalFrames > 0) {
    uint32_t count = totalFrames > FRAMES ? FRAMES : totalFrames;

    for (uint32_t i = 0; i < count; i++) {
      float angle = 2.0f * PI * frequency * sampleIndex / SAMPLE_RATE;
      int16_t sample = (int16_t)(9000.0f * sinf(angle));
      speakerBuffer[i * 2] = sample;
      speakerBuffer[i * 2 + 1] = sample;
      sampleIndex++;
    }

    size_t written = 0;
    esp_err_t err = i2s_write(
        I2S_NUM_1, speakerBuffer,
        count * 2 * sizeof(int16_t), &written, portMAX_DELAY
    );
    if (err != ESP_OK || written == 0) {
      Serial.printf("Tone output error: %d\n", (int)err);
      return;
    }
    totalFrames -= count;
  }
}

// ==================================================
// MICROPHONE TO SPEAKER AUDIO
// ==================================================

void passMicrophoneToSpeaker() {
  size_t bytesRead = 0;
  esp_err_t err = i2s_read(
      I2S_NUM_0, micBuffer, sizeof(micBuffer),
      &bytesRead, pdMS_TO_TICKS(25)
  );
  if (err != ESP_OK || bytesRead == 0) return;

  size_t samples = bytesRead / sizeof(int32_t);
  if (samples > FRAMES) samples = FRAMES;

  for (size_t i = 0; i < samples; i++) {
    // INMP441 carries signed audio in a 32-bit I2S word.
    int32_t sample = micBuffer[i] >> 16;
    sample *= MIC_GAIN;
    if (sample > 32767) sample = 32767;
    if (sample < -32768) sample = -32768;

    int16_t output = (int16_t)sample;
    speakerBuffer[i * 2] = output;
    speakerBuffer[i * 2 + 1] = output;
  }

  size_t bytesWritten = 0;
  err = i2s_write(
      I2S_NUM_1, speakerBuffer,
      samples * 2 * sizeof(int16_t),
      &bytesWritten, pdMS_TO_TICKS(50)
  );
  if (err != ESP_OK) {
    Serial.printf("Audio output error: %d\n", (int)err);
  }
}

// ==================================================
// SETUP
// ==================================================

void setup() {
  Serial.begin(115200);
  delay(500);
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  Serial.println();
  Serial.println("==============================");
  Serial.println("ESP32 FULL AUDIO HARDWARE TEST");
  Serial.println("==============================");

  speakerReady = setupSpeaker();
  if (!speakerReady) {
    Serial.println("ERROR: Check MAX98357A wiring.");
    return;
  }

  delay(200);
  Serial.println("Playing speaker test tones...");
  playTone(1000, 500);
  delay(180);
  playTone(1500, 500);
  delay(150);
  i2s_zero_dma_buffer(I2S_NUM_1);

  micReady = setupMicrophone();
  if (!micReady) {
    Serial.println("ERROR: Microphone setup failed.");
    Serial.println("Check the I2S pin configuration and wiring.");
    return;
  }

  Serial.println();
  Serial.println("ALL AUDIO DEVICES READY.");
  Serial.println("Hold button and speak.");
  Serial.println("Release button to stop monitoring.");
}

// ==================================================
// MAIN LOOP
// ==================================================

void loop() {
  if (!speakerReady || !micReady) {
    delay(1000);
    return;
  }

  if (digitalRead(BUTTON_PIN) == LOW) {
    delay(25);
    if (digitalRead(BUTTON_PIN) == LOW) {
      digitalWrite(LED_PIN, HIGH);
      i2s_zero_dma_buffer(I2S_NUM_0);
      i2s_zero_dma_buffer(I2S_NUM_1);
      Serial.println("MIC TO SPEAKER: ON");

      while (digitalRead(BUTTON_PIN) == LOW) {
        passMicrophoneToSpeaker();
      }

      digitalWrite(LED_PIN, LOW);
      i2s_zero_dma_buffer(I2S_NUM_1);
      Serial.println("MIC TO SPEAKER: OFF");
    }
  }
  delay(2);
}
