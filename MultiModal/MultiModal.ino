// MultiModal.ino - person detection on the Portenta H7 from a camera and a microphone.
//
// Every loop: capture a camera frame, run the person model on it, take the latest footstep
// score from the audio model (which runs on its own schedule), and combine the two in
// Fusion.h. The result drives the blue LED.
//
//   Camera.h        OV2640 capture into a grayscale buffer
//   PersonModel.h   TFLM person classifier on that buffer
//   AudioModel.h    INMP441 microphone + Edge Impulse footstep classifier
//   Fusion.h        the person / no-person decision and its thresholds
//   PCDebug.h       data stream to the PC, started by sending 'd' over serial

#include <Arduino.h>

// ===================== Configuration =====================================================
// ---- Camera ----
#define STREAM_320X240 0        // 1 = 320x240, 0 = 160x120
#define CAM_CLKRC 0x80          // sensor clock divider (0x80 bit = double clock).
#define CAM_DVP_DIV 0x08        // pixel clock divider (reg 0xD3)

// ---- Audio ----
#define ENABLE_AUDIO 1                  // 1 = run the footstep model on the microphone
#define AUDIO_TARGET_LABEL "Footsteps"  // the Edge Impulse class that means a person is there
#define AUDIO_GAIN 12                   // digital gain on the raw samples (saturating). Chosen by replaying
                                        // a recording through the model: 11-12 separates walking from a
                                        // quiet room; 15+ makes the room's own hiss read as footsteps
#define AUDIO_HOP_MS 500                // classify the latest 1 s of audio this often
#define AUDIO_STALE_MS 2000             // ignore an audio result older than this

// ---- Output ----
#define DETECT_LED LEDB                 // on while a person is detected (active low)
#define PC_DEBUG_VIDEO 0                // 1 = debug output also sends every camera frame

// Fusion thresholds and weights are in Fusion.h.
// =========================================================================================

// The Edge Impulse header has to come first, as PersonModel.h checks its kernel settings and
// AudioModel.h uses its model parameters.
#include <MultiModal-Person-Detection_inferencing.h>

#include "Camera.h"
#include "PersonModel.h"
#include "Fusion.h"
#if ENABLE_AUDIO
#include "AudioModel.h"
#endif
#include "PCDebug.h"

// Last reported decision, used to act only when the result changes.
bool personPresent = false;

// Updates the LED and, when the PC debug stream is off, prints a line on every change.
void showDetection(const FusionResult &fusion) {
  if (fusion.detected == personPresent) return;
  personPresent = fusion.detected;
  digitalWrite(DETECT_LED, personPresent ? LOW : HIGH);    // the Portenta LEDs are active low
  if (Serial && !pcDebugActive()) {
    Serial.println(personPresent ? "Person detected" : "No person");
  }
}

void setup() {
  Serial.begin(921600);                                    // USB serial, the baud rate is not used
  pinMode(DETECT_LED, OUTPUT);
  digitalWrite(DETECT_LED, HIGH);                          // LED off

  // Each part reports whether it started. A part that failed stays off and the rest of the
  // system keeps running (the fusion leaves out a model with no result).
  bool camOk = camBegin();
  bool personOk = personModelBegin();
#if ENABLE_AUDIO
  bool audioOk = audioBegin();
#else
  bool audioOk = false;
#endif
  pcDebugBegin(camOk, personOk, audioOk);
}

void loop() {
  pcDebugPoll();                // checks for the 'd' / 'x' debug commands
#if ENABLE_AUDIO
  audioService();               // classifies the newest 1 s of audio every AUDIO_HOP_MS
#endif

  // Stage timings are measured in microseconds and reported in the PC debug log.
  // No new frame this time (DMA timeout or a dropped frame): try again on the next loop.
  uint32_t captureStart = micros();
  if (!camCapture()) return;
  uint32_t captureUs = micros() - captureStart;

  // Confidences are 0..1, or -1 when that model has no result.
  float visionConf = personModelRun(grayBuf);
#if ENABLE_AUDIO
  float audioConf = audioConfidence();
#else
  float audioConf = -1.0f;
#endif
  uint32_t fusionStart = micros();
  FusionResult fusion = fuseDetections(visionConf, audioConf);
  uint32_t fusionUs = micros() - fusionStart;
  showDetection(fusion);
  pcDebugFrame(visionConf, audioConf, fusion, captureUs, fusionUs);
}
