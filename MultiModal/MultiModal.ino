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
#define AUDIO_GAIN 50                   // digital gain on the raw samples (saturating)
#define AUDIO_HOP_MS 500                // classify the latest 1 s of audio this often
#define AUDIO_STALE_MS 2000             // ignore an audio result older than this

// ---- Output ----
#define DETECT_LED LEDB                 // on while a person is detected (active low)
#define PC_DEBUG_VIDEO 0                // 1 = debug output also sends every camera frame

// Fusion thresholds and weights are in Fusion.h.
// =========================================================================================

#include <MultiModal-Person-Detection_inferencing.h>

#include "Camera.h"
#include "PersonModel.h"
#include "Fusion.h"
#if ENABLE_AUDIO
#include "AudioModel.h"
#endif
#include "PCDebug.h"

bool personPresent = false;

void showDetection(const FusionResult &fusion) {
  if (fusion.detected == personPresent) return;
  personPresent = fusion.detected;
  digitalWrite(DETECT_LED, personPresent ? LOW : HIGH);
  if (Serial && !pcDebugActive()) {
    Serial.println(personPresent ? "Person detected" : "No person");
  }
}

void setup() {
  Serial.begin(921600);
  pinMode(DETECT_LED, OUTPUT);
  digitalWrite(DETECT_LED, HIGH);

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
  pcDebugPoll();
#if ENABLE_AUDIO
  audioService();               // classifies the newest 1 s of audio every AUDIO_HOP_MS
#endif

  if (!camCapture()) return;

  float visionConf = personModelRun(grayBuf);
#if ENABLE_AUDIO
  float audioConf = audioConfidence();
#else
  float audioConf = -1.0f;
#endif
  FusionResult fusion = fuseDetections(visionConf, audioConf);
  showDetection(fusion);
  pcDebugFrame(visionConf, audioConf, fusion);
}
