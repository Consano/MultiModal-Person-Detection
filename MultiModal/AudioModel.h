// AudioModel.h - microphone capture (INMP441 over I2S) + the Edge Impulse footstep classifier.
//
// Include once, after <MultiModal-Person-Detection_inferencing.h> (the Edge Impulse header
// defines functions, so it can only be in one source file).
//
//   - A small high-priority thread drains the I2S driver into a ring buffer, so audio keeps
//     flowing while the main loop is busy with the camera.
//   - audioService() (called from loop()) classifies the most recent 1 s window every
//     AUDIO_HOP_MS and stores the footstep confidence.
//   - audioConfidence() hands that confidence (0..1) to the fusion.
#ifndef AUDIO_MODEL_H
#define AUDIO_MODEL_H

#include <Arduino_AdvancedAnalog.h>
#include <mbed.h>

#if !defined(EI_CLASSIFIER_SENSOR) || EI_CLASSIFIER_SENSOR != EI_CLASSIFIER_SENSOR_MICROPHONE
#error "The installed Edge Impulse library is not an audio (microphone) model."
#endif

#define AUDIO_RING_SAMPLES 32768u                    // power of two, larger than one model window
#define AUDIO_RING_MASK (AUDIO_RING_SAMPLES - 1u)
#define AUDIO_HOP_SAMPLES ((uint32_t)EI_CLASSIFIER_FREQUENCY * AUDIO_HOP_MS / 1000u)

#if AUDIO_RING_SAMPLES <= EI_CLASSIFIER_RAW_SAMPLE_COUNT
#error "AUDIO_RING_SAMPLES must be larger than the model window (EI_CLASSIFIER_RAW_SAMPLE_COUNT)"
#endif

// Breakout board pins: (WS, CK, SDI, SDO, MCK) - same wiring as MicTest/Mic_test.ino
static AdvancedI2S audioI2S(PB_9, PD_3, PI_2, NC, NC);
// Fixed stack, so starting the thread cannot fail for lack of heap.
static unsigned char audioThreadStack[4096] __attribute__((aligned(8)));
static rtos::Thread audioThread(osPriorityAboveNormal, sizeof(audioThreadStack), audioThreadStack, "audio");

static int16_t audioRing[AUDIO_RING_SAMPLES];
static volatile uint32_t audioTotal = 0;             // samples captured since start (written by the thread only)

static bool audioOk = false;
static int audioTargetIdx = -1;
static bool audioHasResult = false;
static float audioConf = 0.0f;                       // last footstep confidence, 0..1
static unsigned long audioResultAt = 0;              // millis() of that result
static uint32_t audioLastTotal = 0, audioWindowStart = 0;

// Thread: copy the left channel (INMP441 L/R pin tied to GND) into the ring buffer.
static void audioCaptureTask() {
  for (;;) {
    while (audioI2S.available()) {
      SampleBuffer buf = audioI2S.read();
      uint32_t t = audioTotal;
      for (size_t i = 0; i < buf.size(); i += 2) {   // interleaved L/R: step 2 = left only
        int32_t v = (int32_t)(int16_t)buf[i] * AUDIO_GAIN;
        if (v > 32767) v = 32767;
        else if (v < -32768) v = -32768;
        audioRing[t & AUDIO_RING_MASK] = (int16_t)v;
        t++;
      }
      audioTotal = t;                                // publish only after the samples are written
      buf.release();
    }
    delay(4);
  }
}

// Edge Impulse pulls the window through this callback.
static int audioGetData(size_t offset, size_t length, float *out) {
  for (size_t i = 0; i < length; i++) {
    out[i] = (float)audioRing[(audioWindowStart + offset + i) & AUDIO_RING_MASK];
  }
  return 0;
}

// Start the microphone and the capture thread. Returns false if anything failed.
bool audioBegin() {
  for (size_t ix = 0; ix < EI_CLASSIFIER_LABEL_COUNT; ix++) {
    if (strcmp(ei_classifier_inferencing_categories[ix], AUDIO_TARGET_LABEL) == 0) audioTargetIdx = (int)ix;
  }
  if (audioTargetIdx < 0) return false;

  // run_classifier_init() is deliberately not called: it turns on Edge Impulse's
  // "performance calibration", which replaces the scores with 1.0 / 0.0. The fusion needs the
  // real confidence, which run_classifier() returns without the init call.

  // mode, sample rate, samples per buffer, number of queued buffers
  if (!audioI2S.begin(AN_I2S_MODE_IN, EI_CLASSIFIER_FREQUENCY, 256, 16)) return false;
  if (audioThread.start(audioCaptureTask) != osOK) return false;
  audioOk = true;
  return true;
}

// Call every loop(). Runs the classifier when AUDIO_HOP_MS of new audio has arrived.
void audioService() {
  if (!audioOk) return;
  uint32_t total = audioTotal;
  if (total < EI_CLASSIFIER_RAW_SAMPLE_COUNT) return;                     // first window not full yet
  if (audioLastTotal != 0 && (uint32_t)(total - audioLastTotal) < AUDIO_HOP_SAMPLES) return;
  audioLastTotal = total;
  audioWindowStart = total - EI_CLASSIFIER_RAW_SAMPLE_COUNT;              // newest full window

  signal_t signal;
  signal.total_length = EI_CLASSIFIER_RAW_SAMPLE_COUNT;
  signal.get_data = &audioGetData;
  ei_impulse_result_t result = {0};

  if (run_classifier(&signal, &result, false) != EI_IMPULSE_OK) {
    audioHasResult = false;                                               // retried after the next hop
    return;
  }
  float c = result.classification[audioTargetIdx].value;
  audioConf = (c < 0.0f) ? 0.0f : (c > 1.0f ? 1.0f : c);
  audioResultAt = millis();
  audioHasResult = true;
}

// Footstep confidence for the fusion: 0..1, or -1 when there is no recent result.
float audioConfidence() {
  if (!audioOk || !audioHasResult) return -1.0f;
  if (millis() - audioResultAt > AUDIO_STALE_MS) return -1.0f;
  return audioConf;
}

#endif  // AUDIO_MODEL_H
