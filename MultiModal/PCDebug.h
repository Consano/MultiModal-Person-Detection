// PCDebug.h - optional data stream to a PC (StreamFusion.py), started by a serial command.
//
// Commands (single characters over USB serial):
//   d   start debug output
//   x   stop debug output (also stops the audio stream)
//   a   also stream the raw microphone audio, for recordings (needs ENABLE_AUDIO 1)
//
// While debug output is on, the board sends:
//   # ...                      status lines (camera / models found, video on or off)
//   frame,time_ms,fps,...      a CSV header once, then one CSV row per frame
//   IMG,<w>,<h>,<bytes>        only with PC_DEBUG_VIDEO 1: followed by the raw grayscale frame
//   AUD,<first>,<count>        only after 'a': followed by <count> 16-bit samples (little-endian)
//                              of microphone audio, after AUDIO_GAIN. <first> is the running
//                              sample number of the first one, so gaps (dropped audio) show up.
//
// CSV columns: frame number, board time (ms), frames per second, camera and microphone
// confidence (0-100, empty when that model has no result), fused confidence (0-100),
// fusion rule, the result (1 = person), then timing in microseconds: camera capture, person
// model, fusion, and the audio model's DSP and neural network stages, then the RMS and peak
// level of the audio window the model saw (after AUDIO_GAIN, 0-32767). The audio columns are
// only filled on frames where a new audio classification ran.
//
// The "# mem" status lines give the memory figures for the resource table.
#ifndef PC_DEBUG_H
#define PC_DEBUG_H

static bool debugOn = false;
static bool debugAudioStream = false;
static uint32_t debugAudioSent = 0;            // audioTotal up to which samples have been sent
static uint32_t debugFrame = 0;
static uint32_t debugFps10 = 0;                // frames per second x 10, smoothed (integer maths,
                                               // as printf on the board may not support floats)
static unsigned long debugLastFrameMs = 0;
static bool debugCamOk = false, debugPersonOk = false, debugAudioOk = false;

// Names for the FusionRule values 0..3, in the same order as the enum in Fusion.h.
static const char *const kRuleNames[] = {"none", "camera", "microphone", "both"};

bool pcDebugActive() { return debugOn; }

// Remember what started successfully, for the status lines.
void pcDebugBegin(bool camOk, bool personOk, bool audioOk) {
  debugCamOk = camOk;
  debugPersonOk = personOk;
  debugAudioOk = audioOk;
}

// Memory figures, as "# mem <name>: <bytes>" lines (read by StreamFusion.py / analyze_logs.py).
static void printMem(const char *name, unsigned long bytes) {
  Serial.print("# mem ");
  Serial.print(name);
  Serial.print(": ");
  Serial.println(bytes);
}

// Static buffer sizes, the person model's measured arena use, and (if Mbed heap statistics
// are enabled in the build) the peak heap use.
static void printMemory() {
  printMem("camera raw buffer", (unsigned long)RAW_BYTES);
  printMem("camera gray buffer", (unsigned long)GRAY_BYTES);
  printMem("person arena used", (unsigned long)personArenaUsed());
  printMem("person arena size", (unsigned long)kTensorArenaSize);
#if ENABLE_AUDIO
  printMem("audio arena", (unsigned long)EI_CLASSIFIER_TFLITE_LARGEST_ARENA_SIZE);
  printMem("audio ring buffer", (unsigned long)sizeof(audioRing));
  printMem("audio thread stack", (unsigned long)sizeof(audioThreadStack));
  Serial.print("# audio gain: ");
  Serial.println(AUDIO_GAIN);
#endif
#if defined(MBED_HEAP_STATS_ENABLED) && MBED_HEAP_STATS_ENABLED
  mbed_stats_heap_t heap;
  mbed_stats_heap_get(&heap);
  printMem("heap peak", (unsigned long)heap.max_size);
#endif
}

static void printStatus() {
  Serial.print("# camera: ");       Serial.println(debugCamOk ? "ok" : "NOT FOUND");
  Serial.print("# person model: "); Serial.println(debugPersonOk ? "ok" : "FAILED");
  Serial.print("# audio model: ");  Serial.println(debugAudioOk ? "ok" : "off or FAILED");
  char line[48];
  snprintf(line, sizeof(line), "# video: %s, %dx%d", PC_DEBUG_VIDEO ? "on" : "off", IMG_W, IMG_H);
  Serial.println(line);
  printMemory();
  Serial.println("frame,time_ms,fps,camera,audio,fused,rule,person,"
                 "capture_us,person_us,fusion_us,audio_dsp_us,audio_nn_us,audio_rms,audio_peak");
}

// Check for d / x commands. Call every loop().
void pcDebugPoll() {
  while (Serial.available()) {
    char cmd = Serial.read();
    if (cmd == 'd' && !debugOn) { debugOn = true; printStatus(); }
    else if (cmd == 'x') { debugOn = false; debugAudioStream = false; }
#if ENABLE_AUDIO
    else if (cmd == 'a' && debugOn && !debugAudioStream) {
      debugAudioStream = true;
      debugAudioSent = audioTotal;             // start from now, not from old buffered audio
      Serial.println("# audio stream: on, 16-bit mono");
    }
#endif
  }
  if (debugOn && !Serial) { debugOn = false; debugAudioStream = false; }   // PC closed the port
}

// Writes "nn" (0-100) into buf, or nothing when there is no result (conf < 0).
static void pctField(char *buf, size_t n, float conf) {
  if (conf < 0.0f) buf[0] = '\0';
  else snprintf(buf, n, "%d", (int)(conf * 100.0f + 0.5f));
}

// Call once per processed frame. Sends the CSV row (and the frame) while debug is on.
void pcDebugFrame(float visionConf, float audioConf, const FusionResult &fusion,
                  uint32_t captureUs, uint32_t fusionUs) {
  unsigned long now = millis();
  debugFrame++;
  if (debugLastFrameMs != 0 && now > debugLastFrameMs) {
    uint32_t fps10 = 10000u / (now - debugLastFrameMs);
    // 70 % previous value, 30 % newest frame: steadies the number without hiding real changes.
    debugFps10 = debugFps10 ? (debugFps10 * 7 + fps10 * 3) / 10 : fps10;
  }
  debugLastFrameMs = now;
  if (!debugOn) return;                        // the frame rate above is tracked even when off

  char cam[8], aud[8], dsp[12] = "", nn[12] = "", rms[8] = "", pk[8] = "", row[176];
  pctField(cam, sizeof(cam), visionConf);
  pctField(aud, sizeof(aud), audioConf);
#if ENABLE_AUDIO
  // The audio model runs every AUDIO_HOP_MS, not every frame, so its timing and level are only
  // written on the first row after each classification.
  uint32_t dspUs, nnUs, rmsV, peakV;
  if (audioTakeStats(dspUs, nnUs, rmsV, peakV)) {
    snprintf(dsp, sizeof(dsp), "%lu", (unsigned long)dspUs);
    snprintf(nn, sizeof(nn), "%lu", (unsigned long)nnUs);
    snprintf(rms, sizeof(rms), "%lu", (unsigned long)rmsV);
    snprintf(pk, sizeof(pk), "%lu", (unsigned long)peakV);
  }
#endif
  snprintf(row, sizeof(row), "%lu,%lu,%lu.%lu,%s,%s,%d,%s,%d,%lu,%lu,%lu,%s,%s,%s,%s",
           (unsigned long)debugFrame, now, (unsigned long)(debugFps10 / 10), (unsigned long)(debugFps10 % 10),
           cam, aud, (int)(fusion.score * 100.0f + 0.5f), kRuleNames[fusion.rule], fusion.detected ? 1 : 0,
           (unsigned long)captureUs, (unsigned long)personInvokeUs, (unsigned long)fusionUs, dsp, nn, rms, pk);
  Serial.println(row);

#if PC_DEBUG_VIDEO
  // A text line announces the frame size, then the raw pixels follow, so the PC can read the
  // exact number of bytes before it looks for the next text line.
  char img[32];
  snprintf(img, sizeof(img), "IMG,%d,%d,%d", IMG_W, IMG_H, GRAY_BYTES);
  Serial.println(img);
  Serial.write(grayBuf, GRAY_BYTES);
#endif

#if ENABLE_AUDIO
  // New microphone samples since the last frame, straight from the ring buffer the model reads.
  // If the PC has fallen more than a ring buffer behind, the oldest samples are skipped; the
  // jump in <first> shows where.
  if (debugAudioStream) {
    uint32_t total = audioTotal;
    uint32_t pending = total - debugAudioSent;
    if (pending > AUDIO_RING_SAMPLES - 1024u) {
      debugAudioSent = total - (AUDIO_RING_SAMPLES - 1024u);
      pending = total - debugAudioSent;
    }
    if (pending > 0) {
      char hdr[40];
      snprintf(hdr, sizeof(hdr), "AUD,%lu,%lu", (unsigned long)debugAudioSent, (unsigned long)pending);
      Serial.println(hdr);
      // The ring wraps, so the block goes out in up to two pieces.
      uint32_t start = debugAudioSent & AUDIO_RING_MASK;
      uint32_t first = pending;
      if (start + first > AUDIO_RING_SAMPLES) first = AUDIO_RING_SAMPLES - start;
      Serial.write((const uint8_t *)&audioRing[start], first * sizeof(int16_t));
      if (pending > first) Serial.write((const uint8_t *)&audioRing[0], (pending - first) * sizeof(int16_t));
      debugAudioSent = total;
    }
  }
#endif
}

#endif  // PC_DEBUG_H
