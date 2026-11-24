// PCDebug.h - optional data stream to a PC (StreamFusion.py), started by a serial command.
//
// Commands (single characters over USB serial):
//   d   start debug output
//   x   stop debug output
//
// While debug output is on, the board sends:
//   # ...                      status lines (camera / models found, video on or off)
//   frame,time_ms,fps,...      a CSV header once, then one CSV row per frame
//   IMG,<w>,<h>,<bytes>        only with PC_DEBUG_VIDEO 1: followed by the raw grayscale frame
//
// CSV columns: frame number, board time (ms), frames per second, camera and microphone
// confidence (0-100, empty when that model has no result), fused confidence (0-100),
// fusion rule, and the result (1 = person).
#ifndef PC_DEBUG_H
#define PC_DEBUG_H

static bool debugOn = false;
static uint32_t debugFrame = 0;
static uint32_t debugFps10 = 0;                // frames per second x 10, smoothed
static unsigned long debugLastFrameMs = 0;
static bool debugCamOk = false, debugPersonOk = false, debugAudioOk = false;

static const char *const kRuleNames[] = {"none", "camera", "microphone", "both"};

bool pcDebugActive() { return debugOn; }

// Remember what started successfully, for the status lines.
void pcDebugBegin(bool camOk, bool personOk, bool audioOk) {
  debugCamOk = camOk;
  debugPersonOk = personOk;
  debugAudioOk = audioOk;
}

static void printStatus() {
  Serial.print("# camera: ");       Serial.println(debugCamOk ? "ok" : "NOT FOUND");
  Serial.print("# person model: "); Serial.println(debugPersonOk ? "ok" : "FAILED");
  Serial.print("# audio model: ");  Serial.println(debugAudioOk ? "ok" : "off or FAILED");
  char line[48];
  snprintf(line, sizeof(line), "# video: %s, %dx%d", PC_DEBUG_VIDEO ? "on" : "off", IMG_W, IMG_H);
  Serial.println(line);
  Serial.println("frame,time_ms,fps,camera,audio,fused,rule,person");
}

// Check for d / x commands. Call every loop().
void pcDebugPoll() {
  while (Serial.available()) {
    char cmd = Serial.read();
    if (cmd == 'd' && !debugOn) { debugOn = true; printStatus(); }
    else if (cmd == 'x') debugOn = false;
  }
  if (debugOn && !Serial) debugOn = false;     // PC closed the port
}

// Writes "nn" (0-100) into buf, or nothing when there is no result (conf < 0).
static void pctField(char *buf, size_t n, float conf) {
  if (conf < 0.0f) buf[0] = '\0';
  else snprintf(buf, n, "%d", (int)(conf * 100.0f + 0.5f));
}

// Call once per processed frame. Sends the CSV row (and the frame) while debug is on.
void pcDebugFrame(float visionConf, float audioConf, const FusionResult &fusion) {
  unsigned long now = millis();
  debugFrame++;
  if (debugLastFrameMs != 0 && now > debugLastFrameMs) {
    uint32_t fps10 = 10000u / (now - debugLastFrameMs);
    debugFps10 = debugFps10 ? (debugFps10 * 7 + fps10 * 3) / 10 : fps10;   // light smoothing
  }
  debugLastFrameMs = now;
  if (!debugOn) return;

  char cam[8], aud[8], row[96];
  pctField(cam, sizeof(cam), visionConf);
  pctField(aud, sizeof(aud), audioConf);
  snprintf(row, sizeof(row), "%lu,%lu,%lu.%lu,%s,%s,%d,%s,%d",
           (unsigned long)debugFrame, now, (unsigned long)(debugFps10 / 10), (unsigned long)(debugFps10 % 10),
           cam, aud, (int)(fusion.score * 100.0f + 0.5f), kRuleNames[fusion.rule], fusion.detected ? 1 : 0);
  Serial.println(row);

#if PC_DEBUG_VIDEO
  char img[32];
  snprintf(img, sizeof(img), "IMG,%d,%d,%d", IMG_W, IMG_H, GRAY_BYTES);
  Serial.println(img);
  Serial.write(grayBuf, GRAY_BYTES);
#endif
}

#endif  // PC_DEBUG_H
