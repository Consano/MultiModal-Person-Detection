// Fusion.h - turns the two model outputs (camera person score, microphone footstep score)
// into one person / no-person decision. Plain C++ with no board dependencies, so it can
// also be compiled and tested on a PC.
#ifndef FUSION_H
#define FUSION_H

#include <stdint.h>

// ===================== Fusion tuning (all confidences are 0.0 .. 1.0) =====================
// A person is reported when ANY of these three rules is true:
//   1. the camera alone is confident:      vision >= FUSION_VISION_SOLO
//   2. the microphone alone is confident:  audio  >= FUSION_AUDIO_SOLO
//   3. both agree moderately:  (vision * FUSION_VISION_WEIGHT + audio * FUSION_AUDIO_WEIGHT)
//                              / (sum of weights)  >=  FUSION_COMBINED_MIN
// Lower a value = more sensitive (more detections, more false alarms).
// To take one sensor's solo rule out of the decision, set its SOLO value above 1.0.
// To take the combined rule out, set FUSION_COMBINED_MIN above 1.0.
#define FUSION_VISION_SOLO    0.70f   // camera score that is enough on its own
#define FUSION_AUDIO_SOLO     0.85f   // footstep score that is enough on its own
#define FUSION_VISION_WEIGHT  0.60f   // how much the camera counts in the combined score
#define FUSION_AUDIO_WEIGHT   0.40f   // how much the microphone counts in the combined score
#define FUSION_COMBINED_MIN   0.50f   // combined score needed when neither is confident alone
// ==========================================================================================

// Which rule produced the decision (sent to the PC so tuning can see why it fired).
enum FusionRule : uint8_t {
  FUSION_RULE_NONE = 0,      // no person
  FUSION_RULE_VISION = 1,    // camera alone
  FUSION_RULE_AUDIO = 2,     // microphone alone
  FUSION_RULE_COMBINED = 3   // weighted combination of both
};

struct FusionResult {
  bool detected;   // the decision
  uint8_t rule;    // FusionRule that fired
  float score;     // combined score 0..1 (the single score if only one model has a result)
};

// Full result. Pass a negative confidence for a model that has no current result (not
// running, failed, or its last result is too old); that model is then left out.
static inline FusionResult fuseDetections(float visionConf, float audioConf) {
  const bool haveVision = visionConf >= 0.0f;
  const bool haveAudio = audioConf >= 0.0f;
  FusionResult r = {false, FUSION_RULE_NONE, 0.0f};

  if (haveVision && haveAudio) {
    r.score = (visionConf * FUSION_VISION_WEIGHT + audioConf * FUSION_AUDIO_WEIGHT) /
              (FUSION_VISION_WEIGHT + FUSION_AUDIO_WEIGHT);
  } else if (haveVision) {
    r.score = visionConf;
  } else if (haveAudio) {
    r.score = audioConf;
  }

  if (haveVision && visionConf >= FUSION_VISION_SOLO) {
    r.detected = true; r.rule = FUSION_RULE_VISION;
  } else if (haveAudio && audioConf >= FUSION_AUDIO_SOLO) {
    r.detected = true; r.rule = FUSION_RULE_AUDIO;
  } else if (haveVision && haveAudio && r.score >= FUSION_COMBINED_MIN) {
    r.detected = true; r.rule = FUSION_RULE_COMBINED;
  }
  return r;
}

// The decision on its own: true = the system has detected a person.
//   visionConf  camera model "person" confidence, 0..1 (negative = no result)
//   audioConf   audio model "footsteps" confidence, 0..1 (negative = no result)
static inline bool personDetected(float visionConf, float audioConf) {
  return fuseDetections(visionConf, audioConf).detected;
}

#endif  // FUSION_H
