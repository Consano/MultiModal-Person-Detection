// PersonModel.h - TensorFlow Lite Micro person classifier on the camera frame.
//
// The model runs on the TFLM copy inside the Edge Impulse library, which has to be patched
// first: run tools/patch_ei_library.py after every re-export from Edge Impulse.
//
// The model is the TensorFlow Lite Micro person detection example: a 96x96 grayscale, int8
// network with two outputs, "no person" and "person".
#ifndef PERSON_MODEL_H
#define PERSON_MODEL_H

// The Edge Impulse export compiles out every kernel its own audio model does not use. This check
// stops the build if the kernels the person model needs are still disabled.

#if EI_TFLITE_DISABLE_CONV_2D_IN_I8 || EI_TFLITE_DISABLE_CONV_2D_OUT_I8 || \
    EI_TFLITE_DISABLE_DEPTHWISE_CONV_2D_IN_I8 || EI_TFLITE_DISABLE_DEPTHWISE_CONV_2D_OUT_I8 || \
    EI_TFLITE_DISABLE_AVERAGE_POOL_2D_IN_I8 || EI_TFLITE_DISABLE_AVERAGE_POOL_2D_OUT_I8 || \
    EI_TFLITE_DISABLE_SOFTMAX_IN_I8 || EI_TFLITE_DISABLE_SOFTMAX_OUT_I8
#error "Edge Impulse library is not patched for the person model: run tools/patch_ei_library.py"
#endif

#include "edge-impulse-sdk/tensorflow/lite/micro/micro_interpreter.h"
#include "edge-impulse-sdk/tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "edge-impulse-sdk/tensorflow/lite/schema/schema_generated.h"
#include "person_detect_model_data.h"

#ifndef TFLITE_SCHEMA_VERSION
#define TFLITE_SCHEMA_VERSION 3                  // flatbuffer schema version used by current TFLite models
#endif

constexpr int kModelSide = 96;                   // model input: 96x96 grayscale, int8
constexpr int kTensorArenaSize = 100 * 1024;     // measured: 82,740 bytes used
constexpr int kPersonIndex = 1;                  // model outputs: [0] no person, [1] person

// Working memory for the model's tensors. A fixed array keeps the model off the heap.
static uint8_t tensorArena[kTensorArenaSize] __attribute__((aligned(16)));
static tflite::MicroInterpreter *interpreter = nullptr;
static TfLiteTensor *modelInput = nullptr;
static bool personModelOk = false;
static uint32_t personInvokeUs = 0;              // time of the last Invoke(), for PC debug

// Load the model. Returns false if it does not fit the arena or is not the expected model.
bool personModelBegin() {
  const tflite::Model *model = tflite::GetModel(g_person_detect_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) return false;

  // Only the five operations the model uses are registered, which keeps the code size down.
  // A new model with other operations needs them added here (and the count raised).
  static tflite::MicroMutableOpResolver<5> resolver;
  resolver.AddAveragePool2D();
  resolver.AddConv2D();
  resolver.AddDepthwiseConv2D();
  resolver.AddReshape();
  resolver.AddSoftmax();

  static tflite::MicroInterpreter staticInterpreter(model, resolver, tensorArena, kTensorArenaSize);
  interpreter = &staticInterpreter;
  if (interpreter->AllocateTensors(true) != kTfLiteOk) return false;

  // Check that the loaded model has the expected input (1 x 96 x 96 x 1, int8) and output type.
  modelInput = interpreter->input(0);
  if (modelInput->type != kTfLiteInt8 || modelInput->dims->size != 4 ||
      modelInput->dims->data[1] != kModelSide || modelInput->dims->data[2] != kModelSide ||
      modelInput->dims->data[3] != 1 || interpreter->output(0)->type != kTfLiteInt8) return false;
  personModelOk = true;
  return true;
}

// Centre-crop the largest square from the frame, scale it to 96x96 with a 2x2 box average,
// and shift to the int8 range.
static void fillModelInput(const uint8_t *gray) {
  const int side = (IMG_W < IMG_H) ? IMG_W : IMG_H;
  const int x0 = (IMG_W - side) / 2, y0 = (IMG_H - side) / 2;
  const int step = (side * 256) / kModelSide;    // source pixels per output pixel, 8.8 fixed point
  for (int y = 0; y < kModelSide; y++) {
    int sy = y0 + ((y * step + step / 2) >> 8);
    if (sy > IMG_H - 2) sy = IMG_H - 2;
    for (int x = 0; x < kModelSide; x++) {
      int sx = x0 + ((x * step + step / 2) >> 8);
      if (sx > IMG_W - 2) sx = IMG_W - 2;
      const uint8_t *p = gray + sy * IMG_W + sx;
      int v = (p[0] + p[1] + p[IMG_W] + p[IMG_W + 1]) >> 2;   // mean of the 2x2 block
      modelInput->data.int8[y * kModelSide + x] = (int8_t)(v - 128);
    }
  }
}

// Bytes of the tensor arena the model actually uses (0 if it failed to load).
size_t personArenaUsed() {
  return personModelOk ? interpreter->arena_used_bytes() : 0;
}

// Run the model on a grayscale frame. Returns the person confidence 0..1, or -1 on failure.
float personModelRun(const uint8_t *gray) {
  if (!personModelOk) return -1.0f;
  fillModelInput(gray);
  uint32_t start = micros();                     // times Invoke() only, not the input scaling
  TfLiteStatus status = interpreter->Invoke();
  personInvokeUs = micros() - start;
  if (status != kTfLiteOk) return -1.0f;
  int p = interpreter->output(0)->data.int8[kPersonIndex] + 128;   // -128..127 -> 0..255
  return (p * 100 / 255) / 100.0f;                                  // rounded down to whole percent
}

#endif  // PERSON_MODEL_H
