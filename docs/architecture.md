# Architecture {#page_architecture}

How the pieces fit together. Start here before reading the code.

## Overview

Everything runs on the Portenta H7's M7 core:

1. **Camera:** the OV2640 delivers frames over DCMI (+ DMA). The grayscale frame is fed to a
   TensorFlow Lite Micro person classifier (`person_detect_model_data.cpp`), which outputs a
   "person" confidence.
2. **Microphone:** a high-priority thread drains the INMP441 (I2S) into a ring buffer.
   Every `AUDIO_HOP_MS` the latest 1 s window is classified by the Edge Impulse footstep model
   (`AudioModel.h`), which outputs a "Footsteps" confidence.
3. **Fusion:** `fuseDetections()` in `Fusion.h` combines the two confidences into one
   person / no-person decision (see @ref fusion_tuning).
4. **PC link:** the board streams frames, scores and the decision over USB serial;
   `StreamFusion.py` displays them and sends commands back.

Both models share one copy of TensorFlow Lite Micro (the one inside the Edge Impulse
library), which is why the library has to be patched (see @ref page_setup).

## Source files

| File | Role |
| :--- | :--- |
| `MultiModal/MultiModal.ino` | Main sketch: camera capture, person model, main loop, serial protocol |
| `MultiModal/AudioModel.h` | Microphone capture thread + Edge Impulse audio classifier |
| `MultiModal/Fusion.h` | Fusion rules and tuning thresholds (board-independent, testable on a PC) |
| `MultiModal/StreamFusion.py` | PC viewer for the fused system |
| `MicTest/` | Microphone-only test sketch and recorder (earlier stage) |
| `tools/analyze_logs.py` | Scores labelled logs and makes the result figures (see @ref page_testing) |
| `tools/patch_ei_library.py` | Re-enables the int8 kernels the person model needs |

## Serial protocol

<!-- TODO: document the FRMX header layout, payload order (frame, scores, audio),
     and the ASCII commands the PC can send. -->
