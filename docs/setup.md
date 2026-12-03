# Setup and build {#page_setup}

How to get from a fresh clone to a running board.

## Requirements

- Arduino IDE (or arduino-cli) with the **Arduino Mbed OS Portenta Boards** core
- Library: **Arduino_AdvancedAnalog** (I2S microphone capture)
- The Edge Impulse audio library, `MultiModal-Person-Detection_inferencing` (included in this repo)
- Python 3 with `pyserial`, `opencv-python` and `numpy` for the PC viewer scripts, plus
  `pandas` and `matplotlib` for `tools/analyze_logs.py`

<!-- TODO: exact versions that are known to work (board core, AdvancedAnalog, Python packages). -->

## 1. Install the Edge Impulse library

Copy `MultiModal-Person-Detection_inferencing/` into your Arduino `libraries` folder
(on Windows: `Documents\Arduino\libraries\`).

## 2. Patch the library (required)

The Edge Impulse export compiles out the int8 kernels its own audio model does not use, but
the camera person model needs int8 Conv2D, DepthwiseConv2D, AveragePool2D and Softmax.
`tools/patch_ei_library.py` re-enables exactly those:

```
python tools/patch_ei_library.py                     # patches the installed Arduino library
python tools/patch_ei_library.py <path to library>   # patches a specific copy
python tools/patch_ei_library.py --undo [<path>]     # restores the original lines
```

**Run it again every time the library is re-exported from Edge Impulse.** If you forget,
`MultiModal.ino` stops the build with an error that points back here.

## 3. Wire the hardware

See the pinout tables on the @ref index "main page" (INMP441 microphone over I2S, OV2640 camera over DCMI + I2C).

## 4. Build and upload

Open `MultiModal/MultiModal.ino`, select the Portenta H7 (M7 core) and upload.
The configuration block at the top of the sketch turns features on and off; the fusion
thresholds are in `Fusion.h`.

<!-- TODO: board menu settings (flash split, etc.) if they matter. -->

## 5. Run the PC viewer

```
python MultiModal/StreamFusion.py
```

Set `SERIAL_PORT` at the top of the script to your board's COM port.
Keys in the video window: `q` quit, `s` save snapshot. The labelling keys for accuracy tests
are described in @ref page_testing.
