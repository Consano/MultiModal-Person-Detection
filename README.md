# MultiModal Person Detection

This project aims to improve the accuracy of person detection on a low-power embedded device by combining two sensors. An Arduino Portenta H7 Lite runs a camera-based person classifier and a microphone-based footstep classifier at the same time, and fuses their confidences into a single person / no-person decision on the board. The primary reason for this is that each sensor can fail in different conditions: the camera cannot see in the dark or around obstructions, and the microphone cannot detect a person who is standing still. Combining both aims to reduce the missed detections of a single-sensor system.

The board runs on its own and reports the result on the onboard LED. A PC can optionally connect over USB to log every frame as a CSV file, view the camera stream, and record labelled test sessions. These logs are then scored to compare the camera, the microphone, and the fused system.

## Poster
<img width="1397" height="1045" alt="image" src="https://github.com/user-attachments/assets/6327b1fa-647a-4cb6-9c98-84fa5ad1b3f1" />

[Download the full-resolution PDF](MultiModal_Person_Detection_Poster-1.pdf)


## Function

All processing runs on the M7 core of the Portenta H7. Each pass of the main loop performs the following steps:

1. **Camera:** the OV2640 delivers a 160x120 frame over the Digital Camera Interface (DCMI) using DMA. The frame is converted to grayscale, and the next frame is captured in the background while the current one is processed.
2. **Person model:** the centre of the frame is scaled to 96x96 and passed to a TensorFlow Lite Micro person detection model, which returns a person confidence from 0 to 1.
3. **Audio model:** a separate high-priority thread records the INMP441 microphone into a ring buffer. Every 500 ms, the most recent 1 s of audio is classified by an Edge Impulse model, which returns a footstep confidence from 0 to 1.
4. **Fusion:** the two confidences are combined by the rules in `Fusion.h` (see [Fusion Rules](#fusion-rules)). This produces the final decision, the rule that triggered it, and a combined score.
5. **Output:** the blue LED is on while a person is detected. A line is also printed over USB serial whenever the result changes.

Both models share the TensorFlow Lite Micro runtime inside the Edge Impulse library. This is the reason the library has to be patched after installation (see [Installation](#installation)).

## Repository Structure

| Path | Contents |
| :--- | :------- |
| `MultiModal/` | The main Arduino sketch and the PC debug tool |
| `MultiModal/MultiModal.ino` | Configuration, `setup()` and `loop()` |
| `MultiModal/Camera.h` | OV2640 setup and frame capture (DCMI + DMA, CPU polling as a fallback) |
| `MultiModal/OV2640Tables.h` | Sensor register tables from the ST OV2640 driver |
| `MultiModal/PersonModel.h` | TensorFlow Lite Micro person classifier |
| `MultiModal/AudioModel.h` | Microphone capture and the Edge Impulse footstep classifier |
| `MultiModal/Fusion.h` | Fusion rules and tuning thresholds |
| `MultiModal/PCDebug.h` | Optional CSV and video stream to a PC |
| `MultiModal/StreamFusion.py` | PC debug tool: logs the CSV stream, labels test sessions, and shows the video |
| `MultiModal/person_detect_model_data.*` | The person detection model as a C array |
| `MultiModal-Person-Detection_inferencing/` | Edge Impulse export of the footstep model (Arduino library) |
| `tools/patch_ei_library.py` | Re-enables the kernels the person model needs in the Edge Impulse library |
| `tools/analyze_logs.py` | Scores labelled logs and produces the result tables and figures |
| `docs/` | Additional notes: setup, architecture, and the accuracy test procedure (`testing.md`) |
| `MicTest/` | Earlier microphone-only test sketch, not required for the main sketch |

## Hardware

- Arduino Portenta H7 Lite
- Arduino Portenta Breakout board
- OV2640 camera module (18-pin)
- INMP441 I2S microphone module
- USB-C cable for power, programming and the optional PC connection

## Pinout Configuration

### 1. INMP441 Microphone Wiring (I2S Cluster)

| INMP441 Pin | Breakout I2S Pin | STM32H7 Pin | Description & Notes                       |
| :---------- | :--------------- | :---------- | :---------------------------------------- |
| VDD         | 3V3              | N/A         | 3.3 V                                     |
| GND         | GND              | N/A         | GND                                       |
| L/R         | GND              | N/A         | GND or 3.3V (L or R channel respectively) |
| MS (WS)     | WS               | PB_9        | I2S Word Select                           |
| SCK         | CK               | PD_3        | I2S Continuous Serial Clock               |
| SD          | SDI              | PI_2        | I2S Serial Data In                        |

### 2. OV2640 18-Pin Camera Wiring (CAMERA & I2C Clusters)

| OV2640 Pin | Breakout Cluster | Breakout Pin | STM32H7 Pin | Function & Notes                           |
| :--------- | :--------------- | :----------- | :---------- | :----------------------------------------- |
| 3.3        | I2C3 Cluster     | 3V3          | N/A         | 3.3 V                                      |
| GND        | CAMERA (Pin 1)   | GND          | N/A         | GND                                        |
| SDA        | I2C3 Cluster     | SDA          | PH_8        | I2C3 Data (Camera register configuration)  |
| SCL        | I2C3 Cluster     | SCL          | PH_7        | I2C3 Clock (Camera register configuration) |
| HREF       | CAMERA (Pin 2)   | HS           | PA_4        | DCMI Horizontal Sync                       |
| PCLK       | CAMERA (Pin 3)   | CKN          | PA_6        | DCMI Pixel Clock                           |
| VSNC       | CAMERA (Pin 4)   | CKP          | PI_5        | DCMI Vertical Sync                         |
| D0         | CAMERA (Pin 11)  | D0N          | PH_9        | DCMI Data 0                                |
| D1         | CAMERA (Pin 12)  | D0P          | PH_10       | DCMI Data 1                                |
| D2         | CAMERA (Pin 9)   | D1N          | PH_11       | DCMI Data 2                                |
| D3         | CAMERA (Pin 10)  | D1P          | PH_12       | DCMI Data 3                                |
| D4         | CAMERA (Pin 7)   | D2N          | PH_14       | DCMI Data 4                                |
| D5         | CAMERA (Pin 8)   | D2P          | PI_4        | DCMI Data 5                                |
| D6         | CAMERA (Pin 5)   | D3N          | PI_6        | DCMI Data 6                                |
| D7         | CAMERA (Pin 6)   | D3P          | PI_7        | DCMI Data 7                                |
| PWDN       | Any GND Header   | GND          | N/A         | GND (Keeps camera awake)                   |
| RST        | Any 3V3 Header   | 3V3          | N/A         | 3V3 (Keeps camera active)                  |
| NC         | Disconnected     | None         | N/A         | Not Connected                              |

## Installation

The steps below cover a fresh setup on Windows with the Arduino IDE 2. The same steps apply on macOS and Linux, with the library folder in the location the Arduino IDE uses on that system.

### 1. Arduino IDE and Board Package

1. Install the [Arduino IDE](https://www.arduino.cc/en/software) (version 2.x).
2. Open **Tools > Board > Boards Manager**, search for **Arduino Mbed OS Portenta Boards** and install it.
3. Connect the Portenta over USB and select **Tools > Board > Arduino Mbed OS Portenta Boards > Arduino Portenta H7**.
4. Select **Tools > Target core > Main Core** (the M7 core) and the board's port under **Tools > Port**.

### 2. Arduino Libraries

Open **Tools > Manage Libraries** and install **Arduino_AdvancedAnalog**, which provides the I2S driver for the microphone. The camera and the person model do not need any other libraries, as the DCMI driver comes with the board package and TensorFlow Lite Micro is part of the Edge Impulse library.

### 3. Edge Impulse Library

1. Copy the `MultiModal-Person-Detection_inferencing` folder from this repository into the Arduino libraries folder. On Windows this is `Documents\Arduino\libraries\` by default.
2. Patch the library from the repository root:

   ```
   python tools/patch_ei_library.py
   ```

   The Edge Impulse export compiles out every TensorFlow Lite Micro kernel that its own audio model does not use. The person model uses four of these kernels that the script must enable (int8 Conv2D, DepthwiseConv2D, AveragePool2D, and Softmax). The script only changes these lines, and running it again on a patched library has no further effect.

   If the Documents folder is redirected (e.g., by OneDrive), pass the library path instead:

   ```
   python tools/patch_ei_library.py "C:\Users\<name>\OneDrive\Documents\Arduino\libraries\MultiModal-Person-Detection_inferencing"
   ```

**The patch has to be run again every time the library is re-exported from Edge Impulse.** If it is forgotten, the sketch stops the build with an error that points back to the script. `python tools/patch_ei_library.py --undo` restores the original library.

### 4. Build and Upload

1. Open `MultiModal/MultiModal.ino` in the Arduino IDE. All other files in the folder open as tabs.
2. Check the configuration block at the top of the sketch (see [Configuration](#configuration)). The defaults are the tested settings.
3. Click **Upload**. The first build can take several minutes, as the Edge Impulse library is large.

### 5. Python Tools (Optional)

The PC tools need Python 3.8 or newer:

```
pip install pyserial
pip install opencv-python numpy
pip install pandas matplotlib
```

The first line is needed for `StreamFusion.py`, the second only for its video window, and the third for `tools/analyze_logs.py`. Before running `StreamFusion.py`, set `SERIAL_PORT` at the top of the script to the board's port (the same port shown under **Tools > Port** in the Arduino IDE), or pass it with `--port`.

## Usage

### Standalone

After upload, the board starts detecting immediately and does not need a PC. The blue LED is on while a person is detected. When a serial monitor is connected, the board also prints `Person detected` or `No person` each time the result changes.

### PC Debug Output

The debug output is inactive during normal use and is started by a command over USB serial:

| Command | Effect |
| :------ | :----- |
| `d` | Start the debug output |
| `x` | Stop the debug output and return to normal use |

The board keeps detecting in both modes. The debug output also stops by itself when the PC closes the port. Once started, the board sends status lines beginning with `#`, followed by a CSV header and one row per frame:

```
# camera: ok
# person model: ok
# audio model: ok
# video: off, 160x120
# mem camera raw buffer: 38400
...
frame,time_ms,fps,camera,audio,fused,rule,person,capture_us,person_us,fusion_us,audio_dsp_us,audio_nn_us
```

The `# mem` lines give the size of each main memory block in bytes (camera buffers, the person model's tensor arena, the audio buffers, and the peak heap use when Mbed heap statistics are enabled).

| Column | Meaning |
| :----- | :------ |
| `frame` | Frame number since power-on |
| `time_ms` | Board time in milliseconds since power-on |
| `fps` | Frames per second, smoothed |
| `camera` | Person model confidence, 0 to 100 (empty when the model has no result) |
| `audio` | Footstep model confidence, 0 to 100 (empty when there is no recent result) |
| `fused` | Combined confidence, 0 to 100 |
| `rule` | Fusion rule that decided the result: `none`, `camera`, `microphone`, or `both` |
| `person` | Final result: `1` = person detected, `0` = no person |
| `capture_us` | Time to capture and convert the camera frame, in microseconds |
| `person_us` | Person model inference time, in microseconds |
| `fusion_us` | Fusion decision time, in microseconds |
| `audio_dsp_us`, `audio_nn_us` | Audio feature extraction and network time, in microseconds (only filled on rows where a new audio classification ran) |

The debug output can be read with the Arduino Serial Monitor by sending `d`. However, the primary method to collect data is `StreamFusion.py`:

```
python MultiModal/StreamFusion.py
```

The script starts the debug output, saves every row to `MultiModal/logs/stream_log_<date>_<time>.csv`, and shows a live one-line summary. The status lines are saved alongside in `stream_log_<date>_<time>_status.txt`. Each row in the log also carries the ground-truth label, scenario, and trial number set with the keys described in [Accuracy Testing](#accuracy-testing). The script is stopped with Ctrl+C and sends `x` to the board on exit. Only one program can have the serial port open at a time, so the Arduino Serial Monitor has to be closed first.

### Video Stream

The camera stream is enabled at compile time rather than at runtime, as each frame adds 19,200 bytes (160x120) to the serial traffic. Set `PC_DEBUG_VIDEO` to `1` in `MultiModal.ino` and upload again. `StreamFusion.py` then opens a window with the frame and the current result drawn on top. In this window, `s` saves a snapshot to the logs folder and `q` ends the session. The video stream may lower the frame rate, as the board waits for each frame to be sent over USB.

## Accuracy Testing

Every log row holds the raw camera and microphone confidences, so a single recording can be scored three ways: camera only, microphone only, and the full fusion rule. This allows the three configurations to be compared on the same test sessions without rebuilding the firmware.

While `StreamFusion.py` runs, the ground truth is set with key presses (in the console, or in the video window when video is enabled):

| Key | Effect |
| :-- | :----- |
| `p` | A person is present from now on |
| `n` | No person is present from now on |
| `u` | Unlabelled: these rows are left out of the results (e.g., while setting up) |
| `t` | Start the next trial |
| `1`-`6` | Choose the test scenario (listed in `SCENARIOS` at the top of `StreamFusion.py`) |

A session can also start already labelled, e.g., `python MultiModal/StreamFusion.py --scenario walk_in_view --label none`. The labelled logs are then scored with:

```
python tools/analyze_logs.py MultiModal/logs --out results
```

The script reads the thresholds from `Fusion.h`, so the results always match the firmware. It writes `summary.md` with all of the results in one place, CSV tables of the accuracy, precision, recall, false alarms per minute, detection delay, per-stage timing, and memory use, and three figures: accuracy per scenario, a confidence trace for one trial, and ROC curves. The full test plan and the scoring method are described in [docs/testing.md](docs/testing.md).

## Configuration

The settings are in the configuration block at the top of `MultiModal.ino`:

| Setting | Default | Description |
| :------ | :------ | :---------- |
| `STREAM_320X240` | `0` | Camera resolution: `0` = 160x120, `1` = 320x240 |
| `CAM_CLKRC` | `0x80` | Sensor clock divider (the `0x80` bit doubles the clock) |
| `CAM_DVP_DIV` | `0x08` | Pixel clock divider (sensor register 0xD3) |
| `ENABLE_AUDIO` | `1` | `1` = run the footstep model, `0` = camera only |
| `AUDIO_TARGET_LABEL` | `"Footsteps"` | Edge Impulse class name that indicates a person |
| `AUDIO_GAIN` | `50` | Digital gain applied to the raw microphone samples |
| `AUDIO_HOP_MS` | `500` | Interval between audio classifications |
| `AUDIO_STALE_MS` | `2000` | Age after which an audio result is ignored |
| `DETECT_LED` | `LEDB` | LED that shows the result |
| `PC_DEBUG_VIDEO` | `0` | `1` = the debug output also sends every camera frame |

### Fusion Rules

The fusion is defined in `Fusion.h`. A person is reported when any one of three rules is true:

| Rule | Condition | Default |
| :--- | :-------- | :------ |
| `camera` | Camera confidence alone is at or above `FUSION_VISION_SOLO` | 0.70 |
| `microphone` | Footstep confidence alone is at or above `FUSION_AUDIO_SOLO` | 0.85 |
| `both` | Weighted average of both confidences is at or above `FUSION_COMBINED_MIN` | 0.50 |

The weighted average uses `FUSION_VISION_WEIGHT` (0.60) and `FUSION_AUDIO_WEIGHT` (0.40). This allows two moderate confidences to confirm each other when neither sensor is confident on its own. Lowering a threshold makes the system more sensitive, at the cost of more false detections. A rule can be disabled by setting its threshold above 1.0. A model that has no current result (failed to start, or an audio result older than `AUDIO_STALE_MS`) is left out of the decision, so the system continues to work with a single sensor.

## Troubleshooting

| Symptom | Likely cause and fix |
| :------ | :------------------- |
| Build error `Edge Impulse library is not patched for the person model` | The patch has not been applied to the installed library. Run `tools/patch_ei_library.py` (see [Edge Impulse Library](#3-edge-impulse-library)). |
| Build error `The installed Edge Impulse library is not an audio (microphone) model` | A different Edge Impulse export is installed under the same name. Replace it with the folder from this repository. |
| `# camera: NOT FOUND` | The sensor did not answer over SCCB. Check SDA (PH_8), SCL (PH_7), 3.3 V, PWDN to GND, and RST to 3.3 V. |
| `# audio model: off or FAILED` | `ENABLE_AUDIO` is `0`, `AUDIO_TARGET_LABEL` does not match a class name in the Edge Impulse model, or the I2S wiring is wrong. |
| Frame rate drops to a few frames per second | DMA capture failed twice in a row and the camera switched to CPU polling with a slower clock. Reset the board to retry DMA. |
| Red LED blinking | Mbed OS has stopped with a fatal error, most often from running out of memory. Revert recent changes to buffer sizes or resolution. |
| `StreamFusion.py` cannot open the port | The Arduino Serial Monitor (or another program) still has the port open, or `SERIAL_PORT` is wrong. |
| `analyze_logs.py` reports `None of the logs have labels` | The logs were recorded before labelling was added, or no `p` / `n` key was pressed during the session. |
| `summary.md` warns that the recomputed fused result differs from the board's | `Fusion.h` has changed since the logs were recorded. Score those logs with a copy of the old file using `--fusion`. |

## Edge Impulse

### 1. Dataset Sources

| Dataset Source    | Target Class | Scale / Format            |
| :---------------- | :----------- | :------------------------ |
| Axon Footstep     | footstep     | 50 hours annotated audio  |
| ESC-50            | Both classes | 2,000 5-second clips      |
| DCASE (Domestic)  | non-footstep | Domestic background audio |
| DREGON            | non-footstep | Mechanical ego-noise      |
| FSD50K & AudioSet | Both classes | 51k to 2M+ audio clips    |

### 2. Edge Impulse Configuration Parameters

| Pipeline Stage     | Parameter          | Value            |
| :----------------- | :----------------- | :--------------- |
| Time-Series Window | Window Size        | 1000 ms          |
| Time-Series Window | Window Increase    | 500 ms           |
| Time-Series Window | Sampling Frequency | 16000 Hz         |
| Audio MFE Block    | Frame Length       | 0.02 s (20 ms)   |
| Audio MFE Block    | Frame Stride       | 0.01 s (10 ms)   |
| Audio MFE Block    | Filter Number      | 32               |
| Audio MFE Block    | FFT Length         | 256 or 512       |
| Neural Network     | Architecture       | 1D CNN           |
| Neural Network     | Training Cycles    | 50 to 100 epochs |
| Neural Network     | Learning Rate      | 0.005            |
| Neural Network     | Batch Size         | 32 or 64         |
| Deployment         | Model Optimization | int8 Quantized   |

## System Diagram

```mermaid
flowchart LR
subgraph MCU["Portenta H7 (STM32H747)"]
    direction TB
        subgraph I2C1
            M_SCCB["Wire1 (I2C) master"]
        end
        subgraph DCMI["Digital Camera Interface"]
            M_SYNC["DCMI HSYNC: HS<br/>DCMI VSYNC: CKP"]
            M_DAT["DCMI data: D0P,D0N...D3P,D3N"]
            M_CLK["DCMI PIXCLK: CKN"]
        end
    subgraph I2S
        I2S_WS["WS (Word Select)"]
        I2S_SDI["SDI (Serial Data Input)"]
        I2S_CK["CK (Serial Clock)"]
    end
    M_USB["USB serial"]
  end
subgraph OV2640["OV2640 camera"]
    C_SCCB["SDA / SCL"]
    C_DAT["D0-D7"]
    C_CLK["PCLK"]
    C_SYNC["HREF / VSYNC"]
  end
  subgraph PC["PC (Python scripts)"]
    P_COM["COM port"]
  end
  subgraph INMP441["INMP441 Mic"]
    SCK["SCK (Serial Clock)"]
    WS["WS (Word Select)"]
    SD["SD (Serial Data)"]
  end
  M_SCCB -->|"SCCB (commands), write config"| C_SCCB
  C_SCCB --> |"read chip ID" |M_SCCB
  C_DAT -->|"8-bit YUV422 pixel bytes"| M_DAT
  C_CLK -->|"pixel clock"| M_CLK
  C_SYNC -->|"line and frame sync"| M_SYNC
  M_USB -->|"result lines, or CSV debug rows (+ optional frames)"| P_COM
  P_COM -->|"d / x debug commands"| M_USB
  I2S_CK -->|"Clock Signal"| SCK
  I2S_WS -->|"L/R channel selection (Low for L)"| WS
  SD -->|"Serial Data"| I2S_SDI
```
## Known Limitations

- The person model is the generic TensorFlow Lite Micro person detection example at a 96x96 input. This low resolution may limit its accuracy for people far from the camera.
- The fusion thresholds are starting values. The ROC curves and per-scenario results from `analyze_logs.py` are intended to support tuning them against recorded test sessions.
- The audio model only recognises footsteps, so a person who is standing still can only be detected by the camera.
