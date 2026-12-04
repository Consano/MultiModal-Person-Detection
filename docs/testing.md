# Accuracy and timing tests {#page_testing}

How to record labelled test runs and turn them into accuracy, timing and memory results.

## How it works

Every row in the PC debug log holds the raw camera confidence and the raw microphone
confidence, so a single recording can be scored three ways: camera only, microphone only and
the full fusion rule. The firmware does not need to be rebuilt to compare them.
`StreamFusion.py` adds the ground truth to each row from key presses, and
`tools/analyze_logs.py` scores the logs against the thresholds in `Fusion.h`.

## Recording

```
python MultiModal/StreamFusion.py
python MultiModal/StreamFusion.py --label none   # start already labelled
```

Keys (in the console, or in the video window when `PC_DEBUG_VIDEO` is 1):

| Key | Effect |
| :-- | :----- |
| `p` | a person is present from now on |
| `n` | no person present from now on |
| `u` | unlabelled: these rows are left out of the results (use while setting up) |
| `t` | start the next trial |

Each log, `stream_log_<time>.csv`, gets a matching `stream_log_<time>_status.txt` with the
board's status lines, including the `mem` figures used for the resource table.

## Recording a trial

Press `t`, start with `n` for a few seconds of an empty scene, press `p` as the person enters,
and `n` again once they have left. Include stretches with nobody there but with background
noise (talking, doors, music), as those are where false alarms come from.

## Recording audio

`python MultiModal/StreamFusion.py --audio` also saves the raw microphone audio, exactly as the
model receives it (after `AUDIO_GAIN`), as `<log>.wav` (16 kHz, 16-bit mono). The matching
`<log>_audio.csv` gives the label and trial for each block of samples, so the recording can be
cut into labelled clips for Edge Impulse or replayed through the model at other gains. The
script reports any gaps where the PC fell behind and audio was dropped.

## Scoring

```
python tools/analyze_logs.py <log folder> --out results
```

Rows within 0.5 s of a label change are skipped to allow for reaction time (`--guard`), and the
rest are grouped into 1 s windows (`--window`) before scoring. A window counts as a detection
when most of its frames are detections. The script writes `summary.md` (all the numbers in one
place, including the sentence for the poster), the CSV tables, and three figures:
`fig3_accuracy.png` (accuracy, precision and recall for each configuration), `fig4_trace.png` (one trial, picked automatically unless `--trace FILE:TRIAL`
is given) and `fig_roc.png`.

If `summary.md` warns that the recomputed fused result differs from the board's, `Fusion.h` has
changed since the logs were recorded. Score those logs with a copy of the old `Fusion.h`
(`--fusion`).

## Timing and memory

The timing columns in the log are in microseconds: camera capture, the person model's
`Invoke()`, the fusion, and the audio model's DSP and neural network stages (filled only on
frames where a new audio classification ran). The last two columns, `audio_rms` and
`audio_peak`, are the level of the audio window the model saw, after `AUDIO_GAIN` (the gain is
printed in the status file); they are for choosing the gain. `timing.csv` gives the mean, standard deviation,
95th percentile and maximum of each. Static RAM for the whole sketch is the "global variables"
figure printed by the Arduino IDE when it compiles.
