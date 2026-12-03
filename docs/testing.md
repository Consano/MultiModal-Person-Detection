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
python MultiModal/StreamFusion.py --scenario walk_in_view --label none   # start already labelled
```

Keys (in the console, or in the video window when `PC_DEBUG_VIDEO` is 1):

| Key | Effect |
| :-- | :----- |
| `p` | a person is present from now on |
| `n` | no person present from now on |
| `u` | unlabelled: these rows are left out of the results (use while setting up) |
| `t` | start the next trial |
| `1`-`6` | choose the scenario (list at the top of `StreamFusion.py`) |

Each log, `stream_log_<time>.csv`, gets a matching `stream_log_<time>_status.txt` with the
board's status lines, including the `mem` figures used for the resource table.

## Test plan

| # | Scenario | Ground truth | What it tests |
| :- | :------- | :----------- | :------------ |
| 1 | `walk_in_view` | person | baseline, both sensors should detect |
| 2 | `walk_in_view_dark` | person | the camera is weak, so the microphone has to carry the decision |
| 3 | `walk_out_of_view` | person | microphone-only detection |
| 4 | `stand_in_view` | person | camera-only detection (no footsteps) |
| 5 | `empty_quiet` | none | baseline false-alarm rate |
| 6 | `empty_noise` | none | microphone false alarms and whether the fusion filters them out |

For each trial: press the scenario number, press `t`, start with `n` for a few seconds of an
empty scene, press `p` as the person enters, and `n` again once they have left. Aim for about
ten trials of around 30 s per scenario, and vary shoes and floor type where possible.

## Scoring

```
python tools/analyze_logs.py <log folder> --out results
```

Rows within 0.5 s of a label change are skipped to allow for reaction time (`--guard`), and the
rest are grouped into 1 s windows (`--window`) before scoring. A window counts as a detection
when most of its frames are detections. The script writes `summary.md` (all the numbers in one
place, including the sentence for the poster), the CSV tables, and three figures:
`fig3_accuracy.png`, `fig4_trace.png` (one trial, picked automatically unless `--trace FILE:TRIAL`
is given) and `fig_roc.png`.

If `summary.md` warns that the recomputed fused result differs from the board's, `Fusion.h` has
changed since the logs were recorded. Score those logs with a copy of the old `Fusion.h`
(`--fusion`).

## Timing and memory

The timing columns in the log are in microseconds: camera capture, the person model's
`Invoke()`, the fusion, and the audio model's DSP and neural network stages (filled only on
frames where a new audio classification ran). `timing.csv` gives the mean, standard deviation,
95th percentile and maximum of each. Static RAM for the whole sketch is the "global variables"
figure printed by the Arduino IDE when it compiles.
