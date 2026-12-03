"""Score labelled StreamFusion.py logs and make the poster figures.

Each log row holds the raw camera and microphone confidences, so one recording is scored three
ways: camera only (camera >= FUSION_VISION_SOLO), microphone only (audio >= FUSION_AUDIO_SOLO)
and the full fusion rule. The thresholds are read from MultiModal/Fusion.h, so the results
always match the firmware.

Rows are grouped into short time windows (default 1 s) before scoring, as neighbouring camera
frames are nearly identical and counting every frame would overstate the sample size. Rows
just after a label key press are skipped (default 0.5 s) to allow for reaction time.

Usage:
    python tools/analyze_logs.py <log.csv or folder> [...] [--out results]
    python tools/analyze_logs.py logs/ --trace logs/stream_log_20261204_101500.csv:3

Outputs (in --out):
    summary.md               the numbers for the poster, in one place
    metrics_overall.csv      accuracy / precision / recall / F1 / false alarms per configuration
    metrics_by_scenario.csv  the same, per scenario
    latency.csv              time from a person appearing to the first detection
    timing.csv               per-stage timing on the board (Table 1)
    memory.csv               memory figures reported by the board (Table 1)
    fig3_accuracy.png        accuracy per scenario and configuration
    fig4_trace.png           confidences over time for one trial, with thresholds
    fig_roc.png              ROC curves for camera, microphone and fused scores

Needs: pandas, numpy, matplotlib.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

# Colors: one per configuration, in this fixed order (checked for colour-blind separation).
CONFIGS = ["camera", "audio", "fused"]
NAMES = {"camera": "Camera only", "audio": "Microphone only", "fused": "Fused"}
COLORS = {"camera": "#3A6FC4", "audio": "#C07F00", "fused": "#1F7A45"}
INK, MUTED, GRID = "#3D3D3D", "#5D5D5D", "#E4E3DE"
TIMING_COLS = ["capture_us", "person_us", "fusion_us", "audio_dsp_us", "audio_nn_us"]

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FUSION_H = os.path.join(HERE, "..", "MultiModal", "Fusion.h")


# ------------------------------------------------------------------------------- loading
def read_thresholds(path):
    """FUSION_* values from Fusion.h."""
    text = open(path).read()
    keys = ["VISION_SOLO", "AUDIO_SOLO", "VISION_WEIGHT", "AUDIO_WEIGHT", "COMBINED_MIN"]
    t = {}
    for k in keys:
        m = re.search(rf"#define\s+FUSION_{k}\s+([0-9.]+)f?", text)
        if not m:
            sys.exit(f"FUSION_{k} not found in {path}")
        t[k] = float(m.group(1))
    return t


def find_logs(paths):
    """All stream_log_*.csv files in the given folders, plus any files named directly."""
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += sorted(glob.glob(os.path.join(p, "stream_log_*.csv")))
        else:
            files += glob.glob(p)
    if not files:
        sys.exit("No log files found.")
    return files


def load(files):
    """Read the logs into one table. V and A are the confidences as 0..1 (NaN = no result)."""
    frames = []
    for f in files:
        df = pd.read_csv(f, dtype={"label": str, "scenario": str})
        if "label" not in df.columns:
            print(f"skipped (no label column, recorded before labelling was added): {f}")
            continue
        df["file"] = os.path.basename(f)
        frames.append(df)
    if not frames:
        sys.exit("None of the logs have labels.")
    df = pd.concat(frames, ignore_index=True)
    df["label"] = df["label"].fillna("")
    df["scenario"] = df["scenario"].fillna("unnamed").replace("", "unnamed")
    df["V"] = df["camera"] / 100.0          # NaN when the model had no result
    df["A"] = df["audio"] / 100.0
    df["t"] = df["time_ms"] / 1000.0
    return df


def load_memory(files):
    """The "mem" lines from each log's _status.txt, keeping the largest value per item."""
    rows = []
    for f in files:
        status = os.path.splitext(f)[0] + "_status.txt"
        if not os.path.exists(status):
            continue
        for line in open(status):
            m = re.match(r"mem (.+): (\d+)", line.strip())
            if m:
                rows.append({"item": m.group(1), "bytes": int(m.group(2)), "file": os.path.basename(f)})
    if not rows:
        return pd.DataFrame(columns=["item", "bytes"])
    mem = pd.DataFrame(rows)
    return mem.groupby("item", sort=False)["bytes"].max().reset_index()


# ------------------------------------------------------------------------------- decisions
def add_decisions(df, t):
    """Recompute the camera-only, microphone-only and fused decisions for every row.

    Returns the number of rows where the recomputed fused result differs from the board's,
    which should be 0 unless Fusion.h has changed since the logs were recorded.
    """
    v, a = df["V"], df["A"]
    have_v, have_a = v.notna(), a.notna()
    score = (v * t["VISION_WEIGHT"] + a * t["AUDIO_WEIGHT"]) / (t["VISION_WEIGHT"] + t["AUDIO_WEIGHT"])
    score = score.where(have_v & have_a, v.where(have_v, a))       # same as fuseDetections()
    df["S"] = score
    df["pred_camera"] = have_v & (v >= t["VISION_SOLO"])
    df["pred_audio"] = have_a & (a >= t["AUDIO_SOLO"])
    df["pred_fused"] = df["pred_camera"] | df["pred_audio"] | (have_v & have_a & (score >= t["COMBINED_MIN"]))
    mismatch = int((df["pred_fused"].astype(int) != df["person"]).sum())
    return mismatch


def segment(df, guard):
    """Number each stretch of constant label/scenario/trial; drop unlabelled rows and the guard time."""
    key = df["file"] + "|" + df["label"] + "|" + df["scenario"] + "|" + df["trial"].astype(str)
    df["seg"] = (key != key.shift()).cumsum()
    df["seg_start"] = df.groupby("seg")["t"].transform("min")
    df = df[df["label"].isin(["person", "none"])]
    return df[df["t"] - df["seg_start"] >= guard].copy()


def windows(df, width):
    """Group the rows of each stretch into windows of `width` seconds and decide each by majority."""
    df["win"] = ((df["t"] - df["seg_start"]) // width).astype(int)
    g = df.groupby(["seg", "win"])
    w = g.agg(file=("file", "first"), scenario=("scenario", "first"), trial=("trial", "first"),
              label=("label", "first"), frames=("frame", "size"),
              V=("V", "mean"), A=("A", "mean"), S=("S", "mean"),
              **{f"p_{c}": (f"pred_{c}", "mean") for c in CONFIGS}).reset_index()
    w = w[w["frames"] >= 3]                                   # too few frames to judge
    w["truth"] = w["label"] == "person"
    for c in CONFIGS:
        w[f"pred_{c}"] = w[f"p_{c}"] >= 0.5                   # majority of the frames in the window
    return w


# ------------------------------------------------------------------------------- metrics
def scores(w, c, width):
    """Confusion counts and the derived metrics for one configuration."""
    y, p = w["truth"], w[f"pred_{c}"]
    tp, fp = int((y & p).sum()), int((~y & p).sum())
    tn, fn = int((~y & ~p).sum()), int((y & ~p).sum())
    n = tp + fp + tn + fn
    div = lambda a, b: a / b if b else float("nan")
    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    none_minutes = (tn + fp) * width / 60.0
    return {"config": NAMES[c], "windows": n, "accuracy": div(tp + tn, n), "precision": precision,
            "recall": recall, "f1": div(2 * precision * recall, precision + recall),
            "specificity": div(tn, tn + fp), "false_alarms_per_min": div(fp, none_minutes),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def metrics(w, width):
    """Metrics for each configuration, overall and per scenario."""
    overall = pd.DataFrame([scores(w, c, width) for c in CONFIGS])
    rows = []
    for scen, ws in w.groupby("scenario", sort=False):
        for c in CONFIGS:
            rows.append({"scenario": scen, **scores(ws, c, width)})
    return overall, pd.DataFrame(rows)


def latency(df):
    """Seconds from the start of each 'person' stretch (after the guard) to the first detection."""
    rows = []
    for seg, g in df[df["label"] == "person"].groupby("seg"):
        start = g["seg_start"].iloc[0]
        row = {"file": g["file"].iloc[0], "scenario": g["scenario"].iloc[0], "trial": g["trial"].iloc[0]}
        for c in CONFIGS:
            hits = g.loc[g[f"pred_{c}"], "t"]
            row[c] = hits.iloc[0] - start if len(hits) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def timing(df):
    """Mean, standard deviation, 95th percentile and maximum of each timing column, in ms."""
    rows = []
    for col in TIMING_COLS:
        if col not in df.columns:
            continue
        x = df[col].dropna()
        if x.empty:
            continue
        rows.append({"stage": col.replace("_us", ""), "samples": len(x), "mean_ms": x.mean() / 1000,
                     "std_ms": x.std() / 1000, "p95_ms": x.quantile(0.95) / 1000, "max_ms": x.max() / 1000})
    return pd.DataFrame(rows)


def roc(w, score_col):
    """ROC curve points (false positive rate, true positive rate, threshold) and the area under it."""
    y = w["truth"].to_numpy()
    s = w[score_col].fillna(0).to_numpy()
    pts = []
    for th in np.linspace(0, 1.01, 102):
        p = s >= th
        tpr = (p & y).sum() / max(y.sum(), 1)
        fpr = (p & ~y).sum() / max((~y).sum(), 1)
        pts.append((fpr, tpr, th))
    pts = np.array(sorted(pts))
    trapz = getattr(np, "trapezoid", None) or np.trapz
    auc = float(trapz(pts[:, 1], pts[:, 0]))
    return pts, auc


# ------------------------------------------------------------------------------- figures
def style(ax):
    """Shared plot style: no top/right frame, muted axes, light horizontal grid."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.yaxis.label.set_color(INK)
    ax.xaxis.label.set_color(INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_accuracy(overall, by_scen, path):
    """Grouped bar chart of accuracy per scenario (and overall) for the three configurations."""
    import matplotlib.pyplot as plt
    scen = list(by_scen["scenario"].unique()) + ["All"]
    acc = {c: [by_scen[(by_scen["scenario"] == s) & (by_scen["config"] == NAMES[c])]["accuracy"].iloc[0]
               for s in scen[:-1]] + [overall[overall["config"] == NAMES[c]]["accuracy"].iloc[0]]
           for c in CONFIGS}
    x = np.arange(len(scen))
    bw = 0.26
    fig, ax = plt.subplots(figsize=(max(7, 1.3 * len(scen)), 4.2), dpi=300)
    for i, c in enumerate(CONFIGS):
        vals = np.array(acc[c]) * 100
        bars = ax.bar(x + (i - 1) * bw, vals, bw * 0.92, color=COLORS[c], label=NAMES[c])
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom",
                        fontsize=7.5, color=INK)
    ax.set_xticks(x, [s.replace("_", " ") for s in scen], rotation=20, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Accuracy (%)")
    style(ax)
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.12), fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def pick_trace(df, spec):
    """The trial to plot: FILE[:TRIAL] if given, else the one where fusion differs most from the camera."""
    if spec:
        name, _, trial = spec.partition(":")
        g = df[df["file"] == os.path.basename(name)]
        if trial:
            g = g[g["trial"] == int(trial)]
        if g.empty:
            sys.exit(f"--trace {spec}: no rows found")
        return g
    labelled = df[df["label"].isin(["person", "none"])]
    gain = labelled.groupby(["file", "trial"]).apply(
        lambda g: ((g["pred_fused"] == (g["label"] == "person")).mean()
                   - (g["pred_camera"] == (g["label"] == "person")).mean()), include_groups=False)
    f, trial = gain.idxmax()
    return df[(df["file"] == f) & (df["trial"] == trial)]


def fig_trace(g, t, path):
    """Confidences over time for one trial, with the thresholds and the ground truth shaded."""
    import matplotlib.pyplot as plt
    g = g.sort_values("t")
    x = g["t"] - g["t"].iloc[0]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=300)
    person = (g["label"] == "person").to_numpy()
    ax.fill_between(x, 0, 1.02, where=person, color="#E8E7E1", step="post", linewidth=0,
                    label="Person present (ground truth)")
    ax.plot(x, g["V"], color=COLORS["camera"], lw=1.6, label="Camera confidence V")
    ax.plot(x, g["A"], color=COLORS["audio"], lw=1.6, label="Microphone confidence A")
    ax.plot(x, g["S"], color=COLORS["fused"], lw=2.0, label="Fused score")
    for y, c, name in ((t["VISION_SOLO"], "camera", "V solo"), (t["AUDIO_SOLO"], "audio", "A solo"),
                       (t["COMBINED_MIN"], "fused", "combined")):
        ax.axhline(y, color=COLORS[c], lw=1, ls="--")
        ax.text(1.01, y, f"{name} {y:.2f}", transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=7.5, color=INK)
    det = g["pred_fused"].to_numpy()
    ax.fill_between(x, -0.08, -0.03, where=det, color=COLORS["fused"], step="post", linewidth=0)
    ax.text(x.iloc[0], -0.055, "fused detection ", ha="right", va="center", fontsize=7.5, color=INK)
    ax.set_ylim(-0.1, 1.05)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Confidence")
    style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.22), labelcolor=INK)
    scen = g["scenario"].iloc[0].replace("_", " ")
    ax.set_title(f"{scen}, trial {g['trial'].iloc[0]}", fontsize=9, color=MUTED, loc="right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_roc(w, path):
    """ROC curves for the three scores. Returns the area under each curve."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.4, 4.2), dpi=300)
    aucs = {}
    for c, col in (("camera", "V"), ("audio", "A"), ("fused", "S")):
        pts, auc = roc(w, col)
        aucs[c] = auc
        ax.plot(pts[:, 0], pts[:, 1], color=COLORS[c], lw=2, label=f"{NAMES[c]} (AUC {auc:.2f})")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return aucs


# ------------------------------------------------------------------------------- report
def md(df, digits=3):
    """DataFrame as a markdown table (without needing the tabulate package)."""
    fmt = lambda v: f"{v:.{digits}f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def pct(x):
    return "-" if pd.isna(x) else f"{x * 100:.1f}%"


def write_summary(path, files, t, mismatch, overall, by_scen, lat, tim, mem, aucs, width, guard):
    """Write summary.md with every result in one place."""
    acc = {r["config"]: r["accuracy"] for _, r in overall.iterrows()}
    L = ["# MultiModal accuracy results", "",
         f"Logs: {len(files)} file(s). Windows of {width:g} s, first {guard:g} s after each label change skipped.",
         f"Thresholds from Fusion.h: V >= {t['VISION_SOLO']}, A >= {t['AUDIO_SOLO']}, "
         f"{t['VISION_WEIGHT']}V + {t['AUDIO_WEIGHT']}A >= {t['COMBINED_MIN']} (weights normalised).", ""]
    if mismatch:
        L += [f"**Warning:** {mismatch} rows where the recomputed fused result differs from the board's. "
              "Fusion.h has probably changed since these logs were recorded.", ""]
    L += ["## Poster sentence", "",
          f"Fused accuracy of {pct(acc['Fused'])} compared to {pct(acc['Camera only'])} camera-only "
          f"and {pct(acc['Microphone only'])} audio-only (Fig 3).", "",
          "## Overall", "", md(overall), "",
          "## By scenario", "", md(by_scen), ""]
    if aucs:
        L += ["## ROC area under curve", ""] + [f"- {NAMES[c]}: {a:.3f}" for c, a in aucs.items()] + [""]
    if not lat.empty:
        med = lat[CONFIGS].median()
        L += ["## Detection delay (median seconds after the person appears)", ""] + \
             [f"- {NAMES[c]}: {med[c]:.2f} s ({lat[c].isna().sum()} of {len(lat)} trials never detected)"
              for c in CONFIGS] + [""]
    if not tim.empty:
        L += ["## Timing on the board (Table 1)", "", md(tim, 2), ""]
    if not mem.empty:
        L += ["## Memory reported by the board (Table 1)", "", md(mem), ""]
    open(path, "w").write("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("logs", nargs="+", help="log CSV files and/or folders containing them")
    ap.add_argument("--out", default="results")
    ap.add_argument("--fusion", default=DEFAULT_FUSION_H, help="path to Fusion.h")
    ap.add_argument("--window", type=float, default=1.0, help="window length in seconds")
    ap.add_argument("--guard", type=float, default=0.5, help="seconds skipped after a label change")
    ap.add_argument("--trace", default="", help="FILE[:TRIAL] to plot in fig4 (default: picked automatically)")
    args = ap.parse_args()

    t = read_thresholds(args.fusion)
    files = find_logs(args.logs)
    df = load(files)
    mismatch = add_decisions(df, t)
    scored = segment(df, args.guard)
    if scored.empty:
        sys.exit("No labelled rows (press p / n while recording).")
    w = windows(scored, args.window)
    overall, by_scen = metrics(w, args.window)
    lat = latency(scored)
    tim = timing(df)
    mem = load_memory(files)

    os.makedirs(args.out, exist_ok=True)
    overall.to_csv(os.path.join(args.out, "metrics_overall.csv"), index=False)
    by_scen.to_csv(os.path.join(args.out, "metrics_by_scenario.csv"), index=False)
    lat.to_csv(os.path.join(args.out, "latency.csv"), index=False)
    tim.to_csv(os.path.join(args.out, "timing.csv"), index=False)
    mem.to_csv(os.path.join(args.out, "memory.csv"), index=False)

    aucs = {}
    try:
        fig_accuracy(overall, by_scen, os.path.join(args.out, "fig3_accuracy.png"))
        fig_trace(pick_trace(df, args.trace), t, os.path.join(args.out, "fig4_trace.png"))
        if w["truth"].any() and (~w["truth"]).any():
            aucs = fig_roc(w, os.path.join(args.out, "fig_roc.png"))
    except ImportError:
        print("matplotlib not installed: figures skipped")

    write_summary(os.path.join(args.out, "summary.md"), files, t, mismatch, overall, by_scen,
                  lat, tim, mem, aucs, args.window, args.guard)
    print(overall[["config", "windows", "accuracy", "precision", "recall", "false_alarms_per_min"]]
          .to_string(index=False))
    print(f"\nResults written to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
