"""Figures of the paper, drawn from the saved results. Run from the repository root: python docs/make_figures.py"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scikit_posthocs as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from extension.drift import make_detector, run_detector
from extension.stats import block_matrix, mean_ranks, nemenyi

OUT = ROOT / "docs" / "figures"
OUT.mkdir(exist_ok=True)
CONFIG = json.loads((ROOT / "results" / "experiment_config.json").read_text())["config"]
COLORS = {"DDM": "tab:green", "EDDM": "tab:purple", "ADWIN": "tab:red"}

# Fig. 1: alarms on Sine_Recurring, first seed
errors = np.load(ROOT / "results" / "error_signals.npz")
fig, axes = plt.subplots(1, 2, figsize=(14, 3.6), sharey=True)
for ax, model in zip(axes, ["Safe", "PA"]):
    err = errors[f"Sine_Recurring__seed42__{model}"]
    ax.plot(pd.Series(err).rolling(200).mean(), color="grey", lw=1)
    for k, (name, color) in enumerate(COLORS.items()):
        run, y = run_detector(make_detector(name, CONFIG["detectors"][name]), err, CONFIG["burn_in"]), -0.06 - 0.09 * k
        ax.plot(run["warnings"], [y] * len(run["warnings"]), "|", color=color, alpha=0.4, ms=6)
        ax.plot(run["drifts"], [y] * len(run["drifts"]), "|", color=color, ms=12, mew=2, label=name)
    for d in CONFIG["drift_points_synth"]:
        ax.axvline(d, color="black", ls="--", lw=1, alpha=0.6, zorder=0)
    ax.set_title(f"Sine_Recurring, {model} (seed 42)")
    ax.set_xlabel("Sample")
axes[0].set_ylabel("Rolling error")
axes[0].legend(loc="upper right", ncol=3, fontsize=9)
plt.tight_layout()
plt.savefig(OUT / "timeline_Sine_Recurring.png", dpi=200)

# Fig. 2: critical-difference diagrams
df = pd.read_csv(ROOT / "results" / "tables" / "summary.csv")
df = df[df.has_gt]
tests = {"f1": ("F1", True), "fp_per_1000": ("False alarms per 1000 samples", False), "missed": ("Missed drifts", False)}
fig, axes = plt.subplots(3, 1, figsize=(7, 6.6))
for ax, (metric, (title, higher)) in zip(axes, tests.items()):
    m = block_matrix(df, metric, ["stream", "seed", "model"], list(COLORS))
    sp.critical_difference_diagram(mean_ranks(m, higher), nemenyi(m), ax=ax, color_palette=COLORS,
                                   label_fmt_left="{label} ({rank:.2f})", label_fmt_right="({rank:.2f}) {label}")
    ax.set_title(f"{title}: mean rank (1 = best)")
plt.tight_layout()
plt.savefig(OUT / "stats_cd_diagram.png", dpi=200, bbox_inches="tight")
