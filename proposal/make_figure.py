"""Calibration-curve figure for the proposal: one panel per Big Five domain; x = written persona step, y = mean
percentile. Reads figure/curves.json (from figure_data.py); writes figure/curves.pdf and a PNG preview. Needs only
matplotlib.

Colors are the first three slots of the dataviz reference palette, which are validated as a set for all-pairs
use. Marker shape and line style repeat the identity for grayscale print."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
NAMES = {"O": "Openness", "C": "Conscientiousness", "E": "Extraversion", "A": "Agreeableness",
         "N": "Neg. Emotionality"}
SERIES = (("acted", "Behavior (scene judge)", "#2a78d6", "o", "-"),
          ("read", "Text read directly (story judge)", "#eb6834", "s", "--"),
          ("self", "Self-report (BFI-2)", "#1baf7a", "^", ":"))
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"

data = json.loads((HERE / "figure" / "curves.json").read_text())
steps = data["steps"]
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7.5,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK})
fig, axes = plt.subplots(1, 5, figsize=(6.3, 1.75), sharey=True)
for ax, d in zip(axes, "OCEAN"):
    ax.axhline(50, color=GRID, lw=0.8, zorder=0)
    for key, label, color, marker, style in SERIES:
        ax.plot(range(len(steps)), data["domains"][d][key], color=color, lw=1.4, ls=style, marker=marker, ms=3.2,
                mec="white", mew=0.5, label=label, zorder=3)
    ax.set_title(f"{NAMES[d]} ({d})", fontsize=7.5, pad=3)
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels([s if s in ("L4", "M", "H4") else "" for s in steps])
    ax.set_ylim(-3, 103)
    ax.set_yticks([0, 50, 100])
    ax.tick_params(length=2, width=0.6, pad=1.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.6)
axes[0].set_ylabel("Mean percentile")
fig.supxlabel("Written persona step (L4 = strongest low, M = middle, H4 = strongest high)", fontsize=7.5, y=0.09)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04), fontsize=7.5,
           handlelength=2.6)
fig.tight_layout(rect=(0, 0.1, 1, 0.9), w_pad=0.6)
for ext in ("pdf", "png"):
    fig.savefig(HERE / "figure" / f"curves.{ext}", dpi=300, bbox_inches="tight")
print("wrote figure/curves.pdf and .png")
