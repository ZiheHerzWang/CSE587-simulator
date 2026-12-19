"""Calibration-curve figure for the proposal: one panel per Big Five domain; x = written persona step, y = mean
percentile. Reads figure/curves.json (from figure_data.py); writes figure/curves.pdf and a PNG preview. Needs only
matplotlib.

Colors are the first three slots of the dataviz reference palette, which are validated as a set for all-pairs
use. Marker shape and line style repeat the identity for grayscale print. Text is set in Helvetica (or Nimbus Sans,
its metric clone), as are the report's other figures."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
NAMES = {"O": "Open-Mindedness", "C": "Conscientiousness", "E": "Extraversion", "A": "Agreeableness",
         "N": "Negative Emotionality"}  # the BFI-2's names, as in the proposal text
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
# The judges' reading of the text is the reference the other two are compared with, so it is drawn in neutral gray.
# Orange is left for the character model's own reading in Figure 4, so one color means one thing across figures.
SERIES = (("read", "Text (judges rate the text)", MUTED, "s", "--"),
          ("acted", "Acts (judges rate the replies)", "#2a78d6", "o", "-"),
          ("self", "Self-report (BFI-2)", "#1baf7a", "^", ":"))
# The gaps the caption points to: the middle step (M) of Conscientiousness and Extraversion
GAPS = {"C": ("right", "+33"), "E": ("left", "−18")}

data = json.loads((HERE / "figure" / "curves.json").read_text())
steps = data["steps"]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Nimbus Sans", "Arial"],
                     "font.size": 9,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK})
# Two rows of three: five domain panels and the legend in the sixth cell, so each panel is wide enough to read
# (one row of five was about 3 cm per panel in print).
fig, grid = plt.subplots(2, 3, figsize=(6.3, 3.3), sharey=True)
axes = grid.flat
for ax, d in zip(axes, "OCEAN"):
    ax.axhline(50, color=GRID, lw=0.8, zorder=0)
    for key, label, color, marker, style in SERIES:
        ax.plot(range(len(steps)), data["domains"][d][key], color=color, lw=1.3 if key == "read" else 1.6,
                ls=style, marker=marker, ms=4, mec="white", mew=0.6, label=label, zorder=2 if key == "read" else 3)
    if d in GAPS:
        side, text = GAPS[d]
        m = steps.index("M")
        lo, hi = data["domains"][d]["read"][m], data["domains"][d]["acted"][m]
        ax.annotate("", xy=(m, hi), xytext=(m, lo), zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, shrinkA=2, shrinkB=3, mutation_scale=7))
        ax.text(m + (0.35 if side == "right" else -0.35), (lo + hi) / 2, text, ha="left" if side == "right" else "right",
                va="center", fontsize=8, fontweight="bold", color=INK, zorder=5,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    ax.set_title(f"{NAMES[d]} ({d})", fontsize=9, pad=3)
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels(steps, fontsize=7.5)
    ax.set_ylim(-3, 103)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(length=2, width=0.6, pad=1.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.6)
for ax in grid[:, 0]:
    ax.set_ylabel("Mean percentile")
for ax in grid[1]:
    ax.set_xlabel("Written persona step", fontsize=8.5)
legend_ax = grid[1, 2]
legend_ax.axis("off")
handles, labels = grid[0, 0].get_legend_handles_labels()
legend_ax.legend(handles, labels, loc="center", frameon=False, fontsize=9, handlelength=3, labelspacing=1.1,
                 title="L4 = strongest low text\nM = middle text\nH4 = strongest high text", title_fontsize=8.5)
fig.tight_layout(h_pad=0.8, w_pad=0.8)
for ext in ("pdf", "png"):
    fig.savefig(HERE / "figure" / f"curves.{ext}", dpi=300, bbox_inches="tight")
print("wrote figure/curves.pdf and .png")
