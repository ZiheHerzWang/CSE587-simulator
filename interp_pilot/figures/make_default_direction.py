"""Figure: the default direction in OLMo 3 7B's states against the signed pull of its replies (Figure 5 of the report).
Reads the A3 block of interp_pilot's finished report; computes nothing new. Writes default_direction.pdf.
Usage: python interp_pilot/figures/make_default_direction.py"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent / "results/reports/report_a123_run_17adcbc59b40_1.txt"
NAMES = {"O": "Open-Mind.", "C": "Conscient.", "E": "Extraversion", "A": "Agreeabl.", "N": "Neg. Emotion."}
STYLE = {"O": ("#2a78d6", "-"), "C": ("#eb6834", "--"), "E": ("#1baf7a", "-."), "A": ("#8e5bd0", ":"), "N": ("#52514e", "-")}
MUTED, GRID = "#52514e", "#d9d8d4"
block = REPORT.read_text().split("[decodability only] A3.")[1].split("Task 6b")[0]
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(figsize=(3.1, 2.2))
ax.axhline(0, color=GRID, lw=1)
for d in "OCEAN":
    line = re.search(rf"^  {d} \(n_rows.*$", block, re.M).group(0)
    pts = [tuple(map(float, m)) for m in re.findall(r"L(\d+):([+-][\d.]+)\[([+-][\d.]+),([+-][\d.]+)\]", line)]
    assert len(pts) == 32, (d, len(pts))
    x, y, lo, hi = zip(*pts)
    ax.fill_between(x, lo, hi, color=STYLE[d][0], alpha=0.10, lw=0)
    ax.plot(x, y, color=STYLE[d][0], ls=STYLE[d][1], lw=1.5, label=f"{NAMES[d]} ({d})")
ax.set_xlim(1, 32)
ax.set_ylim(-0.52, 0.52)
ax.set_xticks([1, 8, 16, 24, 32])
ax.set_xlabel("Layer")
ax.set_ylabel("Partial correlation")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=6.8, loc="lower left", handlelength=2.2, labelspacing=0.25, borderaxespad=0.1)
fig.tight_layout(pad=0.3)
fig.savefig(HERE / "default_direction.pdf")
fig.savefig("/tmp/claude-77480/s/257728874397/scratchpad/default_direction.png", dpi=200)
