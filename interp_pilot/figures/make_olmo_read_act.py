"""Figure: OLMo 3 7B reads, reports and acts the same persona text (Figure 4 of the report).

Uses interp_pilot's label tables, probe-train and probe-val only; the test split is never loaded. Writes
olmo_read_act.pdf and olmo_read_act.json next to this file. One point per band of the target (five bands of 20
percentiles, at least 10 profiles each), unit = profile. Slopes are least-squares fits over profiles, with 95% CIs
from a bootstrap over profiles (2,000 resamples, seed 0). Same style as proposal/make_figure.py.
Usage (CPU): OMP_NUM_THREADS=2 /work/nvme/bbmr/zwang60/envs/vllm/bin/python interp_pilot/figures/make_olmo_read_act.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import splits  # noqa: E402,F401  (puts bigfive_pilot on sys.path)
import labels  # noqa: E402

NAMES = {"O": "Open-Mindedness", "C": "Conscientiousness", "E": "Extraversion", "A": "Agreeableness",
         "N": "Negative Emotionality"}
SERIES = (("acted", "Acts (reply judge)", "#2a78d6", "o", "-"),
          ("read", "Reads (OLMo as judge)", "#eb6834", "s", "--"),
          ("self", "Self-report (IPIP-50)", "#1baf7a", "^", ":"))
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
EDGES = [0, 20, 40, 60, 80, 100.01]


def slope_ci(t, y, rng):
    fit = lambda i: np.polyfit(t[i], y[i], 1)[0]
    n = len(t)
    boot = [fit(rng.integers(0, n, n)) for _ in range(2000)]
    return [float(fit(np.arange(n))), *map(float, np.percentile(boot, [2.5, 97.5]))]


acting = [r for r in labels.load_acting() if r["split"] != "default"]
default = [r for r in labels.load_acting() if r["split"] == "default"]
reading, self_report = labels.load_reading(), labels.load_self_report()
out = {"splits": sorted({r["split"] for r in acting}), "domains": {}}
rng = np.random.default_rng(0)
for d in "OCEAN":
    t = {r["profile"]: r["t"][d] for r in reading if r["t"][d] is not None}
    per = {}
    for r in acting:
        if d in r["aim"] and r["profile"] in t:
            per.setdefault(r["profile"], []).append(r["a"][d])
    values = {"acted": {p: float(np.mean(v)) for p, v in per.items()},
              "read": {r["profile"]: r["v"][d] for r in reading if r["profile"] in t},
              "self": {p: s[d] for p, s in self_report.items() if p in t}}
    res = {"default_acted": float(np.mean([r["a"][d] for r in default if d in r["aim"]]))}
    for key, v in values.items():
        pids = sorted(v)
        x, y = np.array([t[p] for p in pids]), np.array([v[p] for p in pids])
        points = []
        for lo, hi in zip(EDGES, EDGES[1:]):
            m = (x >= lo) & (x < hi)
            if m.sum() >= 10:
                points.append([float(x[m].mean()), float(y[m].mean()), int(m.sum())])
        res[key] = {"n": len(pids), "r": float(np.corrcoef(x, y)[0, 1]), "slope": slope_ci(x, y, rng),
                    "bias_low": float((y - x)[x < 35].mean()), "bias_high": float((y - x)[x > 65].mean()),
                    "points": points}
    out["domains"][d] = res
(HERE / "olmo_read_act.json").write_text(json.dumps(out, indent=1) + "\n")

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK})
fig, grid = plt.subplots(2, 3, figsize=(6.3, 3.5), sharey=True, sharex=True)
axes = list(grid.flat)
for ax, d in zip(axes, "OCEAN"):
    ax.plot([0, 100], [0, 100], color=GRID, lw=1.2, zorder=0, label="On target")
    ax.axhline(out["domains"][d]["default_acted"], color=MUTED, lw=0.8, ls=(0, (1, 2)), zorder=1,
               label="Acts with no trait text")
    for key, label, color, marker, style in SERIES:
        pts = np.array(out["domains"][d][key]["points"])
        ax.plot(pts[:, 0], pts[:, 1], color=color, lw=1.6, ls=style, marker=marker, ms=4, mec="white", mew=0.6,
                label=label, zorder=3)
    ax.set_title(f"{NAMES[d]} ({d})", fontsize=9, pad=3)
    ax.set_xlim(-2, 102)
    ax.set_ylim(-3, 103)
    ax.set_xticks([0, 50, 100])
    ax.set_yticks([0, 50, 100])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[5].axis("off")
axes[5].legend(*axes[0].get_legend_handles_labels(), loc="center", frameon=False, fontsize=8)
axes[2].tick_params(labelbottom=True)
for ax in (axes[3], axes[4], axes[2]):
    ax.set_xlabel("Target percentile", fontsize=8.5)
for ax in (axes[0], axes[3]):
    ax.set_ylabel("Measured percentile", fontsize=8.5)
fig.tight_layout(pad=0.4, w_pad=0.8, h_pad=0.8)
fig.savefig(HERE / "olmo_read_act.pdf")
fig.savefig(HERE / "olmo_read_act.png", dpi=200)
for d, r in out["domains"].items():
    print(d, f"default {r['default_acted']:.1f}", *(f"| {k} n{r[k]['n']} r {r[k]['r']:.2f} slope {r[k]['slope'][0]:.2f} "
          f"[{r[k]['slope'][1]:.2f},{r[k]['slope'][2]:.2f}] low {r[k]['bias_low']:+.1f} high {r[k]['bias_high']:+.1f}"
          for k in ("read", "acted", "self")))
