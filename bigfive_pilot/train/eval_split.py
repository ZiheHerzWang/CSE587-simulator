"""Acting gap on persona text seen in training and on held-out text (DECISIONS.md, 2026-11-21): does a fine-tuned
character model act its text at the level the text reads, also for text versions it never trained on?

Usage: python3 train/eval_split.py RESULTS[:PROFILES] [RESULTS[:PROFILES] ...] [--targets train/targets.json] [--bands]
  e.g. python3 train/eval_split.py results/pull_olmo3.jsonl:profiles_pull.json \\
                                   results/pull_olmo3_pf_sft_first.jsonl:profiles_pull.json
  RESULTS is a calib.py results file (paths relative to bigfive_pilot/), PROFILES its profiles file (default
  profiles_pull.json, which uses v1 versions A and B). Each run is one column, so the base model and a fine-tuned
  model sit side by side.

Per run, domain and split:
- scene: the scene judge on all of a character's replies (judge_all), the mean of the Qwen and Gemma judges; a profile
  counts only when both judges rated it;
- story: the story reading of the profile's cell in that domain, from targets.json (the cell's training target);
- acting gap = scene - story, over profiles whose domain is written (an omitted domain has no cell);
- seen: the cell's version is in the training split of targets.json; held out: training profiles never use it.
Columns: n (profiles), the mean gap (+ means the character acts higher than its text reads) and the mean |gap|.
--bands also splits each domain by the story reading (low < 35 <= mid <= 65 < high): the pull raises some ends and
lowers others, so a signed mean over a whole domain can cancel.
"""
import argparse
import statistics as st
from collections import defaultdict
from pathlib import Path

import common
import analyze
import prompts as P

SPLITS = (("train", "seen"), ("heldout", "held out"))


def band(t):
    return "low" if t < 35 else "high" if t > 65 else "mid"


def gaps(results, profiles, cells):
    """[(domain, split, band, gap)] for one run, and the number of profiles both judges rated."""
    insts = {name: P.load_instrument(name) for name in ("bfi2", "ipip50")}
    meas = analyze.measures([r for r in analyze.load(results) if r["kind"] == "judge_all"], insts)
    rows, rated = [], 0
    for p in profiles:
        m = meas.get(p["id"], {})
        if not all(f"judge_all_{j}" in m for j in common.JUDGES):
            continue
        rated += 1
        for d in P.DOMAINS:
            c = p["cells"][d]
            cell = cells.get((d, *c)) if c else None
            if cell:
                scene = st.mean(m[f"judge_all_{j}"][d] for j in common.JUDGES)
                rows.append((d, cell.get("split", "train"), band(cell["target"]), scene - cell["target"]))
    return rows, rated


def cell_text(xs):
    if not xs:
        return f"{'-':>5}{'-':>8}{'-':>7}"
    return f"{len(xs):>5}{st.mean(xs):>+8.1f}{st.mean(abs(x) for x in xs):>7.1f}"


def table(runs, bands):
    labels = [label for label, _ in runs]
    width = 20
    lines = [f"{'':16}" + "".join(f"{label[:width]:>{width}}" for label in labels),
             f"{'':16}" + "".join(f"{'n':>5}{'gap':>8}{'|gap|':>7}" for _ in labels)]
    groups = [(d, None) for d in P.DOMAINS] + [("all", None)]
    if bands:
        groups = [(d, b) for d in P.DOMAINS for b in (None, "low", "mid", "high")] + [("all", None)]
    for d, b in groups:
        for split, name in SPLITS:
            row = f"{d + (' ' + b if b else ''):<7}{name:<9}"
            for _, rows in runs:
                xs = [g for dd, sp, bb, g in rows if (d == "all" or dd == d) and sp == split and (b is None or bb == b)]
                row += f"{cell_text(xs):>{width}}"
            lines.append(row)
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="RESULTS[:PROFILES]")
    ap.add_argument("--targets", default=str(common.TARGETS))
    ap.add_argument("--bands", action="store_true", help="also split by the story reading (low, mid, high)")
    args = ap.parse_args()
    cells = common.load_cells(common.path(args.targets))
    if not cells:
        raise SystemExit(f"no cells in {args.targets}; run train/make_profiles_train.py")
    holdout = sorted({v for (d, s, v), c in cells.items() if c.get("split") == "heldout"})
    print(f"acting gap = scene judge (mean of {' and '.join(common.JUDGES)}, all scenes) - the cell's story reading "
          f"({Path(args.targets).name}); seen = the cell's version is in training, held out = versions "
          f"{', '.join(holdout) or 'none'} of their steps")
    runs = []
    for spec in args.runs:
        res, _, prof = spec.partition(":")
        rows, rated = gaps(common.path(res), P.load_json(common.path(prof or "profiles_pull.json")), cells)
        label = Path(res).stem
        print(f"  {label}: {rated} profiles rated by both judges, {len(rows)} written cells"
              + ("" if rows else " (no scene-judge readings yet: run calib.py --phase judge)"))
        runs.append((label, rows))
    print("\n".join(table(runs, args.bands)))


if __name__ == "__main__":
    main()
