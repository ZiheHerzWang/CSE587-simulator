"""Night-probe fidelity of ten-day drift sets under both judge sets (Table 6, Figure 6 and the rerun noise of Sec. 5.3).

For each set and night, r(target, judged level) is pooled over focal character x trait. "main" is the mean of the Qwen
and Gemma judges (character-nights both rated); "gptoss" is the evaluation-only third judge
(<set>/judges_gptoss.jsonl, written by bigfive_pilot/drift_judge3.py). Reads the logged runs only.

Usage: python3 analysis/fidelity_all_judges.py long_r2_combo long_r2_k3 ...   (set folders under drift_pilot/results/)

The *_k3 sets keep at most three notes, and drift_prompts.recall returns every note while there are at most three, so
their nights 0-3 repeat the main runs' prompts exactly. Nights 1-3 of a *_k3 set against the matching *_combo set
are therefore a rerun of the same setting.
"""
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {p["id"]: p["targets"] for p in json.loads((ROOT / "bigfive_pilot/profiles_gate.json").read_text())}
DOMAINS = "OCEAN"


def load(path):
    """(run, night) -> {domain: rating} for valid focal night-judge records of one judge file."""
    out = {}
    if not path.exists():
        return out
    for line in path.open():
        r = json.loads(line)
        if r.get("kind") != "judge_night" or r.get("who") != "focal" or not r.get("valid"):
            continue
        v = dict(re.findall(r"([OCEAN]):\s*(\d+(?:\.\d+)?)", r["output"]))
        if all(d in v for d in DOMAINS):
            out[(r["run"], r["day"])] = {d: float(v[d]) for d in DOMAINS}
    return out


def pearson(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return num / math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))


def night_r(ratings, night):
    t, b = [], []
    for (run, day), v in ratings.items():
        if day != night:
            continue
        person = run.split("_")[0]
        for d in DOMAINS:
            t.append(TARGETS[person][d])
            b.append(v[d])
    return (pearson(t, b), len(t) // len(DOMAINS)) if len(t) > 10 else (None, 0)


def main(sets):
    for name in sets:
        base = ROOT / "drift_pilot/results" / name
        qwen, gemma = load(base / "judges_qwen.jsonl"), load(base / "judges_gemma.jsonl")
        main_judges = {k: {d: (qwen[k][d] + gemma[k][d]) / 2 for d in DOMAINS} for k in qwen if k in gemma}
        for label, ratings in (("main", main_judges), ("gptoss", load(base / "judges_gptoss.jsonl"))):
            nights = sorted({day for _, day in ratings})
            cells = []
            for night in nights:
                r, n = night_r(ratings, night)
                cells.append(f"n{night}:{r:.2f}({n})" if r is not None else f"n{night}:  -  ")
            print(f"{name:<18} {label:<7}" + " ".join(cells))


if __name__ == "__main__":
    main(sys.argv[1:] or ["long_dpo_combo", "long_r2_combo", "long_rec1_combo", "long_m3_combo", "long_r2_both",
                          "long_dpo_k3", "long_r2_k3", "long_rec1_k3"])
