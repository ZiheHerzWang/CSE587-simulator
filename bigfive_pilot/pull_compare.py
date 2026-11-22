"""Default-pull check across character models (2026-11-21, fine-tuning direction, step 1).
Usage: python pull_compare.py   (profiles_pull.json; Qwen from stage 2, OLMo 3 7B from results/pull_olmo3*.jsonl)

The same 176 no-preamble stage 2 profiles, played by each model. Measures are the scene judge on all replies (the mean
of the Qwen and Gemma judges), the story judge (a judge reads the trait text itself, no acting) and BFI-2 self-report.
Per model and domain:
- default: shell-only baselines and omitted domains (no trait text), scene judge;
- r: written step (-4..4) against the scene judge;
- acting gap: scene judge minus story judge on the same profile, mean over written cells, and at the M step. A
  positive gap means the character acts higher on the domain than its text reads (Qwen: C up, E down);
- self-report gap: BFI-2 minus scene judge, mean over written cells.
"""
import statistics as st
from pathlib import Path

import analyze
import prompts as P

RUNS = {"qwen3.6 (stage 2)": "results/calib.jsonl", "olmo3-sft": "results/pull_olmo3_sft.jsonl",
        "olmo3-dpo": "results/pull_olmo3_dpo.jsonl", "olmo3 (final)": "results/pull_olmo3.jsonl",
        "olmo3 + SFT (first)": "results/pull_olmo3_pf_sft_first.jsonl"}


def scene(meas, pid, d):
    vals = [meas[pid][m][d] for m in ("judge_all_qwen", "judge_all_gemma") if m in meas[pid]]
    return st.mean(vals) if len(vals) == 2 else None


def story(meas, pid, d):
    vals = [meas[pid][m][d] for m in ("story_qwen", "story_gemma") if m in meas[pid]]
    return st.mean(vals) if len(vals) == 2 else None


def row(label, vals, fmt="{:>8.1f}"):
    return f"  {label:<20}" + "".join(fmt.format(v) if v == v else f"{'-':>8}" for v in vals)


def main():
    profiles = P.load_json("profiles_pull.json")
    insts = {name: P.load_instrument(name) for name in ("bfi2", "ipip50")}
    print(f"{len(profiles)} profiles; columns {' '.join(P.DOMAINS)}")
    for label, path in RUNS.items():
        if not (P.HERE / path).exists():
            print(f"\n== {label}: {path} not there yet")
            continue
        ids = {p["id"] for p in profiles}
        meas = analyze.measures([r for r in analyze.load(P.HERE / path) if r["profile"] in ids], insts)
        have = [p for p in profiles if p["id"] in meas]
        print(f"\n== {label}: {len(have)} profiles with data")
        mean = lambda xs: st.mean(xs) if xs else float("nan")
        default, rr, gap, gap_m, story_m, self_gap = [], [], [], [], [], []
        for d in P.DOMAINS:
            default.append(mean([v for p in have if not p["cells"][d] for v in [scene(meas, p["id"], d)] if v is not None]))
            written = [p for p in have if p["cells"][d] and scene(meas, p["id"], d) is not None]
            rr.append(analyze.r([analyze.VALUE[p["cells"][d][0]] for p in written],
                                [scene(meas, p["id"], d) for p in written]))
            both = [p for p in written if story(meas, p["id"], d) is not None]
            gap.append(mean([scene(meas, p["id"], d) - story(meas, p["id"], d) for p in both]))
            mid = [p for p in both if p["cells"][d][0] == "M"]
            gap_m.append(mean([scene(meas, p["id"], d) - story(meas, p["id"], d) for p in mid]))
            story_m.append(mean([story(meas, p["id"], d) for p in mid]))
            sr = [p for p in written if "bfi2" in meas[p["id"]]]
            self_gap.append(mean([meas[p["id"]]["bfi2"][d] - scene(meas, p["id"], d) for p in sr]))
        print(row("default (no text)", default))
        print(row("r step vs behavior", rr, "{:>8.2f}"))
        print(row("acting gap, all", gap, "{:>+8.1f}"))
        print(row("acting gap, M", gap_m, "{:>+8.1f}"))
        print(row("story reads M at", story_m))
        print(row("BFI-2 - behavior", self_gap, "{:>+8.1f}"))


if __name__ == "__main__":
    main()
