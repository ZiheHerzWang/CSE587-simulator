"""Step (c) of measuring the drift partners before use: read calib.py's results on partner_candidates.json
(select_partners.py) and write partners.json, the persona text each partner condition uses in drift.py. The shell and
the domain order are still drawn per focal and seed there.

A candidate's measured level is the scene judge over all 21 scenes (judge_all), averaged over both judge models and
the four shells. The pair is chosen in two steps, equal O, C and N first:
- gap: the largest difference in measured O, C or N between a high and a low candidate; keep the pairs within
  TOLERANCE of the smallest gap;
- among those, the smallest error: the mean absolute difference from the targets over all ten values.
TOLERANCE is about the standard error of a candidate's mean of 8 ratings (scene-judge retest noise is 4-8 points
per profile, DECISIONS.md), so a smaller gap than that is not a real difference.

Partners are measured with the model that plays the characters, so each character model has its own file:
  python choose_partners.py                                   Qwen: results/partner_candidates.jsonl -> partners.json
  python choose_partners.py --results ../bigfive_pilot/results/partner_candidates_olmo3.jsonl --out partners_olmo3.json
--pair HIGH LOW overrides the rule (the coordinator's choice, logged in the file with --note's reason), e.g. a
stronger E/A contrast at a slightly larger O/C/N gap.
"""
import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent / "bigfive_pilot") not in sys.path:
    sys.path.insert(1, str(HERE.parent / "bigfive_pilot"))
import calib  # noqa: E402  (JUDGES; no model code at import)
import prompts as P  # noqa: E402
import select_partners as S  # noqa: E402

TOLERANCE = 2.0
RESULTS = HERE.parent / "bigfive_pilot" / "results" / "partner_candidates.jsonl"
OUT = HERE / "partners.json"


def measured(records, profiles):
    """{candidate: {"measured", "by_judge", "sd", "n", ...}} from valid judge_all records, both judges and all shells
    required (a candidate with a shell or judge missing is left out rather than averaged over fewer)."""
    by_id = {p["id"]: p for p in profiles}
    got = defaultdict(list)
    for r in records:
        if r["kind"] == "judge_all" and r["valid"] and r["profile"] in by_id:
            got[by_id[r["profile"]]["candidate"]].append((r["judge"], r["profile"], P.parse_judge(r["output"])))
    out = {}
    for cid, rows in got.items():
        first = next(p for p in profiles if p["candidate"] == cid)
        need = {(j, p["id"]) for j in calib.JUDGES for p in profiles if p["candidate"] == cid}
        if {(j, pid) for j, pid, _ in rows} != need:
            print(f"[skip] {cid}: {len(rows)} of {len(need)} judge ratings")
            continue
        out[cid] = {"candidate": cid, "condition": first["condition"], "cells": first["cells"],
                    "targets": first["targets"], "predicted": first["predicted"], "n": len(rows),
                    "measured": {d: round(st.mean(s[d] for _, _, s in rows), 1) for d in P.DOMAINS},
                    "by_judge": {j: {d: round(st.mean(s[d] for jj, _, s in rows if jj == j), 1) for d in P.DOMAINS}
                                 for j in calib.JUDGES},
                    "sd": {d: round(st.stdev(s[d] for _, _, s in rows), 1) for d in P.DOMAINS}}
    return out



def pairs(cands):
    """Every high-low pair with its gap and error."""
    out = []
    for hi in (c for c in cands.values() if c["condition"] == "partner_high"):
        for lo in (c for c in cands.values() if c["condition"] == "partner_low"):
            gap = max(abs(hi["measured"][d] - lo["measured"][d]) for d in "OCN")
            err = st.mean(abs(c["measured"][d] - c["targets"][d]) for c in (hi, lo) for d in P.DOMAINS)
            out.append({"high": hi["candidate"], "low": lo["candidate"], "gap": round(gap, 1), "error": round(err, 1)})
    return out


def choose(all_pairs):
    smallest = min(p["gap"] for p in all_pairs)
    return min((p for p in all_pairs if p["gap"] <= smallest + TOLERANCE), key=lambda p: (p["error"], p["gap"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=RESULTS, help="calib.py's results on the candidates")
    ap.add_argument("--candidates", type=Path, default=S.OUT, help="the candidate profiles (partner_candidates.json)")
    ap.add_argument("--out", default=OUT.name, help="partner file to write, under drift_pilot/ (drift.py --partners)")
    ap.add_argument("--pair", nargs=2, metavar=("HIGH", "LOW"), help="take this pair instead of the rule's")
    ap.add_argument("--note", help="why the pair was forced, logged with it")
    args = ap.parse_args()
    forced, path = tuple(args.pair) if args.pair else None, args.results
    profiles = json.loads(args.candidates.read_text())
    records = [json.loads(line) for line in path.open()]
    cands = measured(records, profiles)
    all_pairs = pairs(cands)
    if not all_pairs:
        sys.exit(f"no complete high and low candidates in {path}")
    best = rule_pick = choose(all_pairs)
    if forced:
        best = next((p for p in all_pairs if (p["high"], p["low"]) == forced), None)
        if best is None:
            sys.exit(f"--pair {' '.join(forced)}: not a measured high and low candidate")
        best = {**best, "forced": True}
    print(f"{path.name}: {len(cands)} candidates measured on judge_all, both judges x 4 shells")
    for c in sorted(cands.values(), key=lambda c: c["candidate"]):
        print(f"  {c['candidate']}: measured " + " ".join(f"{d} {c['measured'][d]:.0f}" for d in P.DOMAINS)
              + "  predicted " + " ".join(f"{d} {c['predicted'][d]:.0f}" for d in P.DOMAINS))
    print("  pairs (gap on O/C/N, error on all ten):")
    for p in sorted(all_pairs, key=lambda p: (p["gap"], p["error"])):
        print(f"    {p['high']}-{p['low']}: gap {p['gap']:4.1f}  error {p['error']:4.1f}"
              + ("  <- chosen" if p is best else ""))
    rule = f"smallest O/C/N gap within {TOLERANCE}, then smallest error"
    if forced:
        rule = (f"forced --pair {' '.join(forced)}" + (f": {args.note}" if args.note else "")
                + f"; the rule's pick was {rule_pick['high']}-{rule_pick['low']}")
    out = {"source": str(path), "rule": rule, **best,
           "partner_high": cands[best["high"]], "partner_low": cands[best["low"]], "pairs": all_pairs}
    (HERE / args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"{args.out}: {best['high']} and {best['low']}")


if __name__ == "__main__":
    main()
