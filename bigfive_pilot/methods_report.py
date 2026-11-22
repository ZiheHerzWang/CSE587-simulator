"""Persona methods compared on target error, the primary metric (2026-11-22).
Usage: python methods_report.py [results ...]   (default: results/methods_*.jsonl; profiles_methods.json)

Per character model and method, over the 40 gate people (targets = percentiles):
- behavior: the scene judge on all 21 scenes, mean of the Qwen and Gemma judges;
- r with the target, mean |error|, and the mean signed error (measured - target) for targets below 35 and above 65
  (the gate's bias bands; the bar is +-10);
- self-report: the BFI-2 percentile, the same statistics (r and |error|), where the model filled it in.
The "none" arm has no trait text, so it shows the model's default against the targets.
"""
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import analyze
import prompts as P


def scene(m, d):
    vals = [m[k][d] for k in ("judge_all_qwen", "judge_all_gemma") if k in m]
    return st.mean(vals) if len(vals) == 2 else None


def stats(pairs):
    """pairs [(target, measured)] -> r, mean |err|, bias low, bias high."""
    if len(pairs) < 3:
        return [float("nan")] * 4
    t, m = zip(*pairs)
    low = [b - a for a, b in pairs if a < 35]
    high = [b - a for a, b in pairs if a > 65]
    mean = lambda xs: st.mean(xs) if xs else float("nan")
    return [analyze.r(t, m), mean([abs(b - a) for a, b in pairs]), mean(low), mean(high)]


def main():
    paths = [Path(a) for a in sys.argv[1:]] or sorted((P.HERE / "results").glob("methods_*.jsonl"))
    profiles = P.load_json("profiles_methods.json")
    insts = {n: P.load_instrument(n) for n in ("bfi2", "ipip50")}
    order = ["calibrated", "num", "adj", "personallm", "items", "none"]
    for path in paths:
        meas = analyze.measures(analyze.load(path), insts)
        by = defaultdict(list)
        for p in profiles:
            if p["id"] in meas:
                by[p["method"]].append(p)
        print(f"\n== {path.name}  (behavior = scene judge, mean of 2 judges; self = BFI-2)")
        print(f"  {'method':<11}{'n':>4}  {'r':>5} {'|err|':>6} {'bias<35':>8} {'bias>65':>8}   per-domain r (O C E A N)"
              f"            {'self r':>6} {'self|err|':>9}")
        for meth in [m for m in order if m in by] + sorted(set(by) - set(order)):
            ps = by[meth]
            beh = [(p["targets"][d], scene(meas[p["id"]], d)) for p in ps for d in P.DOMAINS
                   if scene(meas[p["id"]], d) is not None]
            per = [stats([(p["targets"][d], scene(meas[p["id"]], d)) for p in ps
                          if scene(meas[p["id"]], d) is not None])[0] for d in P.DOMAINS]
            self_ = [(p["targets"][d], meas[p["id"]]["bfi2"][d]) for p in ps if "bfi2" in meas[p["id"]]
                     for d in P.DOMAINS]
            r, err, lo, hi = stats(beh)
            sr, serr, _, _ = stats(self_)
            print(f"  {meth:<11}{len(ps):>4}  {r:5.2f} {err:6.1f} {lo:+8.1f} {hi:+8.1f}   "
                  + " ".join(f"{x:5.2f}" for x in per) + f"   {sr:6.2f} {serr:9.1f}")


if __name__ == "__main__":
    main()
