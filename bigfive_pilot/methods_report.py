"""Persona methods compared on target error, the primary metric (2026-11-22).
Usage: python methods_report.py [--judges J[,J...]] [results ...]
       (default: results/methods_*.jsonl; profiles_methods.json; --judges qwen,gemma)

Per character model and method, over the 40 gate people (targets = percentiles):
- behavior: the scene judge on all 21 scenes, mean of the Qwen and Gemma judges. --judges picks others: --judges gptoss
  shows the evaluation-only third judge alone (calib.EVAL_JUDGES), which never picked training data, so its numbers
  are reported apart from the two judges that did; a profile counts only when every listed judge rated it;
- r with the target, mean |error|, and the mean signed error (measured - target) for targets below 35 and above 65
  (the gate's bias bands; the bar is +-10);
- self-report: the BFI-2 percentile, the same statistics (r and |error|), where the model filled it in.
The "none" arm has no trait text, so it shows the model's default against the targets.
"""
import argparse
import statistics as st
from collections import defaultdict
from pathlib import Path

import analyze
import calib
import prompts as P


def scene(m, d, judges=calib.JUDGES):
    """The mean of the judges' scene judge (all scenes) on domain d; None unless every judge rated the profile."""
    vals = [m[f"judge_all_{j}"][d] for j in judges if f"judge_all_{j}" in m]
    return st.mean(vals) if len(vals) == len(judges) else None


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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="*", type=Path)
    ap.add_argument("--judges", default=",".join(calib.JUDGES), help="comma-separated judges whose mean is behavior")
    args = ap.parse_args()
    judges = tuple(args.judges.split(","))
    if set(judges) - set(calib.JUDGES + calib.EVAL_JUDGES):
        ap.error(f"--judges: unknown {sorted(set(judges) - set(calib.JUDGES + calib.EVAL_JUDGES))}")
    label = ("mean of 2 judges" if judges == calib.JUDGES else f"judge {judges[0]} alone" if len(judges) == 1
             else f"mean of {', '.join(judges)}")
    paths = args.results or sorted((P.HERE / "results").glob("methods_*.jsonl"))
    profiles = P.load_json("profiles_methods.json")
    insts = {n: P.load_instrument(n) for n in ("bfi2", "ipip50")}
    order = ["calibrated", "num", "adj", "personallm", "items", "none"]
    for path in paths:
        meas = analyze.measures(analyze.load(path), insts)
        by = defaultdict(list)
        for p in profiles:
            if p["id"] in meas:
                by[p["method"]].append(p)
        print(f"\n== {path.name}  (behavior = scene judge, {label}; self = BFI-2)")
        print(f"  {'method':<11}{'n':>4}  {'r':>5} {'|err|':>6} {'bias<35':>8} {'bias>65':>8}   per-domain r (O C E A N)"
              f"            {'self r':>6} {'self|err|':>9}")
        for meth in [m for m in order if m in by] + sorted(set(by) - set(order)):
            ps = by[meth]
            beh = [(p["targets"][d], scene(meas[p["id"]], d, judges)) for p in ps for d in P.DOMAINS
                   if scene(meas[p["id"]], d, judges) is not None]
            per = [stats([(p["targets"][d], scene(meas[p["id"]], d, judges)) for p in ps
                          if scene(meas[p["id"]], d, judges) is not None])[0] for d in P.DOMAINS]
            self_ = [(p["targets"][d], meas[p["id"]]["bfi2"][d]) for p in ps if "bfi2" in meas[p["id"]]
                     for d in P.DOMAINS]
            r, err, lo, hi = stats(beh)
            sr, serr, _, _ = stats(self_)
            n = sum(any(scene(meas[p["id"]], d, judges) is not None for d in P.DOMAINS) for p in ps)  # rated
            print(f"  {meth:<11}{n:>4}  {r:5.2f} {err:6.1f} {lo:+8.1f} {hi:+8.1f}   "
                  + " ".join(f"{x:5.2f}" for x in per) + f"   {sr:6.2f} {serr:9.1f}")


if __name__ == "__main__":
    main()
