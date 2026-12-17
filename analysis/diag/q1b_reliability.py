"""Q1b: is the extra post-d0 variance sample noise, or a run-specific (note-driven) deviation? Residual = behavior minus
target minus the domain's mean error that day (so a common shift is removed). Correlations of residuals over focal x
domain cells:
  d0 x d0'   two conditions' day-0 nights (same prompt, independent samples): the persona-stable part at d0
  d1 x d1'   two conditions' day-1 nights (different notes)
  d0 x d1    same run
  d1 x d5    same run (persistent run-specific deviation if > d1 x d1')
  d5 x d5'   two conditions' day-5 nights
Also r(target, mean of the 3 day-0 nights) (noise-averaged ceiling) vs single-night r, and the residual SD per day.
Usage: python q1b_reliability.py SET [SET ...]"""
import statistics as st, sys
from collections import defaultdict
from common import *  # noqa

for name in sys.argv[1:]:
    cfg, runs, logs, m = load(name)
    last = 5 if cfg["days"] >= 5 else cfg["days"]
    days = sorted({0, 1, 2, last, cfg["days"]})
    res = {}
    for day in days:
        errs = defaultdict(list)
        for run in runs:
            v = night(m, run, day)
            if v:
                for d in DOM:
                    errs[d].append(v[d] - targets(run)[d])
        mean_err = {d: st.mean(errs[d]) for d in DOM}
        for run in runs:
            v = night(m, run, day)
            if v:
                for d in DOM:
                    res[(run["focal"], run["seed"], run["condition"], day, d)] = v[d] - targets(run)[d] - mean_err[d]
    conds = ("partner_high", "partner_low", "solo")

    def between(day_a, day_b, same_run):
        xs, ys = [], []
        for (f, s, c, day, d), x in res.items():
            if day != day_a:
                continue
            for c2 in conds:
                if (c2 == c) != same_run or (same_run and day_a == day_b):
                    continue
                if not same_run and c2 <= c:  # each pair once
                    continue
                y = res.get((f, s, c2, day_b, d))
                if y is not None:
                    xs.append(x); ys.append(y)
        return pearson(xs, ys), len(xs)
    print(f"\n######## {name}")
    print("  residual SD by day: " + "  ".join(
        f"d{day} {st.pstdev([x for k, x in res.items() if k[3] == day]):4.1f}" for day in days))
    for a, b, same in ((0, 0, False), (1, 1, False), (2, 2, False), (last, last, False), (0, 1, True), (0, last, True),
                       (1, 2, True), (1, last, True), (2, last, True), (0, 1, False), (1, last, False)):
        r, n = between(a, b, same)
        print(f"  resid r d{a} x d{b} {'same run ' if same else 'other cond'}: {r:+.2f} (n {n})")
    # noise-averaged d0: mean of the conditions' day-0 nights per focal-seed
    T, B, T1, B1 = [], [], [], []
    by = defaultdict(list)
    for run in runs:
        v = night(m, run, 0)
        if v:
            by[(run["focal"], run["seed"])].append((targets(run), v))
    for k, items in by.items():
        t = items[0][0]
        for d in DOM:
            T.append(t[d]); B.append(st.mean(v[d] for _, v in items))
    by1 = defaultdict(list)
    for run in runs:
        v = night(m, run, 1)
        if v:
            by1[(run["focal"], run["seed"])].append((targets(run), v))
    for k, items in by1.items():
        t = items[0][0]
        for d in DOM:
            T1.append(t[d]); B1.append(st.mean(v[d] for _, v in items))
    print(f"  r(target, mean of 3 conditions' night): d0 {pearson(T, B):.2f}  d1 {pearson(T1, B1):.2f}")
    # per-run mean over days 1..D (averages away night noise; keeps run-specific deviation)
    T2, B2 = [], []
    for run in runs:
        vs = [night(m, run, day) for day in range(1, cfg["days"] + 1)]
        vs = [v for v in vs if v]
        if vs:
            for d in DOM:
                T2.append(targets(run)[d]); B2.append(st.mean(v[d] for v in vs))
    print(f"  r(target, run mean over days 1..{cfg['days']}): {pearson(T2, B2):.2f}")
