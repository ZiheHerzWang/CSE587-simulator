"""Q1c: how much of the d0 -> d1 r drop is the slope (compression) vs added target-unrelated variance?
Counterfactual r at d1 with the slope restored to d0's: b' = b1 + (slope0 - slope1) * (t - mean t).
Also var decomposition: target-explained variance (slope^2 var t) and residual variance per day.
Usage: python q10_decomp.py SET [SET ...]"""
import statistics as st, sys
from common import *  # noqa
for name in sys.argv[1:]:
    cfg, runs, logs, m = load(name)
    out = {}
    for day in (0, 1, cfg["days"]):
        T, B = [], []
        for run in runs:
            v = night(m, run, day)
            if v:
                for d in DOM:
                    T.append(targets(run)[d]); B.append(v[d])
        out[day] = (T, B, slope(T, B))
    T0, B0, s0 = out[0]
    line = []
    for day in (0, 1, cfg["days"]):
        T, B, s = out[day]
        mt = st.mean(T)
        Bc = [b + (s0 - s) * (t - mt) for t, b in zip(T, B)]
        res = st.pvariance([b - s * (t - mt) for t, b in zip(T, B)])
        line.append(f"d{day}: r {pearson(T, B):.2f} slope {s:.2f} targetVar {s*s*st.pvariance(T):4.0f} residVar {res:4.0f}"
                    f" r(slope restored) {pearson(T, Bc):.2f}")
    print(f"{name:16} " + " | ".join(line))
