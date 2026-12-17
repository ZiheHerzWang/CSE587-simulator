"""Q5d: do the fine-tuned models, once notes are in the prompt, move back toward the base OLMo's behavior for the same
persona? For each focal x domain: gap = base olmo3 mean d0 - fine-tuned mean d0 (where the base would pull);
S = fine-tuned mean night N - fine-tuned mean d0 (means over the focal's 6 runs). r(S, gap) and the slope; also
r(S, target - 50) for comparison, and a two-predictor least squares S ~ gap + (t-50).
Usage: python q8_revert.py SET [SET ...]"""
import statistics as st, sys
from collections import defaultdict
from common import *  # noqa


def means(runs, m, day, seed=None):
    acc = defaultdict(list)
    for run in runs:
        if seed is not None and run["seed"] != seed:
            continue
        v = night(m, run, day)
        if v:
            for d in DOM:
                acc[(run["focal"], d)].append(v[d])
    return {k: st.mean(v) for k, v in acc.items()}


def ols2(x1, x2, y):
    import numpy as np
    X = np.column_stack([np.ones(len(y)), x1, x2])
    b, *_ = np.linalg.lstsq(X, np.array(y), rcond=None)
    return b


_, bruns, _, bm = load("olmo3")
base0 = means(bruns, bm, 0)
tg = {(r["focal"], d): targets(r)[d] for r in bruns for d in DOM}
for name in sys.argv[1:]:
    cfg, runs, logs, m = load(name)
    f0 = means(runs, m, 0)
    print(f"\n######## {name}")
    for N in sorted({1, 2, cfg["days"]}):
        fN = means(runs, m, N)
        keys = [k for k in f0 if k in fN and k in base0]
        gap = [base0[k] - f0[k] for k in keys]
        S = [fN[k] - f0[k] for k in keys]
        tc = [tg[k] - 50 for k in keys]
        b = ols2(gap, tc, S)
        per = "  ".join(f"{d} {pearson([g for g, k in zip(gap, keys) if k[1] == d], [s for s, k in zip(S, keys) if k[1] == d]):+.2f}"
                        for d in DOM)
        # split-sample: gap from one seed's d0 nights, S from the other seed's runs (independent d0 noise)
        xs, ys, zs = [], [], []
        for sg, ss in ((1, 2), (2, 1)):
            g0, b0s = means(runs, m, 0, sg), means(bruns, bm, 0, sg)
            s0, sN = means(runs, m, 0, ss), means(runs, m, N, ss)
            for k in keys:
                if k in g0 and k in b0s and k in s0 and k in sN:
                    xs.append(b0s[k] - g0[k]); ys.append(sN[k] - s0[k]); zs.append(tg[k] - 50)
        b2 = ols2(xs, zs, ys)
        print(f"  N={N} split-seed: r(S, base gap) {pearson(xs, ys):+.2f} | S ~ {b2[1]:+.3f} gap {b2[2]:+.3f} (t-50)"
              + " | per domain: " + "  ".join(f"{d} {pearson([x for x, k in zip(xs, keys + keys) if k[1] == d], [y for y, k in zip(ys, keys + keys) if k[1] == d]):+.2f}" for d in DOM))
        print(f"  N={N}: r(S, base gap) {pearson(gap, S):+.2f} slope {slope(gap, S):+.3f} | r(S, t-50) "
              f"{pearson(tc, S):+.2f} | S ~ {b[1]:+.3f} gap {b[2]:+.3f} (t-50) | per domain r(S,gap): {per}")
