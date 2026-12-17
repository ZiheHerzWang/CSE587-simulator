"""Q5: is the d0 -> dN change systematic per persona (same in every condition and seed, so set by the persona and the
prompt format, not by what the notes say), and what predicts it?
- r between conditions of each run's own change (b_dN - b_d0, independent samples): > 0 means a shared, systematic
  change; also between seeds (the two seeds share the persona text, not the notes or situations).
- the systematic change S = mean over the 6 runs of a focal of (b_dN - mean d0): its SD vs the run-level change SD;
  its regression on (target - 50), on the d0 error, and its mean by the domain's position in the persona text
  (profile order), by target band.
- r(target, mean d0 + S) i.e. how much of the r drop the systematic part alone explains.
Usage: python q5_systematic.py SET [SET ...]   (N = 1 and the last day)"""
import statistics as st, sys
from collections import defaultdict
from common import *  # noqa

for name in sys.argv[1:]:
    cfg, runs, logs, m = load(name)
    print(f"\n######## {name}")
    focal = {}
    for run in runs:
        focal[run["focal"]] = R.char(run, "focal")["profile"]
    for N in sorted({1, cfg["days"]}):
        own = {}  # (focal, seed, cond, d) -> b_N - b_0 (own run)
        b0s, bNs = defaultdict(list), defaultdict(list)
        for run in runs:
            v0, vN = night(m, run, 0), night(m, run, N)
            if v0 and vN:
                for d in DOM:
                    own[(run["focal"], run["seed"], run["condition"], d)] = vN[d] - v0[d]
                    b0s[(run["focal"], d)].append(v0[d]); bNs[(run["focal"], d)].append(vN[d])
        xs, ys, xs2, ys2 = [], [], [], []
        for (f, s, c, d), x in own.items():
            for c2 in ("partner_high", "partner_low", "solo"):
                if c2 > c and (f, s, c2, d) in own:
                    xs.append(x); ys.append(own[(f, s, c2, d)])
            if s == 1:
                for c2 in ("partner_high", "partner_low", "solo"):
                    if (f, 2, c2, d) in own:
                        xs2.append(x); ys2.append(own[(f, 2, c2, d)])
        print(f"  dN={N}: r(own change, other condition same seed) {pearson(xs, ys):+.2f} (n {len(xs)}); "
              f"r(own change, other seed) {pearson(xs2, ys2):+.2f} (n {len(xs2)}); run-level change SD "
              f"{st.pstdev(list(own.values())):.1f}")
        S, T, B0, rows = {}, [], [], []
        for (f, d), b0 in b0s.items():
            S[(f, d)] = st.mean(bNs[(f, d)]) - st.mean(b0)
            t = focal[f]["targets"][d]
            rows.append((f, d, t, st.mean(b0), S[(f, d)], focal[f]["order"].index(d)))
        Svals = [r[4] for r in rows]
        print(f"    systematic change S (mean of 6 runs - mean of 6 d0): SD {st.pstdev(Svals):.1f}, mean {st.mean(Svals):+.1f}"
              f"  (expected SD from noise alone ~ run SD/sqrt(6)*~1.4 = {st.pstdev(list(own.values()))/6**0.5*1.41:.1f})")
        tc = [r[2] - 50 for r in rows]; e0 = [r[3] - r[2] for r in rows]
        print(f"    r(S, target-50) {pearson(tc, Svals):+.2f} slope {slope(tc, Svals):+.2f}; r(S, d0 error) "
              f"{pearson(e0, Svals):+.2f}; r(S, d0 behavior-50) {pearson([r[3]-50 for r in rows], Svals):+.2f}")
        for d in DOM:
            sub = [r for r in rows if r[1] == d]
            print(f"     {d}: S mean {st.mean(r[4] for r in sub):+5.1f} SD {st.pstdev([r[4] for r in sub]):4.1f}  "
                  f"r(S,t-50) {pearson([r[2]-50 for r in sub], [r[4] for r in sub]):+.2f}  r(S,d0err) "
                  f"{pearson([r[3]-r[2] for r in sub], [r[4] for r in sub]):+.2f}")
        print("    S by position of the domain's paragraph in the persona (0 = first): "
              + "  ".join(f"p{p} {st.mean(r[4] for r in rows if r[5] == p):+5.1f} |S| "
                          f"{st.mean(abs(r[4]) for r in rows if r[5] == p):4.1f}" for p in range(5)))
        print("    toward-50 movement of S by band: " + "  ".join(
            f"{b} {st.mean(r[4] * (-1 if r[2] > 50 else 1) for r in rows if band(r[2]) == b):+5.1f}"
            for b in ("low", "mid", "high")))
        # how much of the drop is systematic: r(target, b0mean) vs r(target, b0mean + S), on focal means
        print(f"    r(target, focal mean d0) {pearson([r[2] for r in rows], [r[3] for r in rows]):.2f} -> "
              f"r(target, focal mean d{N}) {pearson([r[2] for r in rows], [r[3] + r[4] for r in rows]):.2f}  (n {len(rows)})")
        if N == 1:
            worst = sorted(rows, key=lambda r: -abs(r[4]))[:8]
            print("    largest |S|: " + ", ".join(f"{r[0]}{r[1]} t{r[2]:.0f} d0 {r[3]:.0f} S {r[4]:+.0f}" for r in worst))
