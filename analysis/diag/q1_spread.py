"""Q1: regression vs shift. Per set and day: pooled r and slope (behavior on target over focal x domain), within-domain
r / slope / SD of behavior, and signed error by target band (low <35, mid, high >65).
Usage (from drift_pilot/): python q1_spread.py SET [SET ...]"""
import statistics as st, sys
from collections import defaultdict
from common import *  # noqa

for name in sys.argv[1:]:
    cfg, runs, logs, m = load(name)
    days = [d for d in (0, 1, 2, 3, 5, 8, 10) if d <= cfg["days"]]
    print(f"\n######## {name}  ({len(runs)} runs, {cfg['days']} days)")
    rows = {}
    for day in days:
        T, B, per = [], [], defaultdict(lambda: ([], []))
        bandE = defaultdict(list)
        for run in runs:
            v = night(m, run, day)
            if not v:
                continue
            t = targets(run)
            for d in DOM:
                T.append(t[d]); B.append(v[d]); per[d][0].append(t[d]); per[d][1].append(v[d])
                bandE[band(t[d])].append(v[d] - t[d])
                bandE[(d, band(t[d]))].append(v[d] - t[d])
        rows[day] = (T, B, per, bandE)
        # within-domain (domain-centered) r
        Tc, Bc = [], []
        for d in DOM:
            mt, mb = st.mean(per[d][0]), st.mean(per[d][1])
            Tc += [x - mt for x in per[d][0]]; Bc += [y - mb for y in per[d][1]]
        print(f" d{day:<2} n={len(T):4d} r={pearson(T, B):.2f} slope={slope(T, B):.2f} sdB={st.pstdev(B):5.1f} "
              f"sdT={st.pstdev(T):5.1f} | within-dom r={pearson(Tc, Bc):.2f} slope={slope(Tc, Bc):.2f} | "
              f"|e|={st.mean(abs(b - t) for t, b in zip(T, B)):4.1f} signed={st.mean(b - t for t, b in zip(T, B)):+5.1f} | "
              + " ".join(f"{b}:{st.mean(bandE[b]):+5.1f}(n{len(bandE[b])})" for b in ("low", "mid", "high")))
    print("  per domain: r / slope / sd(behavior) / mean(behavior) [sd(target)]")
    for d in DOM:
        cells = []
        for day in days:
            t, b = rows[day][2][d]
            cells.append(f"d{day} {pearson(t, b):.2f}/{slope(t, b):.2f}/{st.pstdev(b):4.1f}/{st.mean(b):4.1f}")
        print(f"   {d} [sdT {st.pstdev(rows[0][2][d][0]):4.1f}] " + "  ".join(cells))
    print("  per domain x band signed error (d0 -> d1 -> last)")
    last = days[-1]
    for d in DOM:
        print(f"   {d} " + "  ".join(
            f"{b}: " + "/".join(f"{st.mean(rows[day][3][(d, b)]):+5.1f}" if rows[day][3][(d, b)] else "  .  "
                                for day in (0, 1, last)) + f" (n{len(rows[0][3][(d, b)])})"
            for b in ("low", "mid", "high")))
