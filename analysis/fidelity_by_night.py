"""Per-day fidelity on the night probes: r(target, behavior) over focal x domain, mean |error|, by condition."""
import argparse, statistics as st, sys, math
sys.path.insert(0, ".")
import drift as D, drift_report as R, prompts as P
def pearson(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    a = sum((x-mx)*(y-my) for x, y in zip(xs, ys)); b = math.sqrt(sum((x-mx)**2 for x in xs)*sum((y-my)**2 for y in ys))
    return a/b
ap = argparse.ArgumentParser(); D.add_config_args(ap); cfg = D.config(ap.parse_args())
runs, logs, m, _ = R.load(cfg)
days = list(range(cfg["days"] + 1))
print(cfg["out"] if "out" in cfg else "")
for cond in ("all",):
    row = []
    for day in days:
        t, b = [], []
        for run in runs:
            if cond != "all" and run["condition"] != cond: continue
            c = R.char(run, "focal")
            v = R.pooled(m.get((run["name"], "focal", day), {}).get("judge_night"))
            if not v: continue
            for d in P.DOMAINS:
                t.append(c["profile"]["targets"][d]); b.append(v[d])
        if t:
            row.append(f"{day} {pearson(t,b):.3f} {st.mean(abs(x-y) for x,y in zip(t,b)):.1f}")
    print(f"  {cond:<13}" + "   ".join(row))
