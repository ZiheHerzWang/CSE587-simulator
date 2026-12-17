"""Bootstrap over focal personas for any two ten-day drift sets (2026-12-16): r(target, behavior) on nights 0, 1, 5 and
10, the onset drop (night 1 - night 0) and the change to night 10, and their differences between the sets.
Usage (from drift_pilot/): python3 bootstrap_sets.py NAME_A "FLAGS_A" NAME_B "FLAGS_B" [gptoss]   (B - A is reported)
With gptoss, behavior is the held-out gpt-oss night judge (<set>/judges_gptoss.jsonl, bigfive_pilot/drift_judge3.py)
instead of the mean of Qwen and Gemma."""
import argparse, math, random, statistics as st, sys
sys.path.insert(0, ".")
import drift as D, drift_report as R, prompts as P

def pearson(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return a / math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))

def points(flags, judge=None):
    ap = argparse.ArgumentParser(); D.add_config_args(ap)
    cfg = D.config(ap.parse_args(["--config", "pilot", "--days", "10", *flags.split()]))
    runs, _, m, _ = R.load(cfg)
    g3 = {}
    if judge:
        for r in D.read_log(D.out_dir(cfg) / f"judges_{judge}.jsonl"):
            if r["valid"] and r["kind"] == "judge_night" and r["who"] == "focal":
                g3[(r["run"], r["day"])] = P.parse_judge(r["output"])
    pts = {}
    for run in runs:
        t = R.char(run, "focal")["profile"]["targets"]
        for day in (0, 1, 5, 10):
            v = g3.get((run["name"], day)) if judge else R.pooled(m.get((run["name"], "focal", day), {}).get("judge_night"))
            if v:
                pts.setdefault((run["focal"], day), []).extend((t[d], v[d]) for d in P.DOMAINS)
    return pts

def rr(pts, foc, day):
    xs = [p for f in foc for p in pts.get((f, day), [])]
    return pearson([a for a, _ in xs], [b for _, b in xs])

def stats(pts, foc):
    r = {d: rr(pts, foc, d) for d in (0, 1, 5, 10)}
    return {**{f"n{d}": r[d] for d in r}, "onset": r[1] - r[0], "to10": r[10] - r[0]}

na, fa, nb, fb = sys.argv[1:5]
judge = sys.argv[5] if len(sys.argv) > 5 else None
a, b = points(fa, judge), points(fb, judge)
focal = sorted({f for f, _ in a}); rng = random.Random(0)
pa, pb = stats(a, focal), stats(b, focal)
boot = {k: [] for k in pa}
for _ in range(2000):
    fs = [rng.choice(focal) for _ in focal]
    sa, sb = stats(a, fs), stats(b, fs)
    for k in boot:
        boot[k].append(sb[k] - sa[k])
print(f"{nb} - {na} (2,000 resamples over {len(focal)} focal personas; judge: {judge or 'qwen+gemma'})")
for k in pa:
    v = sorted(boot[k])
    print(f"  {k:<6} {na} {pa[k]:+.3f}  {nb} {pb[k]:+.3f}  diff {pb[k] - pa[k]:+.3f} [{v[50]:+.3f}, {v[1949]:+.3f}]")
