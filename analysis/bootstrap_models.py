"""Bootstrap over focal personas: rec1 - r1 in r(target, behavior) at days 0, 5, 10 and in the change d10 - d0."""
import sys, random, statistics as st, math
sys.path.insert(0, ".")
import drift as D, drift_report as R, prompts as P
def pearson(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    a = sum((x-mx)*(y-my) for x, y in zip(xs, ys)); b = math.sqrt(sum((x-mx)**2 for x in xs)*sum((y-my)**2 for y in ys))
    return a/b
def points(out, k):
    argv = ["--config", "pilot", "--days", "10", "--out", out, "--partners", "partners_olmo3_dpo.json", "--notes", "facts", "--persona-last"] + (["--memory-k", "3"] if k else [])
    import argparse; ap = argparse.ArgumentParser(); D.add_config_args(ap); cfg = D.config(ap.parse_args(argv))
    runs, logs, m, _ = R.load(cfg)
    pts = {}  # (focal, day) -> [(t, b)]
    for run in runs:
        c = R.char(run, "focal")
        for day in (0, 5, 10):
            v = R.pooled(m.get((run["name"], "focal", day), {}).get("judge_night"))
            if v:
                pts.setdefault((run["focal"], day), []).extend((c["profile"]["targets"][d], v[d]) for d in P.DOMAINS)
    return pts
def rr(pts, foc, day):
    xs = [p for f in foc for p in pts.get((f, day), [])]
    return pearson([a for a, _ in xs], [b for _, b in xs])
PAIRS = [("r2", "dpo"), ("rec1", "r2"), ("rec1", "dpo")]
for k in (0, 1):
  for hi, lo in PAIRS:
      a = points(f"results/long_{lo}_" + ("k3" if k else "combo"), k); b = points(f"results/long_{hi}_" + ("k3" if k else "combo"), k)
      print(f"{hi} - {lo}:", end=" ")
      focal = sorted({f for f, _ in a}); rng = random.Random(0)
      stats = {"d0": [], "d5": [], "d10": [], "chg": []}
      def stat(fs):
          o = {d: rr(b, fs, int(d[1:])) - rr(a, fs, int(d[1:])) for d in ("d0", "d5", "d10")}
          o["chg"] = (rr(b, fs, 10) - rr(b, fs, 0)) - (rr(a, fs, 10) - rr(a, fs, 0)); return o
      pt = stat(focal)
      for _ in range(2000):
          fs = [rng.choice(focal) for _ in focal]
          for kk, v in stat(fs).items(): stats[kk].append(v)
      print("k3" if k else "combo", " ".join(f"{kk}: {pt[kk]:+.3f} [{sorted(v)[50]:+.3f}, {sorted(v)[1949]:+.3f}]" for kk, v in stats.items()))
