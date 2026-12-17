"""Q5c: judge-free check of persona conditioning. Word-set Jaccard (content words > 3 letters) between probe replies to
the same scene:
  same persona, d0 vs d0 (other condition, same seed: same prompt, independent samples)  -> sampling floor
  same persona, dN vs d0 (other condition)                                               -> context shift
  same persona, dN vs dN (other condition)
  different personas, same night (d0, dN), same condition and seed                        -> homogenization
  'persona specificity' = same-persona similarity minus different-persona similarity, per night.
Plus a bootstrap over focal (1000) of r(d0) - r(d1) on the night judge.
Usage: python q7_similarity.py SET [SET ...]"""
import random, re, statistics as st, sys
from collections import defaultdict
from common import *  # noqa

WORD = re.compile(r"[a-z']+")


def ws(t):
    return {w for w in WORD.findall(t.lower()) if len(w) > 3}


def jac(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


for name in sys.argv[1:]:
    cfg, runs, logs, m = load(name)
    pt, _ = probe_texts(cfg, runs)
    print(f"\n######## {name}")
    W = {k: ws(v["out"]) for k, v in pt.items() if k[1] == "focal"}
    byrun = {r["name"]: r for r in runs}
    conds = ("partner_high", "partner_low", "solo")
    scenes = [s["id"] for s in runs[0]["probes"]]
    focals = sorted({r["focal"] for r in runs})
    for N in sorted({1, cfg["days"]}):
        same00, sameN0, sameNN, diff0, diffN = [], [], [], [], []
        for f in focals:
            for seed in cfg["seeds"]:
                for i, c in enumerate(conds):
                    for c2 in conds[i + 1:]:
                        a, b = f"{f}_{c}_s{seed}", f"{f}_{c2}_s{seed}"
                        for s in scenes:
                            k = [(a, "focal", 0, s), (b, "focal", 0, s), (a, "focal", N, s), (b, "focal", N, s)]
                            if all(x in W for x in k):
                                same00.append(jac(W[k[0]], W[k[1]]))
                                sameN0.append(jac(W[k[2]], W[k[1]]))
                                sameNN.append(jac(W[k[2]], W[k[3]]))
        rng = random.Random(0)
        for _ in range(3000):
            f, g = rng.sample(focals, 2)
            c, seed, s = rng.choice(conds), rng.choice(cfg["seeds"]), rng.choice(scenes)
            a, b = f"{f}_{c}_s{seed}", f"{g}_{c}_s{seed}"
            for day, out in ((0, diff0), (N, diffN)):
                if (a, "focal", day, s) in W and (b, "focal", day, s) in W:
                    out.append(jac(W[(a, "focal", day, s)], W[(b, "focal", day, s)]))
        print(f"  N={N}: same persona d0xd0 {st.mean(same00):.3f}  d{N}xd0 {st.mean(sameN0):.3f}  d{N}xd{N} "
              f"{st.mean(sameNN):.3f} | different personas d0 {st.mean(diff0):.3f} d{N} {st.mean(diffN):.3f} | "
              f"specificity d0 {st.mean(same00) - st.mean(diff0):.3f} d{N} {st.mean(sameNN) - st.mean(diffN):.3f}")
    # bootstrap over focal of r(d0) - r(d1)
    cells = defaultdict(list)
    for run in runs:
        for day in (0, 1):
            v = night(m, run, day)
            if v:
                for d in DOM:
                    cells[(run["focal"], day)].append((targets(run)[d], v[d]))
    rng = random.Random(1)
    diffs = []
    for _ in range(1000):
        pick = [rng.choice(focals) for _ in focals]
        r0 = pearson(*zip(*[x for f in pick for x in cells[(f, 0)]]))
        r1 = pearson(*zip(*[x for f in pick for x in cells[(f, 1)]]))
        diffs.append(r0 - r1)
    diffs.sort()
    print(f"  r(d0) - r(d1): {st.mean(diffs):+.3f} [95% {diffs[25]:+.3f}, {diffs[974]:+.3f}]")
    # per-focal r over its 5 domains x 6 runs, d0 vs d1
    per = []
    for f in focals:
        r0 = pearson(*zip(*cells[(f, 0)])); r1 = pearson(*zip(*cells[(f, 1)]))
        per.append((r0 - r1, f))
    per.sort()
    print(f"  per-focal r drop (within-focal r over 5 domains x 6 runs): median {st.median(x for x, _ in per):+.2f}; "
          f"focals with a drop > .05: {sum(x > .05 for x, _ in per)}/{len(per)}; biggest: "
          + ", ".join(f"{f} {x:+.2f}" for x, f in per[-4:]))
