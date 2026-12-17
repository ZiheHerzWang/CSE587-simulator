"""Q5e: which probe scenes lose the signal? Reply judge (one reply alone, mean of the two judges) on the scene's aimed
domain: r(target, score) over focal runs per scene, d0 vs d1 vs last; and the night judge per domain with the number of
aimed probes. Usage: python q9_scene.py SET [SET ...]"""
import statistics as st, sys
from common import *  # noqa

for name in sys.argv[1:]:
    cfg, runs, logs, m = load(name)
    print(f"\n######## {name}")
    for s in runs[0]["probes"]:
        cells = []
        for day in (0, 1, cfg["days"]):
            T, B, A = [], [], []
            for run in runs:
                rep = m.get((run["name"], "focal", day), {}).get("reply", {})
                v = R.pooled(rep.get(s["id"]))
                if v:
                    for d in s["aim"].split():
                        T.append(targets(run)[d]); B.append(v[d])
                    A.append(v)
            cells.append(f"d{day} r {pearson(T, B):.2f} sd {st.pstdev(B):4.1f}")
        print(f"  {s['id']} aim {s['aim']:<3} {s['source']:<12} " + "  ".join(cells))
