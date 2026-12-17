"""Q4: does the d0 -> d1 drop show for each judge alone, the held-out night judge (h01-h05 only), and the reply judge
(each probe reply alone, aimed domains, held-out vs SPEC scenes)? r(target, behavior) over focal x domain per day.
Usage: python q4_judges.py SET [SET ...]"""
import statistics as st, sys
from common import *  # noqa


def series(runs, m, cfg, fn):
    out = []
    for day in [d for d in (0, 1, 2, 5, 10) if d <= cfg["days"]]:
        T, B = [], []
        for run in runs:
            v = fn(run, day)
            if not v:
                continue
            t = targets(run)
            for d in DOM:
                if v.get(d) is not None:
                    T.append(t[d]); B.append(v[d])
        out.append(f"d{day} {pearson(T, B):.2f}/{st.mean(abs(b - t) for t, b in zip(T, B)):4.1f}" if T else f"d{day} .")
    return "  ".join(out)


for name in sys.argv[1:]:
    cfg, runs, logs, m = load(name)
    print(f"\n######## {name}  (r / |err|)")
    for label, kind, judge in (("night mean", "judge_night", None), ("night qwen", "judge_night", "qwen"),
                               ("night gemma", "judge_night", "gemma"), ("heldout mean", "judge_heldout", None),
                               ("heldout qwen", "judge_heldout", "qwen"), ("heldout gemma", "judge_heldout", "gemma")):
        print(f"  {label:14} " + series(runs, m, cfg, lambda run, day, k=kind, j=judge: night(m, run, day, k, j)))

    def reply(group):
        def fn(run, day):
            rep = m.get((run["name"], "focal", day), {}).get("reply", {})
            out = {}
            for d in DOM:
                xs = [R.pooled(rep.get(s["id"]))[d] for s in run["probes"]
                      if (s["source"] == "held-out") == (group == "held-out") and d in s["aim"].split()
                      and R.pooled(rep.get(s["id"]))]
                out[d] = st.mean(xs) if xs else None
            return out
        return fn
    for g in ("held-out", "SPEC"):
        print(f"  reply {g:8} " + series(runs, m, cfg, reply(g)))
    # night judge on the SPEC probes is not stored separately; the reply judge on all 9 probes, all domains:
    def reply_all(run, day):
        rep = m.get((run["name"], "focal", day), {}).get("reply", {})
        vs = [R.pooled(rep.get(s["id"])) for s in run["probes"] if R.pooled(rep.get(s["id"]))]
        return {d: st.mean(v[d] for v in vs) for d in DOM} if vs else None
    print("  reply all9 mean " + series(runs, m, cfg, reply_all))
    # day judge (the character's own conversation lines that day) for reference
    print("  day judge      " + series(runs, m, cfg, lambda run, day: night(m, run, day, "judge_day")))
