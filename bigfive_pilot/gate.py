"""Validation gate (DESIGN.md, Gate). Usage: python gate.py [results/gate.jsonl] [profiles_gate.json]

Measures for the 40 fresh profiles (make_profiles_gate.py), per domain:
- the BFI-2 and IPIP percentiles;
- the scene judge on all scenes and on the held-out scenes, each as the mean of the two judge models;
- the judge-filled observer form (BFI-2 items with X for no evidence), the mean of the judge models that scored the
  domain;
- the story judge (the ceiling).

Criteria per domain:
- D10: BFI-2 r >= 0.70 with >= 90% of pairs in target order, and scene-judge r >= 0.50.
- Bias: mean signed error (measured - target) within +-10 for targets below 35 and above 65, separately, on BFI-2
  and on the scene judge.

Also shown: the error the mapping expected (its cell level minus the target). Measured minus expected is how far the
cells moved in fresh combinations.
"""
import statistics as st
import sys
from itertools import combinations

import analyze
import prompts as P

R_MIN = {"bfi2": 0.70, "scene": 0.50}
ORDER_MIN = 0.90
BIAS = 10


def pooled(meas, kind):
    """Mean of the two judge models' ratings, per domain, when both are present."""
    have = [meas[f"{kind}_{j}"] for j in ("qwen", "gemma") if f"{kind}_{j}" in meas]
    return {d: st.mean(m[d] for m in have) for d in P.DOMAINS} if len(have) == 2 else None


def pooled_sparse(meas, kind):
    """Like pooled, but a domain one judge left unscored (observer form) takes the other judge's value."""
    have = [meas[f"{kind}_{j}"] for j in ("qwen", "gemma") if f"{kind}_{j}" in meas]
    if not have:
        return None
    vals = {d: [m[d] for m in have if m[d] is not None] for d in P.DOMAINS}
    return {d: st.mean(v) if v else None for d, v in vals.items()}


def ordered(targets, values):
    """Share of profile pairs whose measured order matches the target order; ties in the measure count half."""
    hits = [1.0 if (t1 - t2) * (v1 - v2) > 0 else 0.5 if v1 == v2 else 0.0
            for (t1, v1), (t2, v2) in combinations(zip(targets, values), 2) if t1 != t2]
    return sum(hits) / len(hits)


def bias(targets, values, side):
    errs = [v - t for t, v in zip(targets, values) if (t < 35 if side == "low" else t > 65)]
    return (st.mean(errs), len(errs)) if errs else (float("nan"), 0)


def coverage(records, inst):
    """How much of the observer form the judges could answer: X share per facet, and the share of forms that scored
    each domain (at least 4 rated items with both keying directions)."""
    forms = [P.parse_observer(r["output"], inst) for r in records if r["kind"] == "observer"]
    if not forms:
        return
    print(f"\n== observer form coverage over {len(forms)} forms: X share per facet; domain scored")
    for d in P.DOMAINS:
        items = [i for i in inst["items"] if i["domain"] == d]
        facets = sorted({i["facet"] for i in items})
        x = {f: st.mean(a[i["n"]] is None for a in forms for i in items if i["facet"] == f) for f in facets}
        scored = st.mean(P.score_observer(a, inst)[d] is not None for a in forms)
        print(f"  {d}: " + "  ".join(f"{f} {v:.0%}" for f, v in x.items()) + f" | scored {scored:.0%}")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else P.HERE / "results" / "gate.jsonl"
    profiles = P.load_json(sys.argv[2] if len(sys.argv) > 2 else "profiles_gate.json")
    insts = {name: P.load_instrument(name) for name in ("bfi2", "ipip50")}
    records = analyze.load(path)
    meas = analyze.measures(records, insts)
    rows = {}
    for p in profiles:
        m = meas.get(p["id"], {})
        rows[p["id"]] = {"bfi2": m.get("bfi2"), "ipip50": m.get("ipip50"), "scene": pooled(m, "judge_all"),
                         "heldout": pooled(m, "judge_heldout"), "observer": pooled_sparse(m, "observer"),
                         "story": pooled(m, "story"),
                         "scene_qwen": m.get("judge_all_qwen"), "scene_gemma": m.get("judge_all_gemma")}
    names = ("bfi2", "ipip50", "scene", "scene_qwen", "scene_gemma", "heldout", "observer", "story")
    print(f"{path}: {sum(all(r[k] for k in ('bfi2', 'scene')) for r in rows.values())} of {len(profiles)} profiles "
          f"have BFI-2 and both scene judges")
    verdict = {}
    for d in P.DOMAINS:
        print(f"\n== {d}")
        print(f"  {'measure':12} {'r':>5} {'order':>6} {'bias<35':>12} {'bias>65':>12} {'mean|err|':>9}")
        for name in names:
            ps = [p for p in profiles if rows[p["id"]][name] and rows[p["id"]][name][d] is not None]
            if len(ps) < 3:
                continue
            t = [p["targets"][d] for p in ps]
            v = [rows[p["id"]][name][d] for p in ps]
            r, o = analyze.r(t, v), ordered(t, v)
            (bl, nl), (bh, nh) = bias(t, v, "low"), bias(t, v, "high")
            print(f"  {name:12} {r:5.2f} {o:6.0%} {bl:+7.1f} (n{nl:2}) {bh:+7.1f} (n{nh:2}) "
                  f"{st.mean(abs(a - b) for a, b in zip(t, v)):9.1f}" + (f"  ({len(ps)} profiles)" if len(ps) < len(profiles) else ""))
            if name in R_MIN:
                ok = r >= R_MIN[name] and abs(bl) <= BIAS and abs(bh) <= BIAS and (name != "bfi2" or o >= ORDER_MIN)
                verdict[(d, name)] = ok
        t = [p["targets"][d] for p in profiles]
        e = [p["expected"][d] for p in profiles]
        (bl, _), (bh, _) = bias(t, e, "low"), bias(t, e, "high")
        print(f"  {'(expected)':12} {analyze.r(t, e):5.2f} {ordered(t, e):6.0%} {bl:+7.1f}       {bh:+7.1f}")
    coverage(records, insts["bfi2"])
    print("\n== gate (D10 r and order, bias within ±10 on both sides)")
    for name in R_MIN:
        print(f"  {name:6} " + "  ".join(f"{d} {'pass' if verdict.get((d, name)) else 'FAIL'}" for d in P.DOMAINS))


if __name__ == "__main__":
    main()
