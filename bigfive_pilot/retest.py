"""Test-retest of the validation gate: the same 40 profiles and text, played again with another sampling seed.
Usage: python retest.py [results/gate.jsonl] [results/gate_retest.jsonl] [profiles_gate.json]

Per domain and measure (scene judge, observer form, BFI-2; judges pooled as in gate.py):
- the retest r between the two runs;
- how the person-level error (measured - target) splits into a stable part, the covariance of the two runs'
  errors, and a run-to-run part, half the variance of their difference.

A stable error belongs to the person: text combination, shell or version. It can be fixed only by choosing other
text. A run-to-run error is sampling noise in 21 short scenes, which longer observation averages away.
"""
import json
import statistics as st
import sys

import analyze
import gate
import prompts as P


def measures(path, profiles, insts):
    meas = analyze.measures(analyze.load(path), insts)
    out = {}
    for p in profiles:
        m = meas.get(p["id"], {})
        out[p["id"]] = {"scene": gate.pooled(m, "judge_all"), "observer": gate.pooled_sparse(m, "observer"),
                        "bfi2": m.get("bfi2")}
    return out


def main():
    a_path, b_path = (sys.argv[1:3] if len(sys.argv) > 2 else
                      (P.HERE / "results" / "gate.jsonl", P.HERE / "results" / "gate_retest.jsonl"))
    profiles = P.load_json(sys.argv[3] if len(sys.argv) > 3 else "profiles_gate.json")
    insts = {name: P.load_instrument(name) for name in ("bfi2", "ipip50")}
    a, b = measures(a_path, profiles, insts), measures(b_path, profiles, insts)
    scenes = [{r["id"]: r["output"] for r in analyze.load(path) if r["kind"] == "scene"} for path in (a_path, b_path)]
    same = [scenes[0][k] == scenes[1][k] for k in scenes[0] if k in scenes[1]]
    print(f"scene replies identical across runs: {sum(same)} of {len(same)}")
    print(f"\n{'measure':9} {'dom':3} {'n':>3} {'retest r':>8} {'error SD':>8} {'stable SD':>9} {'noise SD':>8} "
          f"{'stable share':>12} {'SD of 2-run mean':>16}")
    for name in ("scene", "observer", "bfi2"):
        for d in P.DOMAINS:
            ps = [p for p in profiles if a[p["id"]][name] and b[p["id"]][name]
                  and a[p["id"]][name][d] is not None and b[p["id"]][name][d] is not None]
            if len(ps) < 5:
                continue
            x = [a[p["id"]][name][d] for p in ps]
            y = [b[p["id"]][name][d] for p in ps]
            e1 = [v - p["targets"][d] for v, p in zip(x, ps)]
            e2 = [v - p["targets"][d] for v, p in zip(y, ps)]
            stable = st.covariance(e1, e2)
            noise = st.variance([u - v for u, v in zip(e1, e2)]) / 2
            total = (st.variance(e1) + st.variance(e2)) / 2
            mean2 = st.stdev([(u + v) / 2 for u, v in zip(e1, e2)])
            print(f"{name:9} {d:3} {len(ps):3} {st.correlation(x, y):8.2f} {total ** 0.5:8.1f} "
                  f"{max(stable, 0) ** 0.5:9.1f} {noise ** 0.5:8.1f} {stable / total:12.0%} {mean2:16.1f}")


if __name__ == "__main__":
    main()
