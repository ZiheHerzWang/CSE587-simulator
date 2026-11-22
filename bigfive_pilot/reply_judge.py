"""Per-reply judge check (2026-11-21, fine-tuning direction, step 2): can one scene reply, rated alone, serve as the
training signal for picking on-target replies (best-of-n SFT, DPO pairs)?

Usage:
  python reply_judge.py prepare   copy the valid scene replies of the gate, the gate retest and stage 3 into
                                  results/reply_*.jsonl (the original files and their versions files stay untouched)
  then on the GPUs: KINDS=judge_reply PHASES="judge:qwen judge:gemma" \
      RUNS="results/reply_gate.jsonl:profiles_gate.json results/reply_gate_retest.jsonl:profiles_gate.json \
            results/reply_s3.jsonl:profiles_s3.json" sbatch calib.slurm
  python reply_judge.py report    the tables below

The report, per judge (qwen, gemma, and their mean):
- evidence: share of reply ratings that move off the no-evidence 50, on the scenes aimed at the domain and on the
  others;
- aggregation: per character, the mean reply rating over all scenes and over the aimed scenes, against the scene
  judge that read all replies at once (judge_all), and against the target (gate) or the written step (stage 3);
- judges: Qwen against Gemma on single replies, aimed domains only;
- samples: the same persona and scene answered twice (gate vs retest, a new seed). Spread within a pair against the
  spread between personas shows how much a best-of-n pick has to choose from.
"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import analyze
import prompts as P

SETS = {"gate": ("results/gate.jsonl", "results/reply_gate.jsonl", "profiles_gate.json"),
        "gate_retest": ("results/gate_retest.jsonl", "results/reply_gate_retest.jsonl", "profiles_gate.json"),
        "s3": ("results/calib_s3.jsonl", "results/reply_s3.jsonl", "profiles_s3.json")}
JUDGES = ("qwen", "gemma")


def load(path):
    path = P.HERE / path
    return [json.loads(line) for line in path.open()] if path.exists() else []


def prepare():
    for name, (src, dst, _) in SETS.items():
        if (P.HERE / dst).exists():
            print(f"{dst} exists; left as is")
            continue
        scenes = [r for r in load(src) if r["kind"] == "scene" and r["valid"]]
        with (P.HERE / dst).open("w") as f:
            for r in scenes:
                f.write(json.dumps(r) + "\n")
        print(f"{dst}: {len(scenes)} scene replies from {src}")


def reply_scores(records):
    """{judge: {(profile, scene): {domain: rating}}}"""
    out = defaultdict(dict)
    for r in records:
        if r["kind"] == "judge_reply" and r["valid"]:
            out[r["judge"]][(r["profile"], r["scene"])] = P.parse_judge(r["output"])
    out["mean"] = {k: {d: (v[d] + out["gemma"][k][d]) / 2 for d in P.DOMAINS}
                   for k, v in out["qwen"].items() if k in out["gemma"]}
    return out


def char_level(records):
    """{judge: {profile: {domain: rating}}} from the scene judge on all replies."""
    out = defaultdict(dict)
    for r in records:
        if r["kind"] == "judge_all" and r["valid"]:
            out[r["judge"]][r["profile"]] = P.parse_judge(r["output"])
    out["mean"] = {p: {d: (v[d] + out["gemma"][p][d]) / 2 for d in P.DOMAINS}
                   for p, v in out["qwen"].items() if p in out["gemma"]}
    return out


def aggregate(scores, scenes, aimed):
    """{profile: {domain: mean reply rating}} over all scenes, or over the scenes aimed at the domain."""
    per = defaultdict(lambda: defaultdict(list))
    for (pid, sid), v in scores.items():
        for d in P.DOMAINS:
            if not aimed or d in scenes[sid]["aim"].split():
                per[pid][d].append(v[d])
    return {pid: {d: st.mean(xs) for d, xs in by.items() if xs} for pid, by in per.items()}


def truth(profile, d):
    """The gate's target percentile, or stage 3's written step on -4..4 (None for an omitted domain)."""
    if "targets" in profile:
        return profile["targets"][d]
    c = profile["cells"][d]
    return analyze.VALUE[c[0]] if c else None


def line(label, vals):
    return f"{label:<28}" + "".join(f"{v:>8.2f}" if v == v else f"{'-':>8}" for v in vals)


def report():
    scenes = {s["id"]: s for s in P.load_scenes()}
    for name, (src, dst, prof) in SETS.items():
        profiles = {p["id"]: p for p in P.load_json(prof)}
        replies, chars = reply_scores(load(dst)), char_level(load(src))
        n = len(replies["qwen"]), len(replies["gemma"])
        print(f"\n=== {name}: {n[0]} Qwen and {n[1]} Gemma reply ratings, {len(profiles)} profiles")
        if not replies["mean"]:
            continue
        print(f"{'':<28}" + "".join(f"{d:>8}" for d in P.DOMAINS))
        for judge in (*JUDGES, "mean"):
            sc = replies[judge]
            print(f"-- judge {judge}")
            for aimed in (True, False):
                share = [st.mean(v[d] != 50 for (pid, sid), v in sc.items()
                                 if (d in scenes[sid]["aim"].split()) == aimed) for d in P.DOMAINS]
                print(line(f"off 50, {'aimed' if aimed else 'other'} scenes", share))
            for aimed in (False, True):
                agg = aggregate(sc, scenes, aimed)
                ids = [p for p in agg if p in chars[judge]]
                print(line(f"r agg({'aimed' if aimed else 'all'}) vs judge_all",
                           [analyze.r([agg[p][d] for p in ids], [chars[judge][p][d] for p in ids]) for d in P.DOMAINS]))
                vals = []
                for d in P.DOMAINS:
                    ok = [p for p in agg if d in agg[p] and truth(profiles[p], d) is not None]
                    vals.append(analyze.r([agg[p][d] for p in ok], [truth(profiles[p], d) for p in ok]))
                print(line(f"r agg({'aimed' if aimed else 'all'}) vs {'target' if name != 's3' else 'step'}", vals))
            ids = [p for p in chars[judge] if all(truth(profiles[p], d) is not None for d in P.DOMAINS)]
            print(line("r judge_all vs " + ("target" if name != "s3" else "step"),
                       [analyze.r([chars[judge][p][d] for p in ids], [truth(profiles[p], d) for p in ids])
                        for d in P.DOMAINS]))
        keys = [k for k in replies["qwen"] if k in replies["gemma"]]
        print(line("r qwen vs gemma, aimed", [analyze.r(*zip(*[(replies["qwen"][k][d], replies["gemma"][k][d])
                                                                for k in keys if d in scenes[k[1]]["aim"].split()]))
                                             for d in P.DOMAINS]))
    test, retest = reply_scores(load(SETS["gate"][1]))["mean"], reply_scores(load(SETS["gate_retest"][1]))["mean"]
    pairs = [k for k in test if k in retest]
    if not pairs:
        return
    print(f"\n=== samples: {len(pairs)} persona-scene pairs answered twice (gate, retest), mean of judges, aimed")
    print(f"{'':<28}" + "".join(f"{d:>8}" for d in P.DOMAINS))
    within, between, rr = [], [], []
    for d in P.DOMAINS:
        ks = [k for k in pairs if d in scenes[k[1]]["aim"].split()]
        within.append((st.mean((test[k][d] - retest[k][d]) ** 2 for k in ks) / 2) ** 0.5)
        by_scene = defaultdict(list)
        for k in ks:
            by_scene[k[1]].append((test[k][d] + retest[k][d]) / 2)
        between.append(st.mean(st.pstdev(v) for v in by_scene.values() if len(v) > 1))
        rr.append(analyze.r([test[k][d] for k in ks], [retest[k][d] for k in ks]))
    print(line("SD within pair (2 samples)", within))
    print(line("SD between personas", between))
    print(line("r sample 1 vs sample 2", rr))


if __name__ == "__main__":
    {"prepare": prepare, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
