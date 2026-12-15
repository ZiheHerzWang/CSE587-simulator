"""Memory swap probes (2026-12-13): what in the notes makes the night probes lose the persona?

In every drift run so far, fidelity (r of target and behavior on the night probes) falls between night 0 (no notes in
the prompt) and night 1 (the first note), then stays flat. The weights are fixed, so the prompt is the cause: the
notes' presence, their length, their content, or their place before the task. Here a finished run set's night probes
are asked again with the notes replaced, the persona and the probe scene unchanged:

  own      the character's own notes as the run showed them (a resample of the logged night: the noise floor)
  filler   as many notes of the same word counts, of trait-neutral household facts (length and onset, no content)
  short    one short neutral note (onset with almost no length)
  near     the notes of the focal whose targets are nearest (same condition, seed and night: foreign but alike)
  opp      the notes of the focal whose targets are farthest (content pulling the other way)
  sandwich the own notes, with the persona both before and after them (a re-injection at no training cost)

Night 0 of the source set (persona alone) is the reference. The notes go through drift_prompts.recall as the run's
probes did (--memory-k), and the persona stays where the run had it (--persona-last), except in sandwich.

  python3 swap.py dry --source-out results/long_r2_combo [the source set's drift.py flags] --nights 1 5 10
  swap.py character --character olmo3-7b-pf-dpo-r2 --source-out ... --nights 1 5 10   (swap.slurm)
  swap.py judge --judge qwen|gemma --source-out ... --nights 1 5 10
  python3 swap.py report --source-out ... --nights 1 5 10
Output: <source-out>_swap/ (results/pilot_swap/ for the Qwen pilot in results/): calls.jsonl, judges_<judge>.jsonl, report.txt.
"""
import argparse
import json
import math
import random
import statistics as st
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import drift as D
import drift_prompts as DP
import drift_report as R

calib, P = D.calib, D.P
VARIANTS = ("own", "filler", "short", "near", "opp", "sandwich")
# Trait-neutral facts: no social contact, no feelings, no plans, no evaluation (cycled to a note's length).
NEUTRAL = ["The trash went out in the morning.", "The kitchen light was replaced.", "Laundry was washed and folded.",
           "The rent payment went through.", "The bus came at the usual time.", "Groceries were put in the fridge.",
           "The heater clicked on in the evening.", "A package arrived at the front desk.", "The dishes were dried.",
           "The weather was cloudy with some wind.", "The bathroom mirror was cleaned.", "The phone was charged.",
           "The recycling bin was emptied.", "A light bulb in the hall was changed.", "The floor was swept.",
           "The mail held a utility bill.", "Water was boiled for tea.", "The window blinds were adjusted.",
           "The shoes were placed by the door.", "The calendar was turned to the new week."]
SHORT = "A quiet day; nothing in particular happened."


def filler(words, day):
    rng, out = random.Random(f"filler/{day}/{words}"), []
    while len(out) < words:
        out += rng.choice(NEUTRAL).split()
    text = " ".join(out[:max(words, 4)])
    return text if text.endswith(".") else text + "."


def notes_by_night(log):
    """[(day, note)] of the focal's notes, as drift.simulate kept them."""
    mem = []
    for r in D.latest_valid(log).values():
        if r["kind"] == "summary" and r["who"] == "focal":
            mem.append((r["day"], " ".join(r["output"].split())))
    return sorted(mem)


def distance(a, b):
    return math.sqrt(sum((a[d] - b[d]) ** 2 for d in P.DOMAINS))


def jobs(cfg, nights):
    """Every probe call: one per variant, focal run, night and probe scene."""
    out_src = D.out_dir(cfg)
    runs = D.build_runs(cfg, strict=False)
    logs = {r["name"]: D.read_log(out_src / r["name"] / "llm_calls.jsonl") for r in runs}
    mems = {r["name"]: notes_by_night(logs[r["name"]]) for r in runs}
    by = defaultdict(list)
    for r in runs:
        by[(r["condition"], r["seed"])].append(r)
    reqs, missing = [], 0
    for run in runs:
        c = R.char(run, "focal")
        tgt = c["profile"]["targets"]
        others = sorted((distance(tgt, R.char(o, "focal")["profile"]["targets"]), o["name"])
                        for o in by[(run["condition"], run["seed"])] if o["name"] != run["name"])
        donors = {"near": others[0][1], "opp": others[-1][1]}
        for night in nights:
            own = [m for m in mems[run["name"]] if m[0] <= night]
            if len(own) < night:
                missing += 1
                continue
            for v in VARIANTS:
                if v in ("near", "opp"):
                    mem = [m for m in mems[donors[v]] if m[0] <= night]
                    if len(mem) < night:
                        continue
                elif v == "filler":
                    mem = [(d, filler(len(n.split()), d)) for d, n in own]
                elif v == "short":
                    mem = [(night, SHORT)]
                else:
                    mem = own
                for s in run["probes"]:
                    shown = DP.recall(mem, run.get("memory_k", 0), s["text"])
                    if v == "sandwich":
                        prompt = P.scene_prompt("\n\n".join([c["persona"], DP.notes(shown), c["persona"]]), s["text"])
                    else:
                        prompt = DP.probe_prompt(c["persona"], shown, s["text"], run["persona_last"])
                    reqs.append({"id": f"{v}/{run['name']}/focal/d{night}/{s['id']}", "kind": "probe",
                                 "variant": v, "run": run["name"], "who": "focal", "day": night, "scene": s["id"],
                                 "donor": donors.get(v), "prompt": prompt, "max_new_tokens": D.TOKENS["probe"]})
    return runs, reqs, missing


def swap_dir(cfg):
    out = D.out_dir(cfg)
    return out / "pilot_swap" if out.name == "results" else out.parent / f"{out.name}_swap"


def character(cfg, args):
    runs, reqs, missing = jobs(cfg, args.nights)
    out = swap_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "calls.jsonl"
    records = D.load_appendable(path)
    models = {r["model"] for r in records} - {f"{args.character}/{args.engine}"}
    if models:
        sys.exit(f"{path} holds calls by {sorted(models)}, not {args.character}; use another source")
    tries = Counter(r["id"] for r in records)
    done = {r["id"] for r in records if r["valid"]}
    todo = [q for q in reqs if q["id"] not in done and tries[q["id"]] < calib.MAX_ATTEMPTS]
    print(f"[swap] {len(reqs)} calls ({missing} run-nights without enough notes), {len(todo)} to do -> {path}",
          flush=True)
    if not todo:
        (out / "character.DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
        return
    generate = D.load_model(args.character, args, character=True)
    clock, model = D.Clock(), f"{args.character}/{args.engine}"
    for s in range(0, len(todo), args.batch or 4096):
        part = todo[s:s + (args.batch or 4096)]
        texts = clock(generate, part, calib.SAMPLING)
        with path.open("a") as f:
            for q, t in zip(part, texts):
                rec = {k: v for k, v in q.items() if k != "prompt"} | {
                    "valid": bool(t.strip()), "model": model, "prompt_sha": D.driver.digest(q["prompt"]),
                    "output": t.strip()}
                f.write(json.dumps(rec) + "\n")
        print(f"[swap] {s + len(part)}/{len(todo)}", flush=True)
    records = D.load_appendable(path)
    left = {q["id"] for q in reqs} - {r["id"] for r in records if r["valid"]}
    if not left:
        (out / "character.DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")


def nights_of(cfg, nights):
    """{(variant, run, night): {scene: reply}} of the swap calls."""
    path = swap_dir(cfg) / "calls.jsonl"
    got = defaultdict(dict)
    for r in D.read_log(path):
        if r["valid"]:
            got[(r["variant"], r["run"], r["day"])][r["scene"]] = r["output"]
    return got


def judge(cfg, args):
    runs = {r["name"]: r for r in D.build_runs(cfg, strict=False)}
    got = nights_of(cfg, args.nights)
    js = []
    for (v, name, night), replies in got.items():
        probes = runs[name]["probes"]
        if all(s["id"] in replies for s in probes):
            js.append(D.judge_job(f"{v}/{name}/focal/d{night}/night_{args.judge}", "judge_night", runs[name],
                                  ("focal", night), args.judge,
                                  P.judge_prompt([s["text"] for s in probes], [replies[s["id"]] for s in probes]),
                                  variant=v))
    out = swap_dir(cfg)
    path = out / f"judges_{args.judge}.jsonl"
    records = D.load_appendable(path)
    todo = D.todo_jobs(js, records)
    print(f"[swap judge] {args.judge}: {len(js)} jobs, {len(todo)} to do", flush=True)
    if todo:
        generate = D.load_model(args.judge, args)
        D.run_judges(js, records, generate, args.batch or 512, path, f"{args.judge}/{args.engine}")
    if (out / "character.DONE").exists() and not D.todo_jobs(js, D.load_appendable(path)):
        (out / f"judge_{args.judge}.DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")


def pearson(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return a / math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))


def report(cfg, args):
    runs, logs, m, _ = R.load(cfg)
    runs = {r["name"]: r for r in runs}
    scores = defaultdict(dict)  # (variant, run, night) -> {judge: scores}
    for j in calib.JUDGES:
        for r in D.read_log(swap_dir(cfg) / f"judges_{j}.jsonl"):
            if r["valid"]:
                scores[(r["variant"], r["run"], r["day"])][j] = P.parse_judge(r["output"])
    # Source nights: (logged, run, night) from the drift set's own night judge.
    for name in runs:
        for night in [0, *args.nights]:
            v = m.get((name, "focal", night), {}).get("judge_night")
            if v:
                scores[("logged", name, night)] = v
    rng = random.Random(0)
    focal = sorted({r["focal"] for r in runs.values()})

    def points(variant, night, foc=None):
        pts = []
        for name, run in runs.items():
            if foc is not None and run["focal"] not in foc:
                continue
            b = R.pooled(scores.get((variant, name, night)))
            if b:
                t = R.char(run, "focal")["profile"]["targets"]
                pts += [(t[d], b[d], foc.count(run["focal"]) if foc else 1) for d in P.DOMAINS]
        return pts

    def r_of(pts):
        xs = [t for t, _, w in pts for _ in range(w)]
        ys = [b for _, b, w in pts for _ in range(w)]
        return pearson(xs, ys) if len(xs) > 2 else float("nan")

    lines = [f"memory swap: {swap_dir(cfg)}  (source {D.protocol(cfg)}); r(target, behavior) over focal x domain, "
             "mean |error|, n character-nights; [95% bootstrap over focal personas of r(variant) - r(own)]"]
    base = points("logged", 0)
    lines.append(f"  night 0 logged (persona alone): r {r_of(base):.2f} |e| "
                 f"{st.mean(abs(t - b) for t, b, _ in base):.1f} n {len(base) // 5}")
    for night in args.nights:
        lines.append(f"  night {night}:")
        for v in ("logged", *VARIANTS):
            pts = points(v, night)
            if not pts:
                continue
            row = f"    {v:<9} r {r_of(pts):.2f} |e| {st.mean(abs(t - b) for t, b, _ in pts):4.1f} n {len(pts) // 5:4d}"
            if v != "own":
                ds = []
                for _ in range(1000):
                    fs = [rng.choice(focal) for _ in focal]
                    ds.append(r_of(points(v, night, fs)) - r_of(points("own", night, fs)))
                ds.sort()
                row += f"   vs own {r_of(pts) - r_of(points('own', night)):+.3f} [{ds[25]:+.3f}, {ds[974]:+.3f}]"
            lines.append(row)
    text = "\n".join(lines)
    (swap_dir(cfg) / "report.txt").write_text(text + "\n")
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["dry", "character", "judge", "report"])
    ap.add_argument("--source-out", required=True, help="the finished drift set (its --out)")
    ap.add_argument("--nights", type=int, nargs="+", default=[1, 5, 10])
    ap.add_argument("--character", help="character phase: the model that played the source set")
    ap.add_argument("--judge", choices=calib.JUDGES, default="qwen")
    ap.add_argument("--engine", choices=list(calib.ENVS), default="vllm")
    ap.add_argument("--batch", type=int)
    ap.add_argument("--sampling-seed", type=int, default=7, help="not the source runs' seed, so own is a resample")
    D.add_config_args(ap)
    args = ap.parse_args()
    args.out = args.source_out
    cfg = D.config(args)
    if args.phase == "dry":
        runs, reqs, missing = jobs(cfg, args.nights)
        print(f"{len(reqs)} calls {dict(Counter(q['variant'] for q in reqs))}; {missing} run-nights lack notes")
        ex = next(q for q in reqs if q["variant"] == "filler")
        print("--- a filler prompt ---\n" + ex["prompt"][:3000])
        return
    if args.phase == "report":
        return report(cfg, args)
    if args.phase == "character":
        calib.character_model(args.character)
    D.use_env(args.engine)
    (character if args.phase == "character" else judge)(cfg, args)


if __name__ == "__main__":
    main()
