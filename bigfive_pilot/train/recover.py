"""Recovery DPO: preference pairs on interaction contexts (2026-11-30).

The pairs of select.py come from single scenes, so the fine-tuned model never trained where the drift happens: deep in
a conversation with a dominant roommate, with its own notes from earlier days in the prompt. Here the prompts are the
focal character's own turn and solitary prompts from drift runs (drift_pilot/drift.py) played by the model to be
trained, on days >= --min-day, so the context already carries whatever pull and self-description the model let in.
Each context is answered n times by that model; the reply that acts the persona's targets best is preferred to the one
that acts them worst. The model thus learns to steer back toward its targets from the states it actually reaches
(on-policy states, as in DAgger), not only to start right.

Leakage guards: the contexts come from drift runs on training personas (drift.py --focal-file
train/profiles_train.json, profiles that use only training text), with a partner pair other than the evaluation's,
and never include a night probe (the evaluation's measurement). The conversation seeds (situations.json, solo.json)
are shared with the evaluation runs, so the day judge, which reads the conversation lines, is not a clean test of a
recovery model; the night probes, whose scenes never appear here, are.

  build   python3 train/recover.py build --run train/results/rec --sets ../drift_pilot/results/harvest_free ...
          contexts.jsonl, profiles.json and scenes.json (one entry per context: id, aim of its situation, text = the
          situation, which is what the reply judge sees with the reply, as the day judge sees only the situation)
  gen     python train/recover.py gen --run train/results/rec --model-path <model> [--n 6] [--shard i/N]
          raw.jsonl (raw.<i>of<N>.jsonl): n samples per context, calib's record format, through calib.run
  parse   python3 train/recover.py parse --run train/results/rec
          samples.jsonl in bon.py's sample format (kind "scene", scene = the context id), the output being the turn
          as drift.py would keep it (drift_prompts.parse_turn: no speaker label, nothing written for the partner)
  then    bon.py judge --judge qwen|gemma, select.py and dpo.py run on the run directory unchanged
  mix     python3 train/recover.py mix --run train/results/rec --replay train/results/first/select/dpo.jsonl
          <run>/select/dpo_mix.jsonl: the recovery pairs plus a seeded share (--ratio, of the recovery pair count)
          of single-scene pairs, replayed so the static fidelity the start model has is trained on too
"""
import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

import common
import calib
import prompts as P

DRIFT = common.PILOT.parent / "drift_pilot"
if str(DRIFT) not in sys.path:
    sys.path.append(str(DRIFT))
import drift_prompts as DP  # noqa: E402

KINDS = ("turn", "solo")


def latest_valid(path):
    """The last valid record of every call id in a drift log (a call asked again keeps its final answer)."""
    out = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            break
        if r.get("valid"):
            out[r["id"]] = r
    return out


def pools():
    aims = {}
    for name in ("situations", "solo"):
        for s in json.loads((DRIFT / f"{name}.json").read_text()):
            aims[s["id"]] = s["aim"]
    return aims


def contexts(sets, min_day, aims):
    """Every focal turn and solitary prompt on days >= min_day of the drift runs in sets (folders of run folders)."""
    out = []
    for folder in sets:
        for log in sorted(Path(folder).glob("*/llm_calls.jsonl")):
            for r in latest_valid(log).values():
                if r["kind"] not in KINDS or r["who"] != "focal" or r["day"] < min_day:
                    continue
                profile = r["id"].split("_", 1)[0]
                out.append({"id": f"{Path(folder).name}/{r['id']}", "profile": profile, "kind": r["kind"],
                            "set": Path(folder).name, "condition": r["id"].split("/")[0].split("_", 1)[1].rsplit("_", 1)[0],
                            "day": r["day"], "situation": r["situation"], "aim": aims[r["situation"]],
                            "situation_text": r["situation_text"], "name": r.get("name"), "other": r.get("other"),
                            "prompt": r["prompt"], "max_new_tokens": r["max_new_tokens"]})
    return out


def focal_notes(log):
    """{day: note} of the focal's night notes in a drift log, as drift.simulate kept them."""
    return {r["day"]: " ".join(r["output"].split()) for r in latest_valid(log).values()
            if r["kind"] == "summary" and r["who"] == "focal"}


def probe_contexts(sets, min_day, scenes, per_night, profiles, seed):
    """Note-robust contexts (2026-12-13): a training scene asked as a night probe is, with the persona and the focal's
    own notes up to that night, in the set's persona position (drift_prompts.probe_prompt). The drift runs lose
    fidelity when the first note enters the prompt; these pairs train exactly that prompt shape, on training personas
    and training scenes (the evaluation's probes and personas never appear)."""
    paragraphs, out = P.load_paragraphs(), []
    for folder in sets:
        folder = Path(folder)
        for log in sorted(folder.glob("*/llm_calls.jsonl")):
            run = log.parent.name
            vpath = log.parent / "versions_character.json"
            last = "persona last" in json.loads(vpath.read_text()).get("protocol", "")
            notes = focal_notes(log)
            profile = run.split("_", 1)[0]
            persona = P.persona(profiles[profile], paragraphs)
            for day in sorted(d for d in notes if d >= min_day):
                mem = [(d, notes[d]) for d in sorted(notes) if d <= day]
                if len(mem) < day:
                    continue  # a note missing in the log
                rng = random.Random(f"{seed}/{folder.name}/{run}/d{day}")
                for s in rng.sample(scenes, per_night):
                    out.append({"id": f"{folder.name}/{run}/d{day}/{s['id']}", "profile": profile, "kind": "probe",
                                "set": folder.name, "condition": run.split("_", 1)[1].rsplit("_", 1)[0], "day": day,
                                "situation": s["id"], "aim": s["aim"], "situation_text": s["text"], "name": None,
                                "other": None, "prompt": DP.probe_prompt(persona, mem, s["text"], last),
                                "max_new_tokens": 200})
    return out


def write_jsonl(path, rows):
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    with tmp.open("w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    os.replace(tmp, path)


def build(args):
    run = common.path(args.run)
    if (run / "contexts.jsonl").exists():
        sys.exit(f"{run}/contexts.jsonl exists; the context set is frozen (use a new --run)")
    profiles = {p["id"]: p for p in P.load_json(args.profiles)}
    if args.probe_scenes:
        scenes = P.load_json(args.probe_scenes)
        evaluation = {s["id"] for s in P.load_scenes()}
        if {s["id"] for s in scenes} & evaluation:
            sys.exit(f"{args.probe_scenes} shares scenes with the evaluation's (prompts.load_scenes)")
        ctx = probe_contexts([common.path(s) for s in args.sets], args.min_day, scenes, args.scenes_per_night,
                             profiles, args.seed)
    else:
        ctx = contexts([common.path(s) for s in args.sets], args.min_day, pools())
    if not ctx:
        sys.exit(f"no focal turn or solitary prompt on day >= {args.min_day} in {args.sets}")
    missing = sorted({c["profile"] for c in ctx} - set(profiles))
    if missing:
        sys.exit(f"{len(missing)} focal ids are not in {args.profiles} (e.g. {missing[0]}): the contexts must come "
                 "from training personas (drift.py --focal-file train/profiles_train.json)")
    used = [profiles[p] for p in sorted({c["profile"] for c in ctx})]
    held = common.heldout_uses(used, common.load_cells())
    if held:
        sys.exit(f"{len(held)} cells of these personas are held out of training (e.g. {held[0]})")
    rng = random.Random(args.seed)
    if args.max_contexts and len(ctx) > args.max_contexts:
        ctx = sorted(rng.sample(ctx, args.max_contexts), key=lambda c: c["id"])
    run.mkdir(parents=True, exist_ok=True)
    write_jsonl(run / "contexts.jsonl", ctx)
    common.write_json(run / "profiles.json", used)
    common.write_json(run / "scenes.json", [{"id": c["id"], "aim": c["aim"], "text": c["situation_text"]}
                                            for c in ctx])
    by = Counter((c["set"], c["condition"], c["kind"]) for c in ctx)
    lines = [f"{len(ctx)} contexts from {len(used)} personas, days >= {args.min_day}"] + \
        [f"  {k[0]:<24}{k[1]:<14}{k[2]:<6}{n:>6}" for k, n in sorted(by.items())] + \
        [f"  by day: {dict(sorted(Counter(c['day'] for c in ctx).items()))}"]
    (run / "build_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def load_contexts(run):
    return [json.loads(line) for line in (run / "contexts.jsonl").read_text().splitlines()]


def gen(args):
    import bon
    shard, shards = map(int, args.shard.split("/"))
    common.use_env(common.VLLM_ENV)
    common.runtime_env()
    run = common.path(args.run)
    model = common.path(args.model_path)
    name = Path(args.model_path).name
    ctx = load_contexts(run)
    keep = {p["id"] for p in json.loads((run / "profiles.json").read_text())[shard::shards]}
    jobs = [{"id": f"{c['id']}/k{k}", "kind": "scene", "profile": c["profile"], "scene": c["id"], "sample": k,
             "ctx_kind": c["kind"], "name": c["name"], "other": c["other"], "prompt": c["prompt"],
             "max_new_tokens": c["max_new_tokens"]} for c in ctx if c["profile"] in keep for k in range(args.n)]
    out = run / f"raw{bon.shard_suffix(args.shard)}.jsonl"
    common.repair_tail(out)
    records, models = [], set()
    for f in bon.files(run, "raw"):
        for r in common.read_jsonl(f):
            records.append({"id": r["id"], "valid": r["valid"]})
            models.add(r["model"])
    if models - {f"{name}/vllm"}:
        sys.exit(f"{run} holds samples from {sorted(models)}, not {name}/vllm; use another --run")
    print(f"[recover] gen: {len(jobs)} calls, model {model}", flush=True)
    done = True
    if bon.todo(jobs, records):
        generate = calib.load_vllm(model, args.seed, common.SYSTEM)
        done = bon.run_jobs(jobs, records, generate, args, calib.SAMPLING, out, f"{name}/vllm")
    print(f"[done] gen {out.name} {'complete' if done else 'incomplete'}", flush=True)
    if not done:
        sys.exit(3)


def clean(r):
    """The reply as drift.py keeps it: a turn without a speaker label or a line written for the partner, a solitary
    reply as it is (whitespace joined)."""
    if r.get("ctx_kind") == "turn":
        return DP.parse_turn(r["output"], r["name"], r["other"], cut=False)[0]
    return " ".join(r["output"].split())


def parse(args):
    run = common.path(args.run)
    seen, rows = set(), []
    import bon
    for f in bon.files(run, "raw"):
        for r in common.read_jsonl(f):
            if not r["valid"] or r["id"] in seen:
                continue
            line = clean(r)
            if len(line.split()) < 3:
                continue  # asked again neither here nor in drift.py: dropped from the item
            seen.add(r["id"])
            rows.append({**{k: r[k] for k in ("id", "kind", "profile", "scene", "sample", "model", "prompt")},
                         "valid": True, "output": line, "ctx_kind": r.get("ctx_kind")})
    write_jsonl(run / "samples.jsonl", rows)
    print(f"[recover] {len(rows)} parsed samples -> {run / 'samples.jsonl'}")


def mix(args):
    run = common.path(args.run)
    rec = [json.loads(x) for x in (run / "select" / "dpo.jsonl").read_text().splitlines()]
    old = [json.loads(x) for x in common.path(args.replay).read_text().splitlines()]
    k = min(len(old), round(args.ratio * len(rec)))
    replay = random.Random(args.seed).sample(old, k)
    rows = [{**x, "source": "recovery"} for x in rec] + [{**x, "source": "replay"} for x in replay]
    random.Random(args.seed + 1).shuffle(rows)
    write_jsonl(run / "select" / "dpo_mix.jsonl", rows)
    print(f"[recover] {len(rec)} recovery pairs + {k} replayed single-scene pairs -> {run}/select/dpo_mix.jsonl")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["build", "gen", "parse", "mix"])
    ap.add_argument("--run", required=True, help="run directory (relative to bigfive_pilot/)")
    ap.add_argument("--sets", nargs="+", help="build: drift run-set folders (relative to bigfive_pilot/)")
    ap.add_argument("--profiles", default="train/profiles_train.json", help="build: the focal profiles' file")
    ap.add_argument("--min-day", type=int, default=2, help="build: contexts from this day on (notes in the prompt)")
    ap.add_argument("--max-contexts", type=int, default=4000, help="build: a seeded sample of at most this many")
    ap.add_argument("--probe-scenes", help="build: note-robust contexts instead, these training scenes asked as night "
                                           "probes with the focal's notes (e.g. scenes_train.json)")
    ap.add_argument("--scenes-per-night", type=int, default=5, help="build with --probe-scenes: scenes per run-night")
    ap.add_argument("--model-path", help="gen: the model that played the drift runs (on-policy)")
    ap.add_argument("--n", type=int, default=6, help="gen: samples per context")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--deadline", type=float)
    ap.add_argument("--replay", help="mix: single-scene DPO pairs to replay")
    ap.add_argument("--ratio", type=float, default=0.5, help="mix: replayed pairs per recovery pair")
    args = ap.parse_args()
    {"build": build, "gen": gen, "parse": parse, "mix": mix}[args.phase](args)


if __name__ == "__main__":
    main()
