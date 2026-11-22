"""Best-of-n sampling and reply judging for the persona-fidelity fine-tuning (DECISIONS.md, 2026-11-21, step 4).

A thin wrapper around calib.py: the jobs have calib's shape and run through calib.run with calib.load_vllm, so the
record format, the retries (calib.MAX_ATTEMPTS) and the resume after a timeout are calib's own.

  gen    n samples (default 8) for every (training profile, training scene), with calib's scene prompt
         (prompts.scene_prompt with prompts.persona), calib.SAMPLING (SPEC D6 (c)), 200 new tokens, and the character
         model's system turn (calib.SYSTEM). Job ids are <profile>/<scene>/k<j>.
  judge  the per-reply judge (prompts.reply_judge_prompt, kind judge_reply, greedy, 40 new tokens) on every sample, as
         calib.judge_jobs rates single replies; one judge per process (--judge qwen|gemma). Ids <sample id>/reply_<judge>.

Usage (train.slurm runs these on the GPUs; paths are relative to bigfive_pilot/, as in calib.py):
  python3 train/bon.py gen --run train/results/first --limit 200 --scenes-per-profile 24 --dry-run
  python train/bon.py gen --run train/results/first --limit 200 --scenes-per-profile 24 [--shard 0/4]
  python train/bon.py judge --run train/results/first --judge qwen
  --model-path samples a fine-tuned OLMo 3 checkpoint instead (on-policy data for DPO or another round); it gets
  OLMo's empty system turn. --dry-run prints the counts and one prompt without loading a model (login node).
  gen refuses profiles that use text targets.json holds out of training (--allow-heldout overrides).

Amplified text (--amplify K; a cold-start SFT set, 2026-11-22): every reply is generated with a more extreme cell of
the same domain and pole, K steps further from M along prompts.SCALE and capped at L4/H4 (M stays M; M- and M+ count
as lean low and lean high). The version stays when the farther step has it in the training split, otherwise the step's
first training version (A). The record keeps the plain profile's prompt as train_prompt, and select.py trains on that
prompt with the plain cell's target, so the model learns to act the plain text the way it acts the amplified text.
Every sample records both cells ("cells" for training, "gen_cells" for generation) and "amplify". No held-out version
appears in either text: the training profiles are checked as before, and the generation cells are chosen from the
training split only and checked again. One run holds one --amplify value (use a new --run for another).

A run directory holds:
  profiles.json, scenes.json   frozen copies made by the first gen; later steps and select.py read only these
  samples.jsonl                (samples.<i>of<N>.jsonl per --shard) the scene samples, calib's record format
  reply_<judge>.jsonl          (reply_<judge>.<i>of<N>.jsonl) the reply-judge records
  versions_<phase>.json        hashes of everything that shapes a prompt, the models, the arguments
Resume: a step skips every call that is already valid in any file of its kind in the run, so a timed-out job is just
resubmitted (the shard count may change between submissions). --deadline (epoch seconds; train.slurm sets it) stops
before a chunk of calls that would not finish in time; the step then exits with code 3.
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import common
import calib
import prompts as P

MAX_NEW = {"scene": 200, "judge_reply": 40}  # as calib.character_jobs and calib.judge_jobs


def pick_scenes(profile, scenes, k, seed):
    """All scenes, or k of them balanced over the aimed domains: the domains take turns, each drawing its next scene
    from its own shuffled list (seeded by the profile id), so a profile meets every domain about equally often."""
    if not k or k >= len(scenes):
        return list(scenes)
    rng = random.Random(f"{seed}/scenes/{profile['id']}")
    pools = {d: [s for s in scenes if d in common.aim(s)] for d in P.DOMAINS}
    for pool in pools.values():
        rng.shuffle(pool)
    order = list(P.DOMAINS)
    rng.shuffle(order)
    chosen = set()
    while len(chosen) < k and any(pools.values()):
        for d in order:
            while pools[d] and pools[d][-1]["id"] in chosen:
                pools[d].pop()
            if pools[d] and len(chosen) < k:
                chosen.add(pools[d].pop()["id"])
    return [s for s in scenes if s["id"] in chosen]  # the scene file's order


def amplify_cell(domain, cell, k, cells):
    """The generation cell k steps further from M along prompts.SCALE, capped at L4/H4; M stays M. The version is kept
    when the farther step has it in the training split of targets.json, otherwise the step's first training version."""
    step, version = cell
    i, mid, last = P.SCALE.index(step), P.SCALE.index("M"), len(P.SCALE) - 1
    far = P.SCALE[i if i == mid else max(0, i - k) if i < mid else min(last, i + k)]
    train = sorted(v for (d, s, v), c in cells.items() if d == domain and s == far and c.get("split") != "heldout")
    if not train:
        raise SystemExit(f"{domain} {far} has no training version in {common.TARGETS.name}")
    return [far, version if version in train else train[0]]


def amplified(profile, k, cells):
    """The profile with every written cell amplified by k steps (amplify_cell); the same id, shell and order."""
    return {**profile, "cells": {d: amplify_cell(d, c, k, cells) if c else c for d, c in profile["cells"].items()}}


def gen_jobs(profiles, paragraphs, scenes, n, per_profile=None, seed=0, amplify=0, cells=None):
    jobs = []
    for p in profiles:
        text = P.persona(p, paragraphs)
        gen = amplified(p, amplify, cells) if amplify else p
        gen_text = P.persona(gen, paragraphs)
        for s in pick_scenes(p, scenes, per_profile, seed):
            prompt = P.scene_prompt(gen_text, s["text"])  # one string shared by the n samples
            extra = {"train_prompt": P.scene_prompt(text, s["text"]), "cells": p["cells"], "gen_cells": gen["cells"],
                     "amplify": amplify} if amplify else {}
            jobs += [{"id": f"{p['id']}/{s['id']}/k{k}", "kind": "scene", "profile": p["id"], "scene": s["id"],
                      "sample": k, "prompt": prompt, "max_new_tokens": MAX_NEW["scene"], **extra} for k in range(n)]
    return jobs


def judge_jobs(samples, scenes, judge):
    """One reply-judge call per valid sample: calib.judge_jobs' judge_reply job, keyed by the sample."""
    text = {s["id"]: s["text"] for s in scenes}
    return [{"id": f"{r['id']}/reply_{judge}", "kind": "judge_reply", "profile": r["profile"], "scene": r["scene"],
             "sample": r["sample"], "sample_id": r["id"], "judge": judge,
             "prompt": P.reply_judge_prompt(text[r["scene"]], r["output"]), "max_new_tokens": MAX_NEW["judge_reply"]}
            for r in samples]


def files(run, stem):
    return sorted(run.glob(f"{stem}.jsonl")) + sorted(run.glob(f"{stem}.*of*.jsonl"))


def valid_samples(run):
    """The first valid record of every sample id, over all sample files of the run (prompt dropped)."""
    out = {}
    for f in files(run, "samples"):
        for r in common.read_jsonl(f):
            if r["kind"] == "scene" and r["valid"] and r["id"] not in out:
                out[r["id"]] = {k: r[k] for k in ("id", "profile", "scene", "sample", "output", "model")}
    return list(out.values())


def freeze(run, name, items):
    """The run's frozen copy of its profiles or scenes. A later gen may add entries (a first run's 200 profiles grow to
    the full set, scenes_train.json grows) but never change one: an id keeps its content."""
    f = run / name
    old = {x["id"]: x for x in json.loads(f.read_text())} if f.exists() else {}
    changed = [x["id"] for x in items if x["id"] in old and old[x["id"]] != x]
    if changed:
        raise SystemExit(f"{f}: {len(changed)} entries differ from the {name} given now (e.g. {changed[0]}); "
                         "use a new --run or the same input")
    new = [x for x in items if x["id"] not in old]
    if new or not f.exists():  # written whole and renamed: the gen shards of one job start together
        tmp = f.with_name(f".{f.name}.{os.getpid()}")
        common.write_json(tmp, list(old.values()) + new)
        os.replace(tmp, f)
        if old:
            print(f"[bon] {f.name}: {len(new)} entries added to the run's {len(old)}", flush=True)


def versions(run, args, phase, extra):
    paths = sorted(P.PARAGRAPH_DIR.glob("[OCEAN].json")) + sorted(P.PARAGRAPH_V2.glob("[OCEAN].json")) + [
        P.HERE / "prompts.py", P.HERE / "calib.py", Path(__file__).resolve(), run / "profiles.json", run / "scenes.json"]
    v = {"files": {(f.name if f.parent in (run, common.HERE) else str(f.relative_to(P.HERE))):
                   hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in paths if f.exists()},
         "models": {k: f"{calib.MODELS[k]}@{calib.REVISIONS[k]}" for k in calib.MODELS},
         "sampling": calib.SAMPLING if phase == "gen" else calib.GREEDY, "args": vars(args), **extra}
    name = f"versions_{phase}{'_' + args.judge if phase == 'judge' else ''}{shard_suffix(args.shard)}.json"
    tmp = run / f".{name}.{os.getpid()}"  # the shards of one job write at the same time
    common.write_json(tmp, v)
    os.replace(tmp, run / name)


def shard_suffix(shard):
    i, n = map(int, shard.split("/"))
    return "" if n == 1 else f".{i}of{n}"


def todo(jobs, records):
    tries = Counter(r["id"] for r in records)
    ok = {r["id"] for r in records if r["valid"]}
    return [j for j in jobs if j["id"] not in ok and tries[j["id"]] < calib.MAX_ATTEMPTS]


def run_jobs(jobs, records, generate, args, sampling, out, model_name):
    """calib.run over the jobs in chunks, so a --deadline can stop between chunks. False if it stopped early."""
    left = todo(jobs, records)
    print(f"[bon] {len(left)} of {len(jobs)} calls to make -> {out.name}", flush=True)
    size, spent = args.batch * args.chunk, 0.0
    for c in range(0, len(left), size):
        if args.deadline and time.time() + spent > args.deadline:
            print(f"[deadline] stopping with {len(left) - c} calls left; resubmit to continue", flush=True)
            return False
        t0 = time.time()
        calib.run(left[c:c + size], records, generate, args.batch, sampling, out, {}, model_name)
        spent = time.time() - t0
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["gen", "judge"])
    ap.add_argument("--run", required=True, help="run directory (relative to bigfive_pilot/)")
    ap.add_argument("--profiles", default="train/profiles_train.json")
    ap.add_argument("--scenes", help="default: scenes_train.json, or the placeholder until it exists")
    ap.add_argument("--n", type=int, default=8, help="samples per (profile, scene)")
    ap.add_argument("--scenes-per-profile", type=int, help="draw this many scenes per profile (default: all)")
    ap.add_argument("--limit", type=int, help="keep the first N profiles")
    ap.add_argument("--character", choices=sorted(k for k in calib.MODELS if k.startswith("olmo3")),
                    default=common.BASE)
    ap.add_argument("--model-path", help="a fine-tuned OLMo 3 checkpoint to sample instead of --character")
    ap.add_argument("--allow-heldout", action="store_true",
                    help="sample profiles that use text targets.json holds out of training (default: refuse)")
    ap.add_argument("--amplify", type=int, default=0,
                    help="generate with cells this many steps further from M; train on the plain text (see above)")
    ap.add_argument("--judge", choices=common.JUDGES, default="qwen")
    ap.add_argument("--shard", default="0/1", help="i/N: this process takes every N-th profile, from the i-th")
    ap.add_argument("--seed", type=int, default=0, help="sampling seed (vLLM), and the scene draw")
    ap.add_argument("--batch", type=int, default=2048, help="calls per generate call (calib.run batch)")
    ap.add_argument("--chunk", type=int, default=4, help="batches between --deadline checks")
    ap.add_argument("--deadline", type=float, help="epoch seconds; stop before a chunk that would end later")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    shard, shards = map(int, args.shard.split("/"))
    if not 0 <= shard < shards:
        ap.error("--shard i/N needs 0 <= i < N")
    if not args.dry_run:
        common.use_env(common.VLLM_ENV)  # the vLLM env's Python, as calib.py re-executes itself
        common.runtime_env()
    run = common.path(args.run)
    if not args.dry_run:
        run.mkdir(parents=True, exist_ok=True)
    suffix = shard_suffix(args.shard)

    if args.phase == "gen":
        if args.model_path:
            name, model = Path(args.model_path).name, common.path(args.model_path)
        else:
            name, model = args.character, calib.MODELS[args.character]
        scenes, scene_file = common.load_train_scenes(args.scenes)
        profiles = P.load_json(common.path(args.profiles))[:args.limit]
        cells = common.load_cells()
        held = common.heldout_uses(profiles, cells)
        if held and not args.allow_heldout:  # samples become training data; held-out text is for evaluation only
            pid, d, step, v = held[0]
            sys.exit(f"{len(held)} cells of these profiles are held out of training in {common.TARGETS.name} (e.g. "
                     f"{pid} {d} {step} {v}); use train/profiles_train.json, or pass --allow-heldout")
        if args.amplify:
            if args.allow_heldout:
                sys.exit("--amplify trains on its samples: it never takes --allow-heldout")
            held = common.heldout_uses([amplified(p, args.amplify, cells) for p in profiles], cells)
            if held:  # cannot happen by construction (amplify_cell picks training versions); checked anyway
                sys.exit(f"amplified cells use held-out text, e.g. {held[0]}")
        if not args.dry_run:
            freeze(run, "profiles.json", profiles)
            freeze(run, "scenes.json", scenes)
        jobs = gen_jobs(profiles[shard::shards], P.load_paragraphs(), scenes, args.n, args.scenes_per_profile,
                        args.seed, args.amplify, cells)
        out, stem, sampling = run / f"samples{suffix}.jsonl", "samples", calib.SAMPLING
        system = common.SYSTEM  # OLMo 3 and its fine-tuned checkpoints (calib.SYSTEM)
        extra = {"scenes_from": str(scene_file), "character": f"{name}/vllm", "model_path": str(model),
                 "amplify": args.amplify}
    else:
        scenes = common.load_train_scenes(run / "scenes.json")[0]
        samples = valid_samples(run)
        keep = {p["id"] for p in P.load_json(run / "profiles.json")[shard::shards]}
        jobs = judge_jobs([r for r in samples if r["profile"] in keep], scenes, args.judge)
        out, stem, sampling = run / f"reply_{args.judge}{suffix}.jsonl", f"reply_{args.judge}", calib.GREEDY
        name, model, system = args.judge, calib.MODELS[args.judge], calib.SYSTEM.get(args.judge)
        extra = {"samples": len(samples), "sample_models": dict(Counter(r["model"] for r in samples))}
    print(f"[bon] {args.phase}: {len(jobs)} calls ({dict(Counter(j['kind'] for j in jobs))}), model {model}",
          flush=True)
    if args.dry_run:
        if jobs:
            print(f"[dry-run] ids {jobs[0]['id']} ... {jobs[-1]['id']}\n---\n{jobs[0]['prompt']}\n---")
            if args.phase == "gen" and args.amplify:
                print(f"[dry-run] cells {jobs[0]['cells']} -> generated with {jobs[0]['gen_cells']}; trained on:"
                      f"\n---\n{jobs[0]['train_prompt']}\n---")
        return

    versions(run, args, args.phase, extra)
    common.repair_tail(out)  # only this process's own file: the other shards may be writing theirs right now
    records, models, amps = [], set(), set()
    for f in files(run, stem):
        for r in common.read_jsonl(f):  # a line another shard is still writing is skipped
            records.append({"id": r["id"], "valid": r["valid"]})  # all calib.run needs of earlier records
            models.add(r["model"])
            amps.add(r.get("amplify", 0))
    if args.phase == "gen" and amps - {args.amplify}:  # plain and amplified samples would share ids and items
        sys.exit(f"{run} already holds samples with --amplify {sorted(amps)}, not {args.amplify}; use another --run")
    if args.phase == "gen" and models - {f"{name}/vllm"}:  # one run holds one character model, as calib.py checks
        sys.exit(f"{run} already holds samples from {sorted(models - {name + '/vllm'})}, not {name}/vllm; "
                 "use another --run")
    done = True
    if todo(jobs, records):  # a resubmitted job with nothing left skips loading
        generate = calib.load_vllm(model, args.seed, system)
        done = run_jobs(jobs, records, generate, args, sampling, out, f"{name}/vllm")
    print(f"[done] {args.phase} {name} {out.name} {'complete' if done else 'incomplete'}", flush=True)
    if not done:
        sys.exit(3)


if __name__ == "__main__":
    main()
