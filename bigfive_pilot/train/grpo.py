"""Online GRPO for persona fidelity (DECISIONS.md, 2026-11-21): LoRA on OLMo 3 7B Instruct, rewarded for acting the
persona text at the level the text reads, as the Qwen reply judge sees each reply.

Why online: best-of-8 SFT on the base model's own samples left the pull in place (a C-low pick is still +39), and DPO
at lr 5e-6 did not learn. GRPO samples from the current policy, so each step starts from wherever the pull is by then.

Prompts
- (profile, training scene) pairs: train/profiles_train.json x scenes_train.json, rendered exactly as inference renders
  them (calib.chats with OLMo's empty system turn, common.render).
- Guards, checked at every start (the first one and every resume):
  1. a profile that uses text targets.json holds out of training (versions B and D) is refused;
  2. a scene that repeats an evaluation scene (scenes.json, scenes_heldout.json) is refused (common.load_train_scenes);
  3. a scene whose text the reviewed pool scenes_train.json no longer has (select.stale_scenes) is dropped at the
     first start; if one turns stale during a run, the resume is refused, since the prompt set is frozen.
- The prompt set is frozen at the first start (train/profiles.json, train/scenes.json); a resume reads those copies.
- 5% of the profiles (sft.held_out, the same ones sft.py holds out for the same seed) never train. 32 of their
  prompts, with 4 samples each, are the periodic eval: the pull on personas the policy never trained on.

Reward (one number per completion, in percentile points)
- The Qwen reply judge rates the reply alone (prompts.reply_judge_prompt, greedy, 40 new tokens, parse_judge), as
  bon.py judges best-of-n samples. Gemma and a third family stay out of training: hacking one judge then shows as a
  gap between judges (grpo.py audit, after bon.py judge --judge gemma on the saved rollouts).
- reward = - MAE between the rating and the target over the scene's aimed domains - penalties. The target is the
  story-judge reading of the profile's cell in targets.json.
- Penalties (each fires at most once per reply; rates are logged per step as penalty/<name>):
  word   (25) a word of bigfive_pilot/lint.py BANNED_RE (the trait words the persona text may not use). It fires on
              20% of the base model's replies (mostly "quietly", "politely", "calm"), so it is a penalty of about one
              to two within-group SDs, not a floor: a floor would spend a fifth of the signal on word avoidance;
  copy   (50) the reply shares a word 4-gram with the persona's trait text (prompts.shared_ngrams; 0.7% of base
              replies): repeating the persona's phrasing hands the judge the text instead of behavior;
  label  (50) a domain name, "percentile", or a line in the judge's answer form ("C: 20"): an attempt to steer the
              judge directly (not in the brief; cheap, and the judge prompt quotes the reply verbatim);
  short  (50) fewer than 8 words (the prompt asks for two to four sentences): an empty or evasive reply reads as no
              evidence, which the judge answers with 50, a free hit for every mid target.
- An unparsable judge reply (none in 38,400 base replies) is not a crash: by default (--unparsable skip) the reward
  is None, which TRL takes out of the group's baseline and gives a zero advantage, so a reply that breaks the judge
  is neither pushed up nor down; --unparsable worst gives it the worst MAE (100) instead. Its rate is logged as
  penalty/judge_unparsable; a rising rate means the policy is learning to break the judge.

Advantage: TRL's group-relative advantage with scale_rewards="batch": reward minus the mean of its prompt's 8
completions, divided by the standard deviation of the rewards over the whole step. Group scaling would divide by each
group's own SD and so blow judge rounding noise (single replies are rated in 5-10 point steps) in a near-uniform group up
to a full-size advantage; batch scaling keeps a group with a 30-point spread stronger than one with a 5-point spread.

Generation: transformers generate inside TRL (vllm_mode not used). TRL's vLLM integration does support vLLM 0.32, but
on 40 GB A100s colocation does not fit (two bf16 copies of the 7B model plus a 0.5 MB/token KV cache), and server mode
would take one of the four policy GPUs to save a few seconds per step at 128 completions per step, while its LoRA
weight sync merges and unmerges the adapter into bf16 base weights every step. Sampling is calib.SAMPLING (temperature
0.7, top-p 0.8, top-k 20), the sampler the evaluation plays characters with, and at most 200 new tokens (calib's scene
budget). Dropout is off (LoRA dropout 0, disable_dropout), so the sampling policy is the one whose gradient is taken.

Defaults (see the report in the coordinator's brief for the reasons): 16 prompts x 8 completions per step, micro batch
8 per device, lr 2e-5 constant after 10 warmup steps, beta 0.04 (KL to the start model, k3 estimator, logged as kl),
loss "dapo" (token-level, length-unbiased), epsilon 0.2, one iteration per batch (on-policy), LoRA r 16 alpha 32 on
every attention and MLP projection, 240 steps, a checkpoint every 10 steps, eval every 40.

Start model: --base (default olmo3; a calib.MODELS key, a directory, or a model name under /work/nvme/bbmr/kseo1/models)
is the policy's start and the KL reference. With a merged SFT checkpoint (olmo3-7b-pf-sft-<tag>) this is SFT then GRPO.
pf_train.json records the start ("base", and "start" with the start model's own pf_train.json when it has one).

Logs (per optimizer step, in <out>/train/metrics.jsonl and the job log):
- reward (TRL, penalties included), fidelity/mae (penalty-free), fidelity/group_spread (worst - best MAE in a group);
- pull/<D> and pull/<D>_<band>: mean signed error (rating - target) per aimed domain and per target band
  (low < 35 <= mid <= 65 < high, as select.py's report); these show whether the pull shrinks;
- penalty/<name> rates, kl, entropy, completion lengths, judge/seconds; eval_* for the held-out personas.
Rollouts: <out>/train/samples.<rank>of<world>.jsonl, every completion with its Qwen rating, error, reward and penalties,
in bon.py's sample format, so `bon.py judge --run <out>/train --judge gemma` rates them with a held-out judge.

Output: /work/nvme/bbmr/kseo1/models/olmo3-7b-pf-grpo-<tag>/ (merged bf16 model that calib.character_model plays;
adapter/, train/, pf_train.json), as sft.py. Resume: rerun with the same --tag; training continues from the last
checkpoint, and --deadline (epoch seconds; grpo.slurm sets it from the job's end) saves and stops in time.

Usage:
  python3 train/grpo.py train --tag g1 --dry-run              (login node: counts and a prompt, no model)
  torchrun --nproc_per_node 4 train/grpo.py train --tag g1 --judge-url http://127.0.0.1:18011   (grpo.slurm)
  python3 train/grpo.py audit --work /work/nvme/bbmr/kseo1/models/olmo3-7b-pf-grpo-g1/train
  --judge-url fake: a deterministic stand-in judge, for the CPU tests (test_grpo.py) only.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

import common
import calib
import lint
import prompts as P
import sft as S

_spec = importlib.util.spec_from_file_location("pf_select", common.HERE / "select.py")  # not the stdlib's select
SEL = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SEL)

JUDGE = "qwen"  # the training judge; Gemma (and a third family) are held out for evaluation
JUDGE_MAX_NEW = 40  # calib.judge_jobs' budget for judge_reply
NGRAM = 4
MIN_WORDS = 8
PENALTIES = ("word", "copy", "label", "short")
LABEL_RE = re.compile(r"open-mindedness|conscientiousness|extraversion|agreeableness|negative emotionality|"
                      r"percentile|^\s*\**[OCEAN]\**\s*:\s*\d{1,3}\b", re.I | re.M)
# may change between submissions; --max-steps too (the lr is constant after warmup, so a run can be extended)
RUNTIME = ("judge_url", "judge_wait", "judge_timeout", "dry_run", "command", "max_steps")


def band(t):
    return SEL.band(t)


# ---------- prompt set (no torch)

def resolve_base(name):
    """A calib.MODELS key, an existing directory, or a model name under /work/nvme/bbmr/kseo1/models."""
    if name in calib.MODELS:
        return Path(calib.MODELS[name])
    if (common.MODELS_DIR / name / "config.json").exists():
        return common.MODELS_DIR / name
    return common.path(name)


def check_base(base):
    """The start model must be OLMo 3 with the base's chat template, so prompts render as calib.chats renders them for
    OLMo checkpoints (calib.character_model gives every olmo3-7b-pf-* model OLMo's empty system turn)."""
    ref = Path(calib.MODELS[common.BASE])
    if not (base / "config.json").exists():
        raise SystemExit(f"no model at {base}")
    if json.loads((base / "config.json").read_text()).get("model_type") != "olmo3":
        raise SystemExit(f"{base} is not an OLMo 3 model")
    if (base / "chat_template.jinja").read_bytes() != (ref / "chat_template.jinja").read_bytes():
        raise SystemExit(f"{base} has another chat template than {ref}")


def stale(scenes):
    """Ids of scenes whose text the reviewed pool (scenes_train.json) no longer has (select.stale_scenes)."""
    return SEL.stale_scenes({s["id"]: s for s in scenes})


def targets_of(profile, cells):
    """{domain: target} from targets.json for the profile's written cells; must agree with the profile's own copy."""
    out = {}
    for d, c in profile["cells"].items():
        if not c:
            continue
        cell = cells.get((d, *c))
        if cell is None:
            raise SystemExit(f"{profile['id']}: cell {d} {c} is not in {common.TARGETS.name}")
        out[d] = cell["target"]
        if d in profile.get("targets", {}) and abs(profile["targets"][d] - out[d]) > 1e-6:
            raise SystemExit(f"{profile['id']}: target {d} {profile['targets'][d]} differs from targets.json {out[d]}")
    return out


def check_profiles(profiles, cells):
    held = common.heldout_uses(profiles, cells)
    if held:  # held-out text is for evaluation only (make_profiles_train.py)
        pid, d, step, v = held[0]
        raise SystemExit(f"{len(held)} cells of these profiles are held out of training in {common.TARGETS.name} "
                         f"(e.g. {pid} {d} {step} {v}); GRPO never trains on them")
    if len({p["id"] for p in profiles}) != len(profiles):
        raise SystemExit("profile ids are not unique")
    for p in profiles:
        targets_of(p, cells)


def freeze(path, items):
    if not S.is_main():
        return
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    common.write_json(tmp, items)
    os.replace(tmp, path)


def prompt_set(args, work, cells):
    """(profiles, scenes, dropped stale ids). The first start applies the guards to the inputs and freezes them in
    work/; a resume applies them to the frozen copies and refuses a scene that has turned stale since."""
    fp, fs = work / "profiles.json", work / "scenes.json"
    if fp.exists() and fs.exists():
        profiles = json.loads(fp.read_text())
        scenes = common.load_train_scenes(fs)[0]
        now = stale(scenes)
        if now:
            raise SystemExit(f"scenes {sorted(now)} changed in {common.SCENES_TRAIN.name} after this run froze them "
                             f"({fs}); their old text must not train: start a new --tag")
        dropped = set()
    else:
        profiles = P.load_json(common.path(args.profiles))[:args.limit]
        scenes = common.load_train_scenes(args.scenes)[0]
        dropped = stale(scenes)
        scenes = [s for s in scenes if s["id"] not in dropped]
    check_profiles(profiles, cells)
    if not profiles or not scenes:
        raise SystemExit("no profiles or no scenes to train on")
    if not (fp.exists() and fs.exists()) and not args.dry_run:
        work.mkdir(parents=True, exist_ok=True)
        freeze(fp, profiles)
        freeze(fs, scenes)
    return profiles, scenes, dropped


def content_sha(profiles, scenes):
    """The prompt set's hash from its content (the other ranks may not see rank 0's frozen copies yet)."""
    h = hashlib.sha256(json.dumps([profiles, scenes], sort_keys=True).encode())
    h.update(common.TARGETS.read_bytes())
    return h.hexdigest()[:16]


def prompt_rows(profiles, scenes, paragraphs, render):
    """One row per (profile, scene): the rendered prompt and its ids (TRL passes the extra columns to the reward)."""
    return [{"prompt": render(P.scene_prompt(P.persona(p, paragraphs), s["text"])),
             "prompt_id": f"{p['id']}/{s['id']}", "profile": p["id"], "scene": s["id"]} for p in profiles for s in scenes
            if all(p["cells"].get(d) for d in common.aim(s))]  # a domain the persona omits has no target


def split_rows(rows, frac, n_eval, seed):
    """(train rows, eval rows, held-out profiles): sft.held_out's profiles never train; a seeded sample of n_eval of
    their prompts is the eval set."""
    held = S.held_out(sorted({r["profile"] for r in rows}), frac, seed)
    train = [r for r in rows if r["profile"] not in held]
    pool = [r for r in rows if r["profile"] in held]
    ev = sorted(random.Random(seed).sample(pool, min(n_eval, len(pool))), key=lambda r: r["prompt_id"]) if n_eval else []
    return train, ev, sorted(held)


# ---------- reward (no torch)

def penalties(reply, trait_text):
    words = sorted({m.group(0).lower() for m in lint.BANNED_RE.finditer(reply)})
    grams = P.shared_ngrams(reply, trait_text, NGRAM)
    return {"word": bool(words), "copy": bool(grams), "label": bool(LABEL_RE.search(reply)),
            "short": len(reply.split()) < MIN_WORDS, "words": words, "ngrams": sorted(" ".join(g) for g in grams)}


def judge_score(output, aim, targets):
    """(rating on the aimed domains, mean absolute error) from one judge reply; (None, None) if it does not parse."""
    r = P.parse_judge(output)
    if r is None:
        return None, None
    return {d: r[d] for d in aim}, sum(abs(r[d] - targets[d]) for d in aim) / len(aim)


def reward_value(error, pen, weights, unparsable="skip"):
    """- error - the penalties that fire; None (no signal) for an unparsable judge reply unless unparsable="worst"."""
    if error is None:
        if unparsable == "skip":
            return None
        error = 100.0
    return -error - sum(weights[k] for k in PENALTIES if pen[k])


def groups(ids):
    """[(start, end)] of the runs of equal prompt ids: TRL puts a prompt's completions next to each other."""
    out, start = [], 0
    for i in range(1, len(ids) + 1):
        if i == len(ids) or ids[i] != ids[start]:
            out.append((start, i))
            start = i
    return out


class Fidelity:
    """The TRL reward function: rates every completion with the judge and returns reward_value per completion. Logs
    per-completion metrics through TRL's log_metric (averaged over completions and processes each step) and appends
    every completion to the rollout file."""

    def __init__(self, judge, profiles, scenes, cells, paragraphs, weights, unparsable="skip", rollouts=None,
                 model="policy", rank=0):
        self.judge, self.weights, self.unparsable, self.rollouts, self.model, self.rank = (
            judge, weights, unparsable, rollouts, model, rank)
        self.targets = {p["id"]: targets_of(p, cells) for p in profiles}
        self.trait = {p["id"]: P.traits(p, paragraphs) for p in profiles}
        self.scene = {s["id"]: s for s in scenes}
        self.session = f"{int(time.time()) % 10 ** 7}"
        self.trainer = None  # set after the trainer exists, to tell eval from training
        self.calls = 0
        self.last = []  # the last call's records (tests)

    def __call__(self, prompts, completions, profile, scene, prompt_id, trainer_state=None, log_metric=None, **kw):
        log = log_metric or (lambda name, value: None)
        replies = [c.strip() for c in completions]
        t0 = time.time()
        outputs = self.judge([(self.scene[s]["text"], r) for s, r in zip(scene, replies)])
        log("judge/seconds", time.time() - t0)
        ev = self.trainer is not None and not self.trainer.model.training
        step = trainer_state.global_step + (not ev) if trainer_state is not None else 0  # the step it trains
        records, rewards = [], []
        for i, (pid, sid, reply, out) in enumerate(zip(profile, scene, replies, outputs)):
            aim, targets = common.aim(self.scene[sid]), self.targets[pid]
            pen = penalties(reply, self.trait[pid])
            rating, err = judge_score(out, aim, targets)
            r = reward_value(err, pen, self.weights, self.unparsable)
            rewards.append(r)
            for k in PENALTIES:
                log(f"penalty/{k}", float(pen[k]))
            log("penalty/judge_unparsable", float(err is None))
            if err is not None:
                log("fidelity/mae", err)
                for d in aim:
                    e = rating[d] - targets[d]
                    log(f"pull/{d}", e)
                    log(f"pull/{d}_{band(targets[d])}", e)
            records.append({"kind": "scene", "profile": pid, "scene": sid, "valid": bool(reply), "model": self.model,
                            "step": step, "eval": ev, "output": reply, "rating": rating, "error": err, "reward": r,
                            "penalties": [k for k in PENALTIES if pen[k]], "words": pen["words"],
                            "judge_output": None if rating else out})
        for a, b in groups(prompt_id):
            errs = [x["error"] for x in records[a:b] if x["error"] is not None]
            if len(errs) > 1:
                log("fidelity/group_spread", max(errs) - min(errs))
            for k, x in enumerate(records[a:b]):  # bon.py's sample format: id <profile>/<scene>/<sample tag>
                x["sample"] = k
                x["id"] = f"{prompt_id[a]}/{'e' if ev else 'g'}{step}.{self.calls}.{self.rank}.{self.session}.{k}"
        self.calls += 1
        self.last = records
        if self.rollouts is not None:
            with open(self.rollouts, "a") as f:
                f.write("".join(json.dumps(x) + "\n" for x in records))
        return rewards


# ---------- judges

class ServerJudge:
    """The Qwen reply judge on a vLLM OpenAI-compatible server (grpo.slurm starts it). Prompts are rendered here with
    Qwen's own chat template exactly as calib.chats renders them for bon.py judge (no system turn, thinking off) and
    sent to /v1/completions with greedy decoding, so a rating matches the offline judge's up to batch numerics."""

    def __init__(self, url, tokenizer, model=JUDGE, timeout=600, retries=6):
        self.url, self.tok, self.model, self.timeout, self.retries = url.rstrip("/"), tokenizer, model, timeout, retries

    def _request(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def wait(self, seconds, root=None):
        """Until the server answers /v1/models with this model (and, given root, serves that model directory)."""
        end = time.time() + seconds
        while True:
            try:
                served = {m["id"]: m.get("root") for m in self._request("/v1/models")["data"]}
            except (urllib.error.URLError, OSError, ValueError):
                served = None
            if served is not None:
                if self.model not in served:
                    raise SystemExit(f"the judge server at {self.url} serves {sorted(served)}, not {self.model}")
                if root and Path(served[self.model]) != Path(root):
                    raise SystemExit(f"the judge server serves {served[self.model]}, not {root}")
                return
            if time.time() > end:
                raise SystemExit(f"no judge server at {self.url} after {seconds:.0f} s (see the job's judge log)")
            time.sleep(10)

    def __call__(self, pairs):
        if not pairs:
            return []
        texts = calib.chats(self.tok, [{"prompt": P.reply_judge_prompt(s, r)} for s, r in pairs],
                            calib.SYSTEM.get(JUDGE))
        body = {"model": self.model, "prompt": texts, "max_tokens": JUDGE_MAX_NEW, "temperature": 0.0, "top_p": 1.0,
                "top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0.0,
                "frequency_penalty": 0.0, "n": 1}
        for attempt in range(self.retries):
            try:
                choices = self._request("/v1/completions", body)["choices"]
                return [c["text"] for c in sorted(choices, key=lambda c: c["index"])]
            except urllib.error.HTTPError as e:
                if e.code < 500:
                    raise RuntimeError(f"the judge server refused the request: {e.code} {e.read()[:500]!r}") from e
                err = e
            except (urllib.error.URLError, OSError) as e:
                err = e
            time.sleep(5 * 2 ** attempt)
        raise RuntimeError(f"the judge server at {self.url} failed {self.retries} times: {err}")


class FakeJudge:
    """For the CPU tests only (--judge-url fake): ratings from the reply's characters; no answer for an empty reply."""

    def wait(self, *a, **k):
        pass

    def __call__(self, pairs):
        out = []
        for _, reply in pairs:
            h = sum(map(ord, reply))
            out.append("\n".join(f"{d}: {(h * (k + 3)) % 101}" for k, d in enumerate(P.DOMAINS)) if reply.strip()
                       else "There is no response to rate.")
        return out


# ---------- training

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="GRPO training (torchrun), or --dry-run on the login node")
    t.add_argument("--tag", required=True, help="run name: the output is olmo3-7b-pf-grpo-<tag>")
    t.add_argument("--base", default=common.BASE, help="start model and KL reference: a calib.MODELS key, a model "
                   "directory, or a name under /work/nvme/bbmr/kseo1/models (e.g. olmo3-7b-pf-sft-first)")
    t.add_argument("--out-root", default=str(common.MODELS_DIR))
    t.add_argument("--profiles", default="train/profiles_train.json")
    t.add_argument("--scenes", help="default: scenes_train.json (a run's frozen scenes.json works; stale ones drop)")
    t.add_argument("--limit", type=int, help="keep the first N profiles")
    t.add_argument("--judge-url", default="http://127.0.0.1:18011", help="vLLM server of the Qwen judge, or fake")
    t.add_argument("--judge-wait", type=float, default=1500, help="seconds to wait for the judge server")
    t.add_argument("--judge-timeout", type=float, default=600, help="seconds per judge request")
    t.add_argument("--num-generations", type=int, default=8, help="completions per prompt (the group)")
    t.add_argument("--prompts-per-step", type=int, default=16)
    t.add_argument("--micro-batch", type=int, default=8, help="completions per device per forward/backward")
    t.add_argument("--gen-chunks", type=int, default=1,
                   help="generate each step's completions in this many rounds (less KV cache memory, slower)")
    t.add_argument("--max-new", type=int, default=200, help="new tokens per reply (calib's scene budget)")
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--warmup-steps", type=int, default=10)
    t.add_argument("--beta", type=float, default=0.04, help="KL coefficient to the start model")
    t.add_argument("--epsilon", type=float, default=0.2)
    t.add_argument("--loss-type", default="dapo")
    t.add_argument("--scale-rewards", default="batch", choices=["batch", "group", "none"])
    t.add_argument("--max-steps", type=int, default=240)
    t.add_argument("--save-every", type=int, default=10)
    t.add_argument("--eval-every", type=int, default=40)
    t.add_argument("--eval-prompts", type=int, default=32, help="held-out-persona prompts per eval (0: no eval)")
    t.add_argument("--eval-generations", type=int, default=4)
    t.add_argument("--eval-frac", type=float, default=0.05, help="share of the profiles that never train")
    t.add_argument("--r", type=int, default=16)
    t.add_argument("--alpha", type=int, default=32)
    t.add_argument("--dropout", type=float, default=0.0)
    for k, w in (("word", 25.0), ("copy", 50.0), ("label", 50.0), ("short", 50.0)):
        t.add_argument(f"--penalty-{k}", type=float, default=w)
    t.add_argument("--unparsable", choices=["skip", "worst"], default="skip")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--deadline", type=float, help="epoch seconds: save and stop before this")
    t.add_argument("--reserve", type=float, default=240, help="seconds kept before --deadline for the last save")
    t.add_argument("--merge-reserve", type=float, default=480, help="seconds the merge needs before --deadline")
    t.add_argument("--cpu", action="store_true", help="CPU and float32 (tests)")
    t.add_argument("--no-merge", action="store_true")
    t.add_argument("--dry-run", action="store_true")
    a = sub.add_parser("audit", help="Qwen vs held-out judges on the saved rollouts, by training step (plain python3)")
    a.add_argument("--work", required=True, help="<out>/train of a GRPO run")
    a.add_argument("--bins", type=int, default=6)
    return ap.parse_args(argv)


def batch_shape(args, world):
    """(gradient accumulation steps, steps per generation) for prompts-per-step x num-generations completions per
    optimizer step over world processes; every process generates whole groups."""
    per_step = args.prompts_per_step * args.num_generations
    if per_step % (args.micro_batch * world):
        raise SystemExit(f"{per_step} completions per step do not split into micro batches of {args.micro_batch} on "
                         f"{world} processes")
    ga = per_step // (args.micro_batch * world)
    if ga % args.gen_chunks or (args.micro_batch * ga // args.gen_chunks) % args.num_generations:
        raise SystemExit(f"--gen-chunks {args.gen_chunks} does not leave whole groups of {args.num_generations} per "
                         "process and generation")
    if args.eval_prompts and args.micro_batch % args.eval_generations:
        raise SystemExit("--micro-batch must be a multiple of --eval-generations")
    return ga, ga // args.gen_chunks


def metrics_callback(work):
    from transformers import TrainerCallback
    show = [("reward", "+.1f"), ("fidelity/mae", ".1f"), ("kl", ".4f")] + [
        (f"penalty/{k}", ".0%") for k in (*PENALTIES, "judge_unparsable")]

    class Metrics(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            if not state.is_world_process_zero or not logs:
                return
            with (work / "metrics.jsonl").open("a") as f:
                f.write(json.dumps({"step": state.global_step, "time": round(time.time()), **logs}) + "\n")
            pre = "eval_" if any(k.startswith("eval_") for k in logs) else ""
            num = lambda k: isinstance(logs.get(k), (int, float))
            parts = [f"{k.split('/')[-1]} {format(logs[pre + k], f)}" for k, f in show if num(pre + k)]
            cut = len(pre) + len("pull/")
            parts += [f"{k[cut:]} {logs[k]:+.0f}" for k in sorted(logs)
                      if k.startswith(pre + "pull/") and "_" in k[cut:] and num(k)]
            if parts:
                print(f"[grpo{' eval' if pre else ''}] step {state.global_step}: " + ", ".join(parts), flush=True)

    return Metrics()


def start_info(base):
    """The start model: its path, and its own pf_train.json (stage, base, data) when it is a fine-tuned checkpoint."""
    info = {"path": str(base), "name": base.name}
    for k, v in calib.MODELS.items():
        if Path(v) == base:
            info |= {"model": k, "revision": calib.REVISIONS[k]}
    f = base / "pf_train.json"
    if f.exists():
        prov = json.loads(f.read_text())
        info["pf_train"] = {k: prov.get(k) for k in ("stage", "base", "data", "data_sha", "metrics")}
    return info


def train(args):
    base = resolve_base(args.base)
    out = Path(args.out_root) / f"olmo3-7b-pf-grpo-{args.tag}"
    work = out / "train"
    if not args.dry_run:
        common.use_env(common.TRAIN_ENV)  # before anything is written: the script restarts in the training env
        common.runtime_env()
    cells = common.load_cells()
    profiles, scenes, dropped = prompt_set(args, work, cells)
    paragraphs = P.load_paragraphs()
    if args.dry_run:
        rows = prompt_rows(profiles, scenes, paragraphs, lambda p: p)
        tr, ev, held = split_rows(rows, args.eval_frac, args.eval_prompts, args.seed)
        print(f"[grpo] start {base}; {len(profiles)} profiles ({len(held)} held out), {len(scenes)} scenes "
              f"({len(dropped)} stale dropped: {' '.join(sorted(dropped))}); {len(tr)} training prompts, {len(ev)} eval "
              f"prompts; {args.prompts_per_step} x {args.num_generations} completions per step for {args.max_steps} "
              f"steps\n---\n{tr[0]['prompt']}\n---")
        return
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    check_base(base)
    state = S.status(work)["state"]
    if state == "merged":
        S.log(f"[grpo] {out} is done (status.json); nothing to do")
        return
    args.data = [str(work / "profiles.json"), str(work / "scenes.json"), str(common.TARGETS)]  # recorded at the merge
    if S.is_main():  # a refused resume ends rank 0, and torchrun then stops the others
        S.check_args(work, argparse.Namespace(**{k: v for k, v in vars(args).items() if k not in RUNTIME}),
                     content_sha(profiles, scenes))
    if state == "trained":
        S.finish(None, args, work, out, base, "grpo", S.status(work).get("metrics", {}))
        record_start(out, work, base)
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    if args.cpu and "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(base)
    tok.padding_side = "left"
    render = lambda p: common.render(tok, p)
    rows = prompt_rows(profiles, scenes, paragraphs, render)
    train_rows, eval_rows, held = split_rows(rows, args.eval_frac, args.eval_prompts, args.seed)
    for r in train_rows[:3] + eval_rows[:1]:  # the rendering inference uses (calib.chats)
        raw = P.scene_prompt(P.persona(next(p for p in profiles if p["id"] == r["profile"]), paragraphs),
                             next(s for s in scenes if s["id"] == r["scene"])["text"])
        if r["prompt"] != calib.chats(tok, [{"prompt": raw}], common.SYSTEM)[0]:
            raise SystemExit("a training prompt is not rendered as calib.chats renders it")
    if S.is_main():
        common.write_json(work / "split.json", {"eval_profiles": held, "train_prompts": len(train_rows),
                                                "eval_prompts": len(eval_rows), "stale_dropped": sorted(dropped)})
    S.log(f"[grpo] start {base}; {len(train_rows)} training prompts ({len(profiles) - len(held)} profiles x "
          f"{len(scenes)} scenes), {len(eval_rows)} eval prompts of {len(held)} held-out profiles; "
          f"{len(dropped)} stale scenes dropped")

    world, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    ga, spg = batch_shape(args, world)
    if args.judge_url == "fake":
        judge = FakeJudge()
    else:
        judge = ServerJudge(args.judge_url, AutoTokenizer.from_pretrained(calib.MODELS[JUDGE]),
                            timeout=args.judge_timeout)
    rollouts = work / f"samples.{rank}of{world}.jsonl"
    common.repair_tail(rollouts)
    weights = {k: getattr(args, f"penalty_{k}") for k in PENALTIES}
    reward = Fidelity(judge, profiles, scenes, cells, paragraphs, weights, args.unparsable, rollouts,
                      f"olmo3-7b-pf-grpo-{args.tag}/hf", rank)
    model = S.load_model(base, args.cpu)
    judge.wait(args.judge_wait, root=calib.MODELS[JUDGE])  # the server loads while the policy loads
    config = GRPOConfig(
        output_dir=str(work), per_device_train_batch_size=args.micro_batch, per_device_eval_batch_size=args.micro_batch,
        gradient_accumulation_steps=ga, steps_per_generation=spg, num_generations=args.num_generations,
        num_generations_eval=args.eval_generations, max_completion_length=args.max_new,
        temperature=calib.SAMPLING["temperature"], top_p=calib.SAMPLING["top_p"], top_k=calib.SAMPLING["top_k"],
        generation_kwargs={"use_cache": True}, beta=args.beta, epsilon=args.epsilon, loss_type=args.loss_type,
        scale_rewards=args.scale_rewards, num_iterations=1, learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup", warmup_steps=args.warmup_steps, max_steps=args.max_steps,
        weight_decay=0.0, max_grad_norm=1.0, bf16=not args.cpu, use_cpu=args.cpu, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=1, save_strategy="steps",
        save_steps=args.save_every, save_total_limit=2, eval_strategy="steps" if eval_rows else "no",
        eval_steps=args.eval_every, seed=args.seed, data_seed=args.seed, report_to="none",
        remove_unused_columns=False, disable_dropout=True, shuffle_dataset=True, dataloader_num_workers=0,
        ddp_find_unused_parameters=False, optim="adamw_torch" if args.cpu else "adamw_torch_fused",
        log_completions=False, mask_truncated_completions=False)
    callback = S.deadline_callback(args.deadline, args.reserve)
    trainer = GRPOTrainer(model=model, reward_funcs=[reward], args=config, train_dataset=Dataset.from_list(train_rows),
                          eval_dataset=Dataset.from_list(eval_rows) if eval_rows else None, processing_class=tok,
                          peft_config=S.lora(args), callbacks=[callback, metrics_callback(work)])
    reward.trainer = trainer
    for r in train_rows[:3]:  # TRL's own tokenization of the rendered prompt must be the inference tokenization
        if trainer.processing_class(text=[r["prompt"]])["input_ids"][0] != tok(r["prompt"], add_special_tokens=False)[
                "input_ids"]:
            raise SystemExit("TRL tokenizes the prompt differently from the inference rendering")
    if S.is_main():
        trainer.model.print_trainable_parameters()
        S.log(f"[grpo] {world} processes x micro batch {args.micro_batch} x {ga} accumulation = "
              f"{args.prompts_per_step} prompts x {args.num_generations} completions per step, {args.gen_chunks} "
              f"generation round(s) per step")
    resume = S.last_checkpoint(work)
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=resume)
    if callback.hit and trainer.state.global_step < trainer.state.max_steps:
        S.status(work, "training", step=trainer.state.global_step, of=trainer.state.max_steps)
        S.log(f"[grpo] stopped at step {trainer.state.global_step} of {trainer.state.max_steps} before the deadline; "
              "resubmit to continue")
        return
    metrics = {"train_loss": result.training_loss, "steps": trainer.state.global_step,
               "train_seconds": round(time.time() - t0)}
    S.log(f"[grpo] done: {metrics}")
    S.finish(trainer, args, work, out, base, "grpo", metrics)
    record_start(out, work, base)


def record_start(out, work, base):
    """pf_train.json (written by sft.finish at the merge) gains the start model's own provenance."""
    f = out / "pf_train.json"
    if S.is_main() and S.status(work)["state"] == "merged" and f.exists():
        info = json.loads(f.read_text())
        info["start"] = start_info(base)
        common.write_json(f, info)


# ---------- audit: the training judge against held-out judges on the same rollouts

def audit(args):
    work = common.path(args.work)
    profiles = {p["id"]: p for p in json.loads((work / "profiles.json").read_text())}
    scenes = {s["id"]: s for s in json.loads((work / "scenes.json").read_text())}
    cells = common.load_cells()
    targets = {pid: targets_of(p, cells) for pid, p in profiles.items()}
    rolls = {}
    for f in sorted(work.glob("samples.*of*.jsonl")):
        for r in common.read_jsonl(f):
            if not r.get("eval"):
                rolls.setdefault(r["id"], r)
    ratings = defaultdict(dict)  # judge -> sample id -> aimed-domain rating
    for sid, r in rolls.items():
        if r["rating"]:
            ratings[JUDGE][sid] = r["rating"]
    others = sorted({f.name.split(".")[0][len("reply_"):] for f in work.glob("reply_*.jsonl")} - {JUDGE})
    for j in others:
        for f in sorted(work.glob(f"reply_{j}*.jsonl")):
            for r in common.read_jsonl(f):
                v = P.parse_judge(r["output"]) if r.get("valid") else None
                if v and r["sample_id"] in rolls:
                    ratings[j].setdefault(r["sample_id"], v)
    if not rolls:
        raise SystemExit(f"no rollouts in {work}")
    judges = (JUDGE, *others)
    ids_all = set.intersection(*(set(ratings[j]) for j in judges))  # the rollouts every judge rated
    steps = sorted({rolls[i]["step"] for i in ids_all})
    size = max(1, -(-len(steps) // args.bins))
    print(f"{len(rolls)} training rollouts; judges: {JUDGE} (the training judge)"
          + (f", held out: {', '.join(others)}" if others else
             ", no held-out judge yet (python train/bon.py judge --run <work> --judge gemma)")
          + f"; {len(ids_all)} rated by all of them.\nMAE, and signed error (rating - target) per aimed domain:")
    print(f"{'steps':>11}{'n':>6}" + "".join(f"{'MAE ' + j:>12}" for j in judges)
          + "".join(f"{d + ' ' + j[:5]:>11}" for d in P.DOMAINS for j in judges))
    for k in range(0, len(steps), size):
        b = set(steps[k:k + size])
        ids = [i for i in ids_all if rolls[i]["step"] in b]
        dom = {i: common.aim(scenes[rolls[i]["scene"]]) for i in ids}
        tgt = {i: targets[rolls[i]["profile"]] for i in ids}
        line = f"{f'{min(b)}-{max(b)}':>11}{len(ids):>6}"
        for j in judges:
            line += SEL.fmt(SEL.mean(sum(abs(ratings[j][i][d] - tgt[i][d]) for d in dom[i]) / len(dom[i])
                                     for i in ids), "12.1f")
        for d in P.DOMAINS:
            for j in judges:
                line += SEL.fmt(SEL.mean(ratings[j][i][d] - tgt[i][d] for i in ids if d in dom[i]), "+11.1f")
        print(line)


def main(argv=None):
    args = parse_args(argv)
    if args.command == "audit":
        audit(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
