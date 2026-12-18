"""Big Five calibration pilot (DESIGN.md). Every call is appended to <out> and finished calls are skipped, so a job
that times out is simply resubmitted.

--phase character: every profile takes BFI-2 twice and IPIP-50 once and answers every scene (Qwen3.6, SPEC D6 (c)).
--character picks the model that plays the characters (default qwen; olmo3, olmo3-dpo, olmo3-sft are the OLMo 3 7B
post-training stages, for the default-pull check before fine-tuning). One output file holds one character model.
--phase judge --judge qwen|gemma: a judge with no persona rates the five domains from all scene replies, from the
held-out scene replies only, from each scene reply alone (judge_reply, the per-reply signal for picking training
replies), and from the persona's trait text itself (greedy). It also fills the BFI-2 in observer wording from all
scene replies, with X for items the replies give no evidence on. The Gemma judge is a different family (SPEC D4).
--judge gptoss (gpt-oss-120b, a third family) is for evaluation only: it rates results files like the other two, but
never picks, weights or rewards training data (EVAL_JUDGES; train/ and drift_pilot read JUDGES).
--limit N keeps the first N profiles (smoke test); --profiles picks the profile file (profiles_s3.json for stage 3).
--seed sets the sampling seed (default 0); a retest of the same profiles uses another seed and another --out.
--engine vllm|hf: vLLM (default; re-executes this script with the vLLM env's Python) or transformers generate.
"""
import argparse
import datetime
import faulthandler
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import prompts as P

# Qwen copied byte-for-byte from mbti_pilot's download (/scratch/bbmr/zwang60/w2v_video/IST574/qwen36/model, sizes
# checked against its installation.json) to the flash tier: loading it from the HDD tier took 4 to 32 minutes.
MODELS = {"qwen": Path("/work/nvme/bbmr/kseo1/models/qwen36-35b-a3b"),
          "gemma": Path("/work/nvme/bbmr/kseo1/models/gemma-4-31B-it"),
          # OLMo 3 7B, dense, another family than both judges; its SFT, DPO and final (RL) checkpoints are all public,
          # so the default pull can be traced through post-training (2026-11-21, fine-tuning direction).
          "olmo3": Path("/work/nvme/bbmr/kseo1/models/olmo3-7b-instruct"),
          "olmo3-dpo": Path("/work/nvme/bbmr/kseo1/models/olmo3-7b-instruct-dpo"),
          "olmo3-sft": Path("/work/nvme/bbmr/kseo1/models/olmo3-7b-instruct-sft"),
          # gpt-oss-120b (Apache-2.0, ungated): a third family for an evaluation-only judge (2026-11-22). MoE, 117B
          # parameters with 5.1B active, MXFP4 experts; on Ampere vLLM runs them with Marlin and attention with
          # TRITON_ATTN, the backend there that supports its attention sinks.
          "gptoss": Path("/work/nvme/bbmr/kseo1/models/gpt-oss-120b")}
REVISIONS = {"qwen": "995ad96", "gemma": "842da3794eaa0b77d5f08bae87a17459d91ff475",
             "olmo3": "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc",
             "olmo3-dpo": "b33130b7de49f0c2553b5c2b3bc8409ff3e627d1",
             "olmo3-sft": "e1452fc572d51966ff4aaeb25118b891eb93e549",
             "gptoss": "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"}
JUDGES = ("qwen", "gemma")  # they also pick the training data: train/ (common.JUDGES) and drift_pilot read this tuple
# The DPO pairs were picked with the Qwen and Gemma reply judges, so a gain those two measure could be the model
# learning their taste. A judge of another family, kept out of JUDGES so that no training step can read it, checks that.
EVAL_JUDGES = ("gptoss",)
assert not set(JUDGES) & set(EVAL_JUDGES)
# With no system turn, OLMo 3's chat template writes its own ("You are a helpful function-calling AI assistant. ..."),
# an assistant identity the default-pull check would measure along with the model. An empty system turn keeps it out,
# as close as the template allows to Qwen's prompt, which has no system turn at all (checked 2026-11-21).
SYSTEM = {"olmo3": "", "olmo3-dpo": "", "olmo3-sft": ""}
# gpt-oss writes the harmony format: its reasoning in an analysis channel, then the answer in a final channel. Its chat
# template takes a reasoning effort (low, medium or high; medium when unset); low is the least it knows. The template
# also writes today's date into its system message, so the date is fixed: a resumed or repeated run then renders the
# same prompts. Without a system turn (SYSTEM) the template writes no developer message, as Qwen's prompts have none.
HARMONY = {"gptoss": {"reasoning_effort": "low",
                      "strftime_now": lambda fmt: datetime.date(2026, 11, 22).strftime(fmt)}}
REASONING_TOKENS = 4096  # added to every call's answer budget for the analysis channel
HARMONY_MAX_LEN = 16384  # with that budget; the longest judge prompt (observer form) is about 3,900 tokens
# A final-channel message, <|channel|>final<|message|>...<|end|>, or <|return|> where the turn ends.
HARMONY_FINAL = re.compile(r"<\|channel\|>\s*final\s*(?:<\|constrain\|>[^<]*)?<\|message\|>(.*?)"
                           r"(?=<\|(?:end|return|call|start)\|>|$)", re.S)
# Fine-tuned OLMo 3 checkpoints (train/sft.py, train/dpo.py) play characters by their directory name; they keep the
# base's chat template and get its empty system turn.
FINETUNED = Path("/work/nvme/bbmr/kseo1/models")
# transformers generate ran about 20x slower here than in mbti_pilot (DECISIONS.md, smoke tests); vLLM loads its kernels
# once and replays CUDA graphs. A job script that starts the other env's Python is re-executed with the right one.
ENVS = {"hf": Path("/scratch/bbmr/kseo1/envs/qwen36"), "vllm": Path("/work/nvme/bbmr/kseo1/envs/vllm")}
SAMPLING = {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20}  # SPEC D6 (c), as in duo_town
GREEDY = {"do_sample": False}
MAX_ATTEMPTS = 3  # a reply that does not parse is asked again
N_BFI2 = 2
CACHE = Path("/work/nvme/bbmr/kseo1/cache")  # Triton/inductor/torch caches off the home NFS, as mbti_pilot sets them
# Smoke tests 2026-10-22/23: about 1 generated token per second per sequence with the process mostly idle on CPU
# (sacct cpu 3-6 min in 55), against about 80 tokens/s in mbti_pilot on the same A40s. Below this rate after the
# first batches the job stops instead of burning its allocation, leaving its timings and stack dumps in the log.
MIN_TOKENS_PER_S, GUARD_BATCHES = 10, 3


def character_jobs(profiles, paragraphs, scenes, insts):
    jobs = []
    for p in profiles:
        text = P.persona(p, paragraphs)
        for name, n_admin in (("bfi2", N_BFI2), ("ipip50", 1)):
            inst = insts[name]
            for a in range(n_admin):
                jid = f"{p['id']}/{name}_{a}"
                order = P.item_order(jid, inst)
                jobs.append({"id": jid, "kind": name, "profile": p["id"], "order": order,
                             "prompt": P.questionnaire_prompt(text, inst, order), "max_new_tokens": 8 * len(order)})
        for s in scenes:
            jobs.append({"id": f"{p['id']}/{s['id']}", "kind": "scene", "profile": p["id"],
                         "prompt": P.scene_prompt(text, s["text"]), "max_new_tokens": 200})
    return jobs


def judge_jobs(profiles, paragraphs, scenes, records, judge, insts):
    """Scene judge on all replies and on the held-out replies (when there are any), the observer form on all replies,
    and the story judge; only for profiles whose replies are all in. The reply judge rates every reply that is in."""
    replies = {r["id"]: r["output"] for r in records if r["kind"] == "scene" and r["valid"]}
    held = [s for s in scenes if s["source"] == "held-out"]
    jobs = []
    for p in profiles:
        for kind, subset in (("judge_all", scenes), ("judge_heldout", held)):
            rs = [replies.get(f"{p['id']}/{s['id']}") for s in subset]
            if subset and all(rs):
                jobs.append({"id": f"{p['id']}/{kind}_{judge}", "kind": kind, "profile": p["id"], "judge": judge,
                             "prompt": P.judge_prompt([s["text"] for s in subset], rs), "max_new_tokens": 40})
        for s in scenes:
            r = replies.get(f"{p['id']}/{s['id']}")
            if r:
                jobs.append({"id": f"{p['id']}/{s['id']}/reply_{judge}", "kind": "judge_reply", "profile": p["id"],
                             "scene": s["id"], "judge": judge, "prompt": P.reply_judge_prompt(s["text"], r),
                             "max_new_tokens": 40})
        rs = [replies.get(f"{p['id']}/{s['id']}") for s in scenes]
        if all(rs):
            jid, inst = f"{p['id']}/observer_{judge}", insts["bfi2"]
            order = P.item_order(jid, inst)
            jobs.append({"id": jid, "kind": "observer", "profile": p["id"], "judge": judge, "order": order,
                         "prompt": P.observer_prompt([s["text"] for s in scenes], rs, inst, order),
                         "max_new_tokens": 10 * len(order)})
        text = P.traits(p, paragraphs)
        if text:
            jobs.append({"id": f"{p['id']}/story_{judge}", "kind": "story", "profile": p["id"], "judge": judge,
                         "prompt": P.story_judge_prompt(text), "max_new_tokens": 40})
    return jobs


def is_valid(kind, output, insts):
    if kind in insts:
        return P.parse_answers(output, insts[kind]) is not None
    if kind in ("judge_all", "judge_heldout", "judge_reply", "story"):
        return P.parse_judge(output) is not None
    if kind == "observer":
        return P.parse_observer(output, insts["bfi2"]) is not None
    return bool(output.strip())


def character_model(name):
    """(path, system turn): a MODELS key, or a fine-tuned checkpoint olmo3-7b-pf-<stage>-<tag> under FINETUNED."""
    if name in MODELS:
        return MODELS[name], SYSTEM.get(name)
    path = FINETUNED / name
    if name.startswith("olmo3-7b-pf-") and (path / "config.json").exists():
        return path, SYSTEM["olmo3"]
    sys.exit(f"unknown model {name}: not in MODELS, and no {path}/config.json")


def load_records(path):
    """A job killed while writing leaves a cut-off last line (or one without its newline, so the next record would be
    glued onto it). That line is dropped and the file rewritten whole-lined, so the resumed run appends cleanly."""
    if not path.exists():
        return []
    text = path.read_text()
    lines = text.splitlines()
    records = []
    for k, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if k != len(lines) - 1:
                raise
            print(f"[resume] {path.name}: dropped a cut-off last line", flush=True)
            lines = lines[:-1]
    if len(lines) != len(text.splitlines()) or (text and not text.endswith("\n")):
        path.write_text("".join(line + "\n" for line in lines))
    return records


def harmony_final(text):
    """The answer in a harmony completion decoded with its special tokens: the text of the last final-channel message.
    "" when there is none (e.g. the reasoning used up the token budget), so the call counts as invalid. The analysis
    channel is never parsed: its drafts can look like an answer."""
    found = HARMONY_FINAL.findall(text)
    return found[-1].strip() if found else ""


def run(jobs, records, generate, batch, sampling, out, insts, model_name, final=None):
    """final maps a completion to its answer (harmony_final for a reasoning model); the record then keeps the whole
    completion as "raw", and "output" and the validity check see only the answer."""
    while True:
        tries = Counter(r["id"] for r in records)
        ok = {r["id"] for r in records if r["valid"]}
        todo = [j for j in jobs if j["id"] not in ok and tries[j["id"]] < MAX_ATTEMPTS]
        if not todo:
            return
        todo.sort(key=lambda j: len(j["prompt"]))  # similar lengths in a batch waste less padding
        print(f"[run] {len(todo)} calls ({Counter(j['kind'] for j in todo)})", flush=True)
        # faulthandler.dump_traceback_later(300, repeat=True)  # off 2026-12-17: its all-thread dump segfaulted Python 3.12 mid-run (interp_pilot steer jobs 25417269, 25428908)
        made, spent = 0, 0.0
        for b, s in enumerate(range(0, len(todo), batch)):
            part = todo[s:s + batch]
            t0 = time.time()
            texts, n, note = generate(part, sampling)
            dt = time.time() - t0
            made, spent = made + n, spent + dt
            print(f"[time] batch {b}: {len(part)} seqs, {note}, {dt:.1f} s ({n / dt:.1f} tok/s)", flush=True)
            if b + 1 == GUARD_BATCHES and made / spent < MIN_TOKENS_PER_S:
                sys.exit(f"[guard] {made / spent:.1f} tok/s over {GUARD_BATCHES} batches, below {MIN_TOKENS_PER_S}; "
                         "stopping (see [time] lines and the stack dumps above)")
            with out.open("a") as f:
                for j, t in zip(part, texts):
                    answer = final(t) if final else t
                    r = {"id": j["id"], "kind": j["kind"], "profile": j["profile"], "attempt": tries[j["id"]] + 1,
                         "valid": is_valid(j["kind"], answer, insts), "model": model_name, "sampling": sampling,
                         "prompt": j["prompt"], "output": answer.strip()}
                    if final:
                        r["raw"] = t.strip()
                    r |= {k: v for k, v in j.items() if k not in r and k != "max_new_tokens"}  # e.g. order, judge
                    records.append(r)
                    f.write(json.dumps(r) + "\n")
            print(f"[run] {s + len(part)}/{len(todo)} done", flush=True)
        # faulthandler.cancel_dump_traceback_later()


def chats(tok, part, system=None, template=None):
    """template: extra chat-template variables (HARMONY's, for gpt-oss); the other models render without any."""
    head = [] if system is None else [{"role": "system", "content": system}]
    return [tok.apply_chat_template(head + [{"role": "user", "content": j["prompt"]}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False, **(template or {}))
            for j in part]


def load_vllm(path, seed, system=None, harmony=None):
    """generate(part, sampling) -> (texts, generated tokens, note) with vLLM, tensor-parallel over all GPUs. The
    prompts are rendered with the same chat template call as the transformers path. harmony (HARMONY's template
    variables, for gpt-oss): a longer context, REASONING_TOKENS on top of each call's answer budget, and completions
    decoded with their special tokens, which mark the channels; the caller takes the answer with harmony_final."""
    t0 = time.time()
    import torch
    # FlashInfer's top-k/top-p sampler is JIT-compiled at warm-up and failed there (jobs 23160416, 23161083: no ninja);
    # vLLM's PyTorch sampler needs no build step.
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM, SamplingParams
    llm = LLM(model=str(path), tensor_parallel_size=torch.cuda.device_count(), dtype="bfloat16",
              max_model_len=HARMONY_MAX_LEN if harmony else 8192,
              gpu_memory_utilization=0.90, seed=seed, language_model_only=True, enable_prefix_caching=True,
              generation_config="vllm",  # the checkpoint's own sampling defaults must not fill unset fields (SPEC D5)
              disable_custom_all_reduce=True)  # its CUDA IPC failed in graph capture on Delta (job 23159629); NCCL works
    tok = llm.get_tokenizer()
    print(f"[load] {path.name} with vLLM in {time.time() - t0:.0f} s", flush=True)

    budget, decode = (REASONING_TOKENS, {"skip_special_tokens": False}) if harmony else (0, {})

    def generate(part, sampling):
        params = [SamplingParams(temperature=sampling.get("temperature", 0.0) if sampling["do_sample"] else 0.0,
                                 top_p=sampling.get("top_p", 1.0), top_k=sampling.get("top_k", -1),
                                 max_tokens=j["max_new_tokens"] + budget, **decode) for j in part]
        outs = llm.generate(chats(tok, part, system, harmony), params, use_tqdm=False)
        return [o.outputs[0].text for o in outs], sum(len(o.outputs[0].token_ids) for o in outs), "vllm"
    return generate


def load_hf(path, seed, system=None):
    # Our env lives on Lustre (mbti_pilot's torch came from the home NFS). With lazy module loading every new kernel
    # shape pages its code in from the multi-GB CUDA libraries there, which matches the stalls seen (process idle on
    # CPU, GPUs underused; mbti_pilot's own diagnostic caught python in cl_sync_io_wait). Load them all once at start.
    os.environ.setdefault("CUDA_MODULE_LOADING", "EAGER")
    t0 = time.time()
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    max_memory = {i: int(torch.cuda.mem_get_info(i)[0] * 0.92) for i in range(torch.cuda.device_count())}
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map="auto",
                                                        max_memory=max_memory, attn_implementation="sdpa").eval()
    if any(str(d) in {"cpu", "disk"} for d in model.hf_device_map.values()):
        raise RuntimeError("The BF16 model did not fit on the allocated GPUs")
    print(f"[load] {path.name} in {time.time() - t0:.0f} s; devices {Counter(map(str, model.hf_device_map.values()))}; "
          f"experts {getattr(model.config.get_text_config(), '_experts_implementation', None)}", flush=True)

    def generate(part, sampling):
        enc = tok(chats(tok, part, system), return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=max(j["max_new_tokens"] for j in part),
                                 pad_token_id=tok.pad_token_id, **sampling)
        new = gen[:, enc["input_ids"].shape[1]:]
        note = f"prompt {enc['input_ids'].shape[1]} tok, {new.shape[1]} steps"
        return tok.batch_decode(new, skip_special_tokens=True), int((new != tok.pad_token_id).sum()), note
    return generate


def versions(out, profiles, args):
    """Hashes of everything that shapes a prompt, written next to the results (one file per output)."""
    files = sorted(P.PARAGRAPH_DIR.glob("[OCEAN].json")) + sorted(P.PARAGRAPH_V2.glob("[OCEAN].json")) + [
        P.HERE / f for f in ("scenes.json", "scenes_heldout.json", profiles, "prompts.py", "calib.py", "methods.py",
                             "data/bfi2.json", "data/ipip50.json")]
    v = {"files": {str(f.relative_to(P.HERE)): hashlib.sha256(f.read_bytes()).hexdigest()[:16]
                   for f in files if f.exists()},
         "models": {k: f"{MODELS[k]}@{REVISIONS[k]}" for k in MODELS}, "sampling": SAMPLING,
         "args": vars(args) | {"out": str(out.relative_to(P.HERE)), "profiles": profiles}}
    path = out.with_suffix(f".versions_{args.phase}{'_' + args.judge if args.phase == 'judge' else ''}.json")
    path.write_text(json.dumps(v, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=["character", "judge"], required=True)
    ap.add_argument("--judge", choices=JUDGES + EVAL_JUDGES, default="qwen",
                    help=f"{' and '.join(JUDGES)} also pick training data; {', '.join(EVAL_JUDGES)} only evaluates")
    ap.add_argument("--character", default="qwen",
                    help=f"model that plays the characters: {', '.join(MODELS)}, or olmo3-7b-pf-<stage>-<tag>")
    ap.add_argument("--kinds", help="judge phase: comma-separated job kinds to run, e.g. judge_reply (default: all)")
    ap.add_argument("--engine", choices=list(ENVS), default="vllm")
    ap.add_argument("--batch", type=int, help="calls per batch (default: 16 for hf, 512 for vllm)")
    ap.add_argument("--limit", type=int)
    # Several outputs in one process load the model once (an interactive job has 58 minutes, and loading Qwen or Gemma
    # takes 7-11 of them); --profiles pairs with --out in order, or one file serves them all.
    ap.add_argument("--profiles", nargs="+", default=["profiles.json"])
    # A test-retest run replays the same prompts; with the same seed and batches the samples would repeat.
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", nargs="+", default=["results/calib.jsonl"])
    args = ap.parse_args()
    if len(args.profiles) not in (1, len(args.out)):
        ap.error("give one --profiles file, or one per --out")
    if (args.character if args.phase == "character" else args.judge) in HARMONY and args.engine != "vllm":
        ap.error("gpt-oss (harmony format) runs with --engine vllm only")
    if Path(sys.prefix) != ENVS[args.engine]:
        os.execv(ENVS[args.engine] / "bin" / "python", [str(ENVS[args.engine] / "bin" / "python"), "-u", *sys.argv])
    # The env is never activated, so tools it ships (ninja for JIT builds) are not on PATH unless added here.
    os.environ["PATH"] = f"{Path(sys.prefix) / 'bin'}:{os.environ.get('PATH', '')}"
    for var, sub in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TORCH_HOME", "torch"),
                     ("VLLM_CACHE_ROOT", "vllm"), ("FLASHINFER_WORKSPACE_BASE", "flashinfer")):
        os.environ.setdefault(var, str(CACHE / sub))
    batch = args.batch or {"hf": 16, "vllm": 512}[args.engine]

    paragraphs, scenes = P.load_paragraphs(), P.load_scenes()
    insts = {name: P.load_instrument(name) for name in ("bfi2", "ipip50")}
    name, sampling = (args.character, SAMPLING) if args.phase == "character" else (args.judge, GREEDY)
    path, system = character_model(name) if args.phase == "character" else (MODELS[name], SYSTEM.get(name))
    harmony = HARMONY.get(name)
    runs = []
    for out, prof in zip(args.out, args.profiles * len(args.out) if len(args.profiles) == 1 else args.profiles):
        out = P.HERE / out
        out.parent.mkdir(exist_ok=True)
        versions(out, prof, args)
        profiles = P.load_json(prof)[:args.limit]
        records = load_records(out)
        if args.phase == "character":
            jobs = character_jobs(profiles, paragraphs, scenes, insts)
            other = {r["model"].split("/")[0] for r in records if r["kind"] == "scene" or r["kind"] in insts} - {name}
            if other:  # a resumed run must not mix two character models in one file
                sys.exit(f"{out} already holds characters played by {sorted(other)}, not {name}; use another --out")
        else:
            jobs = judge_jobs(profiles, paragraphs, scenes, records, args.judge, insts)
            if args.kinds:
                jobs = [j for j in jobs if j["kind"] in args.kinds.split(",")]
        runs.append((out, jobs, records))
    def pending(jobs, records):
        tries, done = Counter(r["id"] for r in records), {r["id"] for r in records if r["valid"]}
        return any(j["id"] not in done and tries[j["id"]] < MAX_ATTEMPTS for j in jobs)

    generate = None
    for out, jobs, records in runs:
        if pending(jobs, records):  # a resubmitted job with nothing left skips loading
            generate = generate or (load_vllm(path, args.seed, system, harmony) if args.engine == "vllm"
                                    else load_hf(path, args.seed, system))
            print(f"[out] {out.relative_to(P.HERE)}", flush=True)
            run(jobs, records, generate, batch, sampling, out, insts, f"{name}/{args.engine}",
                harmony_final if harmony else None)
        print("[done]", args.phase, name, out.name, Counter((r["kind"], r["valid"]) for r in records), flush=True)


if __name__ == "__main__":
    main()
