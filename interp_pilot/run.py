"""GPU phases of the interpretability pilot, plan 1 (DESIGN.md, PLAN.md). Every call is appended to its results file
and finished calls are skipped, so a job cut off at the 58-minute limit is simply resubmitted.

  gen    OLMo 3 7B: the story judge on every trait text (A0, greedy) -> results/a0_story_olmo.jsonl, and every
         probe-train, probe-val and default scene (calib.SAMPLING) -> results/scenes_olmo.jsonl
  judge  Qwen3.6: the reply judge on every valid scene reply (greedy) -> results/reply_qwen.jsonl
  qstory Qwen3.6: the story judge on every trait text (greedy) -> results/a0_story_qwen.jsonl   (judge.slurm, PHASE=qstory)
  ipip   OLMo 3 7B: IPIP-50 in character, one administration per persona -> results/ipip_olmo.jsonl   (gen.slurm, PHASE=ipip)

--dry-run prints the call counts, one rendered prompt and what is pending, without loading a model (login node).
Run with /work/nvme/bbmr/zwang60/envs/vllm/bin/python (gen.slurm, judge.slurm).
"""
import argparse
import contextlib
import hashlib
import json
import os
import sys
from collections import Counter

import config
import splits
import calib  # importable once splits has put bigfive_pilot on sys.path
import prompts as P

OUT = {"story": config.RESULTS / "a0_story_olmo.jsonl", "scene": config.RESULTS / "scenes_olmo.jsonl",
       "reply": config.RESULTS / "reply_qwen.jsonl", "qstory": config.RESULTS / "a0_story_qwen.jsonl",
       "ipip": config.RESULTS / "ipip_olmo.jsonl"}
CACHE_VARS = (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TORCH_HOME", "torch"),
              ("VLLM_CACHE_ROOT", "vllm"), ("FLASHINFER_WORKSPACE_BASE", "flashinfer"), ("CUDA_CACHE_PATH", "nv"),
              ("PYTORCH_KERNEL_CACHE_PATH", "torch_kernels"))
BATCH = 512  # calib's vLLM default


def set_cache_env():
    """Before torch or vLLM is imported: their default caches would land in the home directory (95% of quota).
    Assigned, not defaulted: ~/.bashrc exports HF_HOME and TORCH_HOME into another user's folder."""
    for var, sub in CACHE_VARS:
        os.environ[var] = str(config.CACHE / sub)
    os.environ["HF_HOME"] = str(config.HF_HOME)
    os.environ["VLLM_NO_USAGE_STATS"] = "1"  # vLLM otherwise posts usage telemetry to an outside server
    os.environ["PATH"] = f"{config.ENV / 'bin'}:{os.environ.get('PATH', '')}"  # ninja, if a kernel JIT-builds


def check_tokenizer(path):
    """Without tokenizer.json, transformers rebuilds the tokenizer from tokenizer_config.json (GPT2Tokenizer for
    OLMo 3), which splits text differently from the teammate's runs; the first OLMo download lost this file."""
    if not (path / "tokenizer.json").exists():
        sys.exit(f"{path}/tokenizer.json is missing; download it before running")


def check_prompts(jobs, records):
    """A resumed run must rebuild exactly the prompts already answered: project/ is synced from the teammate's repo,
    and a changed paragraph or scene file would mix old and new prompts under the same job ids."""
    prompt = {j["id"]: j["prompt"] for j in jobs}
    changed = [r["id"] for r in records if r["id"] in prompt and r["prompt"] != prompt[r["id"]]]
    if changed:
        sys.exit(f"{len(changed)} answered prompts differ from the rebuilt ones (e.g. {changed[0]}); inputs changed "
                 "since the run started: restore them, or start a new results file")


def check_model(records, name):
    """A results file holds one model; a resumed run must not append another's records."""
    other = {r["model"].split("/")[0] for r in records} - {name}
    if other:
        sys.exit(f"results already hold records from {sorted(other)}, not {name}; use another file")


def cap(phase):
    """Attempts per call in this phase (config.ATTEMPTS; otherwise calib's default)."""
    return config.ATTEMPTS.get(phase, calib.MAX_ATTEMPTS)


@contextlib.contextmanager
def attempt_cap(n):
    """calib.run (bigfive_pilot, left unchanged) reads calib.MAX_ATTEMPTS on every pass; set it for one phase only."""
    old = calib.MAX_ATTEMPTS
    calib.MAX_ATTEMPTS = n
    try:
        yield
    finally:
        calib.MAX_ATTEMPTS = old


def n_pending(jobs, records, max_attempts=None):
    max_attempts = max_attempts or calib.MAX_ATTEMPTS
    tries, done = Counter(r["id"] for r in records), {r["id"] for r in records if r["valid"]}
    return sum(j["id"] not in done and tries[j["id"]] < max_attempts for j in jobs)


def status(phase, loaded):
    """Pending calls, plus valid and failed (all of the phase's attempts used), so "0 pending" cannot hide missing
    data. Attempts are counted from the records on disk, so a resumed run continues the count."""
    pending = valid = failed = 0
    for _, jobs, _, records in loaded:
        tries, done = Counter(r["id"] for r in records), {r["id"] for r in records if r["valid"]}
        valid += sum(j["id"] in done for j in jobs)
        failed += sum(j["id"] not in done and tries[j["id"]] >= cap(phase) for j in jobs)
        pending += n_pending(jobs, records, cap(phase))
    return f"[status] {phase}: {pending} calls pending, {valid} valid, {failed} failed"


def write_versions(phase):
    files = sorted(P.PARAGRAPH_DIR.glob("[OCEAN].json")) + sorted(P.PARAGRAPH_V2.glob("[OCEAN].json")) + [
        P.HERE / f for f in ("prompts.py", "calib.py", "scenes.json", "scenes_train.json", "profiles_pull.json",
                             "train/profiles_train.json", "train/targets.json", "data/ipip50.json")] + [
        config.HERE / f for f in ("config.py", "splits.py", "run.py")]
    v = {"files": {str(f): hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in files},
         "models": {"olmo3": f"{config.OLMO}@{config.REVISIONS['olmo3']}",
                    "qwen": f"{config.QWEN}@{config.REVISIONS['qwen']}"},
         "sampling": {"character": calib.SAMPLING, "judge": calib.GREEDY}, "batch": BATCH,
         "max_attempts": cap(phase)}
    (config.RESULTS / f"versions_{phase}.json").write_text(json.dumps(v, indent=1) + "\n")


def run_phase(phase, name, path, system, runs, dry_run, insts=None):
    """runs: [(out file, jobs, sampling)]. The model loads once, and only if a call is pending. insts: the
    questionnaires calib.is_valid parses against (ipip phase)."""
    insts = insts or {}
    check_tokenizer(path)
    config.RESULTS.mkdir(exist_ok=True)
    loaded = [(out, jobs, sampling, calib.load_records(out)) for out, jobs, sampling in runs]
    for _, jobs, _, records in loaded:
        check_model(records, name)
        check_prompts(jobs, records)
    if dry_run:
        first = next((jobs[0] for _, jobs, _, _ in loaded if jobs), None)
        if first:
            from transformers import AutoTokenizer
            print("[prompt]", repr(calib.chats(AutoTokenizer.from_pretrained(path), [first], system)[0]), flush=True)
    else:
        write_versions(phase)
        generate = None
        for out, jobs, sampling, records in loaded:
            if n_pending(jobs, records, cap(phase)):
                generate = generate or calib.load_vllm(path, 0, system)
                print(f"[out] {out.name} (up to {cap(phase)} attempts per call)", flush=True)
                with attempt_cap(cap(phase)):
                    calib.run(jobs, records, generate, BATCH, sampling, out, insts, f"{name}/vllm")
    print(status(phase, loaded), flush=True)


def gen_phase(dry_run):
    stories, scenes = splits.gen_jobs(P.load_paragraphs())
    print(f"[plan] gen: {len(stories)} story calls, {len(scenes)} scene calls", flush=True)
    run_phase("gen", "olmo3", config.OLMO, calib.SYSTEM["olmo3"],
              [(OUT["story"], stories, calib.GREEDY), (OUT["scene"], scenes, calib.SAMPLING)], dry_run)


def gen_blockers(scene_jobs, scene_records):
    """Why judging cannot start: scene calls still pending, or failed on every attempt (a failed reply would
    otherwise drop out of the labels without notice)."""
    tries, done = Counter(r["id"] for r in scene_records), {r["id"] for r in scene_records if r["valid"]}
    failed = sum(j["id"] not in done and tries[j["id"]] >= calib.MAX_ATTEMPTS for j in scene_jobs)
    msgs = []
    if n_pending(scene_jobs, scene_records):
        msgs.append(f"[wait] gen: {n_pending(scene_jobs, scene_records)} scene calls pending")
    if failed:
        msgs.append(f"[failed] gen: {failed} scene calls failed all {calib.MAX_ATTEMPTS} attempts")
    return msgs


def judge_phase(dry_run):
    """Judging a partial or gappy reply set would end at "0 pending" with labels missing, so it stops instead."""
    scene_records = calib.load_records(OUT["scene"])
    blockers = gen_blockers(splits.gen_jobs(P.load_paragraphs())[1], scene_records)
    if blockers:
        if not dry_run:
            sys.exit("; ".join(blockers) + ". Finish gen (or decide how to treat failed replies) before judging")
        print("\n".join(blockers), flush=True)
    jobs = splits.reply_jobs(scene_records, splits.scenes_by_id())
    print(f"[plan] judge: {len(jobs)} reply calls", flush=True)
    run_phase("judge", "qwen", config.QWEN, None, [(OUT["reply"], jobs, calib.GREEDY)], dry_run)


def qstory_phase(dry_run):
    """Qwen reads every trait text with the story-judge prompt (user-approved 2026-11-28): text and behaviour can
    then be compared under the same rater."""
    stories = splits.gen_jobs(P.load_paragraphs())[0]
    print(f"[plan] qstory: {len(stories)} story calls", flush=True)
    run_phase("qstory", "qwen", config.QWEN, None, [(OUT["qstory"], stories, calib.GREEDY)], dry_run)


def ipip_phase(dry_run):
    """OLMo answers IPIP-50 in character, one administration per persona (user-approved 2026-11-28)."""
    inst = P.load_instrument("ipip50")
    jobs = splits.all_ipip_jobs(P.load_paragraphs(), inst)
    print(f"[plan] ipip: {len(jobs)} questionnaire calls", flush=True)
    run_phase("ipip", "olmo3", config.OLMO, calib.SYSTEM["olmo3"], [(OUT["ipip"], jobs, calib.SAMPLING)], dry_run,
              insts={"ipip50": inst})


PHASES = {"gen": gen_phase, "judge": judge_phase, "qstory": qstory_phase, "ipip": ipip_phase}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=list(PHASES))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    set_cache_env()
    PHASES[args.phase](args.dry_run)


if __name__ == "__main__":
    main()
