"""Shared helpers for the persona-fidelity fine-tuning pipeline (DECISIONS.md, 2026-11-21; bigfive_pilot/train/).

No torch import at module level, so select.py and test_pipeline.py run with the login node's plain python3.

Paths given on the command line are relative to bigfive_pilot/, as in calib.py (absolute paths are used as they are).
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
# select.py would shadow the standard library's select module (imported by subprocess, selectors, multiprocessing)
# for any script run from this folder, on a Python where select is not built in (the login node's miniforge). This
# folder goes to the end of sys.path, after the standard library; the pilot's modules (calib, prompts) are added.
for _p in [p for p in sys.path if p and Path(p).resolve() == HERE]:
    sys.path.remove(_p)
sys.path.append(str(HERE))
if str(PILOT) not in sys.path:
    sys.path.append(str(PILOT))

import calib  # noqa: E402
import prompts as P  # noqa: E402

TRAIN_ENV = Path("/work/nvme/bbmr/kseo1/envs/train")
VLLM_ENV = calib.ENVS["vllm"]
MODELS_DIR = Path("/work/nvme/bbmr/kseo1/models")
HF_HOME = Path("/work/nvme/bbmr/kseo1/hf-home")
SCENES_TRAIN = PILOT / "scenes_train.json"  # written by another agent (2026-11-22); not created here
PLACEHOLDER = HERE / "scenes_placeholder.json"
TARGETS = HERE / "targets.json"  # every cell's story reading and its split (make_profiles_train.py)
JUDGES = calib.JUDGES
BASE = "olmo3"  # the character model the pipeline fine-tunes (calib.MODELS, calib.REVISIONS)
SYSTEM = calib.SYSTEM[BASE]  # OLMo's empty system turn; fine-tuned OLMo checkpoints get the same
# Files copied unchanged from the base model into every fine-tuned checkpoint, so vLLM renders prompts with the same
# chat template, tokenizes them the same way and stops on the same tokens (generation_config.json carries the eos ids).
COPIED = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
          "vocab.json", "merges.txt", "chat_template.jinja")


def path(p):
    """A command-line path: absolute as given, otherwise relative to bigfive_pilot/ (calib.py's convention)."""
    p = Path(p)
    return p if p.is_absolute() else PILOT / p


def use_env(env):
    """Re-execute the running script with env's Python unless it already runs there (calib.py does this per engine)."""
    if Path(sys.prefix) != Path(env):
        py = Path(env) / "bin" / "python"
        os.execv(py, [str(py), "-u", *sys.argv])


def runtime_env():
    """calib.main's settings for a never-activated env: its bin on PATH (ninja for JIT builds), compile caches on the
    flash tier, and the Hugging Face home off the home quota (no downloads: every model is local)."""
    os.environ["PATH"] = f"{Path(sys.prefix) / 'bin'}:{os.environ.get('PATH', '')}"
    for var, sub in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TORCH_HOME", "torch"),
                     ("VLLM_CACHE_ROOT", "vllm"), ("FLASHINFER_WORKSPACE_BASE", "flashinfer")):
        os.environ.setdefault(var, str(calib.CACHE / sub))
    os.environ.setdefault("HF_HOME", str(HF_HOME))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


# ---------- records

def read_jsonl(p):
    """Records of a JSON-lines file, streamed. A line cut off by a job killed at its time limit is skipped."""
    p = Path(p)
    if not p.exists():
        return
    with p.open() as f:
        for k, line in enumerate(f):
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                print(f"[warn] {p.name} line {k + 1}: not JSON, skipped", flush=True)


def repair_tail(p):
    """Cut a partial last line (a job killed while writing), so the next append starts on a fresh line."""
    p = Path(p)
    if not p.exists() or p.stat().st_size == 0:
        return
    with p.open("rb+") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b"\n":
            return
        f.seek(0)
        data = f.read()
        keep = data.rfind(b"\n") + 1
        f.truncate(keep)
        print(f"[warn] {p.name}: cut a partial last line of {len(data) - keep} bytes", flush=True)


def write_json(p, obj):
    Path(p).write_text(json.dumps(obj, indent=1) + "\n")


# ---------- scenes

def load_train_scenes(p=None):
    """(scenes, file): scenes_train.json, or the placeholder until it exists. A training scene may not share an id or
    a text with the evaluation scenes (scenes.json, scenes_heldout.json), which the fine-tuned model is judged on."""
    p = path(p) if p else (SCENES_TRAIN if SCENES_TRAIN.exists() else PLACEHOLDER)
    if p == PLACEHOLDER:
        print(f"[warn] {SCENES_TRAIN.name} not found; using the placeholder scenes ({PLACEHOLDER.name}), which are for "
              "dry runs of the pipeline only", flush=True)
    scenes = json.loads(p.read_text())
    held = P.load_scenes()
    ids, texts = {s["id"] for s in held}, {s["text"].strip().lower() for s in held}
    bad = [s["id"] for s in scenes if s["id"] in ids or s["text"].strip().lower() in texts]
    if bad:
        raise SystemExit(f"{p}: scenes {bad} repeat an evaluation scene (scenes.json, scenes_heldout.json)")
    if len({s["id"] for s in scenes}) != len(scenes):
        raise SystemExit(f"{p}: scene ids are not unique")
    for s in scenes:
        aim = s["aim"].split()
        if not aim or set(aim) - set(P.DOMAINS):
            raise SystemExit(f"{p}: scene {s['id']} has aim {s['aim']!r}; expected domains from {P.DOMAINS}")
    return scenes, p


def aim(scene):
    return scene["aim"].split()


# ---------- the training split of the persona text (targets.json)

def load_cells(p=TARGETS):
    """{(domain, step, version): {"target", "sd", "n", "split"}} from targets.json ({} if it is missing)."""
    p = Path(p)
    cells = json.loads(p.read_text())["cells"] if p.exists() else {}
    return {(d, s, v): c for d, steps in cells.items() for s, vs in steps.items() for v, c in vs.items()}


def heldout_uses(profiles, cells):
    """[(profile id, domain, step, version)] for every cell a profile writes that the split holds out of training."""
    return [(p["id"], d, *c) for p in profiles for d, c in p["cells"].items()
            if c and cells.get((d, *c), {}).get("split") == "heldout"]


# ---------- scoring a reply against its targets

def mean_rating(ratings, domains):
    """Mean of the judges' ratings per domain ({judge: {domain: percentile}})."""
    return {d: sum(r[d] for r in ratings.values()) / len(ratings) for d in domains}


def error(rating, targets, domains):
    """Mean absolute error over the domains, in percentile points."""
    return sum(abs(rating[d] - targets[d]) for d in domains) / len(domains)


# ---------- rendering for training (needs a tokenizer; nothing here imports torch)

def head(system):
    return [] if system is None else [{"role": "system", "content": system}]


def render(tok, prompt, system=SYSTEM):
    """The prompt exactly as inference renders it: calib.chats, the call vLLM's generate gets."""
    return calib.chats(tok, [{"prompt": prompt}], system)[0]


def encode(tok, prompt, reply, system=SYSTEM):
    """(prompt_ids, completion_ids) for one training example. The prompt is calib.chats' rendering; the completion is
    the rest of the chat template's own rendering with the reply as the closing assistant turn (for OLMo 3: the reply
    and <|endoftext|>). Both must line up as text and as tokens, or the model would train on another context than it
    sees at inference."""
    text = render(tok, prompt, system)
    full = tok.apply_chat_template(head(system) + [{"role": "user", "content": prompt},
                                                   {"role": "assistant", "content": reply}],
                                   tokenize=False, enable_thinking=False)
    if not full.startswith(text):
        raise ValueError("the chat template renders the prompt differently when a reply follows")
    p = tok(text, add_special_tokens=False)["input_ids"]
    f = tok(full, add_special_tokens=False)["input_ids"]
    if f[:len(p)] != p:
        raise ValueError("the prompt's tokens are not a prefix of the prompt-and-reply tokens")
    return p, f[len(p):]
