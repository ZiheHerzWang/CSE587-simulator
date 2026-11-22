"""LoRA SFT of OLMo 3 7B Instruct on best-of-n replies (DECISIONS.md, 2026-11-21, step 4; data from select.py).

Each example is one training scene for one persona:
- the prompt, rendered exactly as inference renders it (calib.chats, with OLMo's empty system turn calib.SYSTEM);
- the chosen reply, as the chat template closes an assistant turn (the reply and <|endoftext|>).
The loss is on the reply tokens only: prompt and padding labels are -100.

Defaults
- LoRA r 16, alpha 32, dropout 0.05 on every attention and MLP projection; the base stays frozen in bf16.
- lr 1e-4, cosine decay after a 3% warmup, 1 epoch (--epochs 2 for two), global batch 32, gradient checkpointing.
- Seed 0 for the split, the LoRA initialization, the data order and dropout.
- Eval loss on a held-out split by persona: 5% of the profiles, never trained on.

Output, in /work/nvme/bbmr/kseo1/models/olmo3-7b-pf-sft-<tag>/ (--out-root changes the parent):
- the merged bf16 model at the top level, so vLLM loads the directory as a plain model. config.json,
  generation_config.json (the stop tokens), the tokenizer files and chat_template.jinja are copied unchanged from the
  base, so prompts render, tokenize and stop exactly as for the base;
- adapter/: the LoRA adapter;
- train/: checkpoints, the split, the arguments, status.json and the log history;
- pf_train.json: data hashes, arguments, metrics, package versions.

Resuming: rerun with the same --tag. Training continues from the last checkpoint, and the merge runs once training is
done. --deadline (epoch seconds; train.slurm sets it from the job's end time) saves a checkpoint and stops in time;
status.json then says "training", and the job is resubmitted.

Usage:
  torchrun --standalone --nproc_per_node 4 train/sft.py --data train/results/first/select/sft.jsonl --tag first
  python train/sft.py --data ... --tag smoke --base <tiny model dir> --cpu --max-steps 3   (test_smoke.py)
"""
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from importlib import metadata
from pathlib import Path

import common

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PACKAGES = ("torch", "transformers", "peft", "trl", "datasets", "accelerate", "tokenizers")


def parse_args(argv=None, stage="sft"):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="select.py output(s): sft.jsonl (dpo.jsonl for DPO)")
    ap.add_argument("--tag", required=True, help=f"run name: the output is olmo3-7b-pf-{stage}-<tag>")
    ap.add_argument("--base", default=common.BASE if stage == "sft" else None,
                    help="calib.MODELS key or a model directory (DPO default: the SFT model of the same tag)")
    ap.add_argument("--out-root", default=str(common.MODELS_DIR))
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4 if stage == "sft" else 5e-6)
    ap.add_argument("--warmup", type=float, default=0.03 if stage == "sft" else 0.1, help="share of the steps")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=32, help="global batch (examples, or pairs for DPO)")
    ap.add_argument("--micro-batch", type=int, default=4 if stage == "sft" else 2, help="per device and step")
    ap.add_argument("--max-len", type=int, default=1536, help="longer examples are dropped, never truncated")
    ap.add_argument("--eval-frac", type=float, default=0.05, help="share of the profiles held out for eval")
    ap.add_argument("--eval-max", type=int, default=1000, help="eval on at most this many held-out items")
    ap.add_argument("--eval-every", type=float, default=0.1, help="eval and checkpoint interval, share of the steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=-1, help="stop after this many optimizer steps (smoke tests)")
    ap.add_argument("--deadline", type=float, help="epoch seconds: save and stop before this")
    ap.add_argument("--reserve", type=float, default=240, help="seconds kept before --deadline for the last save")
    ap.add_argument("--merge-reserve", type=float, default=480, help="seconds the merge needs before --deadline")
    ap.add_argument("--cpu", action="store_true", help="CPU and float32 (smoke tests)")
    ap.add_argument("--no-merge", action="store_true")
    if stage == "dpo":
        ap.add_argument("--beta", type=float, default=0.1)
    return ap.parse_args(argv)


def base_dir(base):
    import calib
    return Path(calib.MODELS[base]) if base in calib.MODELS else common.path(base)


def is_main():
    return int(os.environ.get("RANK", "0")) == 0


def log(*a):
    if is_main():
        print(*a, flush=True)


def sha(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:16]


def load_items(paths):
    items = [x for p in paths for x in common.read_jsonl(common.path(p))]
    if len({x["id"] for x in items}) != len(items):
        raise SystemExit("the data files repeat an item id")
    return items


def held_out(profiles, frac, seed):
    """The eval profiles: those whose seeded hash falls below frac. A profile's side does not depend on which other
    profiles are present, so SFT and DPO on data from the same personas hold out the same ones. At least one profile
    is held out and one kept when frac > 0 and there are two or more."""
    u = {p: int(hashlib.sha256(f"{seed}/{p}".encode()).hexdigest(), 16) / 16 ** 64 for p in profiles}
    ranked = sorted(profiles, key=u.get)
    held = [p for p in ranked if u[p] < frac]
    if frac > 0 and len(ranked) > 1:
        held = held[:len(ranked) - 1] or ranked[:1]
    return set(held)


def split(items, frac, seed, eval_max=None):
    """(train, eval, held-out profile ids): the held-out profiles' items are the eval split, a seeded sample of at
    most eval_max of them (the eval loss is a check, and a full 5% of the full run would cost minutes per pass). The
    held-out profiles' other items are never trained on either."""
    held = held_out(sorted({x["profile"] for x in items}), frac, seed)
    ev = [x for x in items if x["profile"] in held]
    if eval_max is not None and len(ev) > eval_max:
        ev = sorted(random.Random(seed).sample(ev, eval_max), key=lambda x: x["id"])
    return [x for x in items if x["profile"] not in held], ev, sorted(held)


def tokenize(items, tok, max_len, system=common.SYSTEM):
    """Rows {"input_ids", "labels", "length"} (labels -100 on the prompt) and the number dropped for length."""
    rows, dropped = [], 0
    for x in items:
        p, c = common.encode(tok, x["prompt"], x["reply"], system)
        if len(p) + len(c) > max_len:
            dropped += 1
            continue
        rows.append({"input_ids": p + c, "labels": [-100] * len(p) + c, "length": len(p) + len(c)})
    return rows, dropped


class Collator:
    """Right padding: input ids with the pad token, labels with -100 (no loss), attention mask 0."""

    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, rows):
        import torch
        width = max(len(r["input_ids"]) for r in rows)
        ids = torch.full((len(rows), width), self.pad_id, dtype=torch.long)
        labels = torch.full((len(rows), width), -100, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, r in enumerate(rows):
            n = len(r["input_ids"])
            ids[i, :n] = torch.tensor(r["input_ids"])
            labels[i, :n] = torch.tensor(r["labels"])
            mask[i, :n] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def deadline_callback(deadline, reserve):
    """Saves a checkpoint and stops training once the deadline is near (an interactive job has 58 minutes)."""
    from transformers import TrainerCallback

    class Deadline(TrainerCallback):
        hit = False

        def on_step_end(self, args, state, control, **kw):
            if deadline and time.time() > deadline - reserve:
                Deadline.hit = control.should_save = control.should_training_stop = True
            return control

    return Deadline()


def last_checkpoint(work):
    ckpts = sorted(work.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return str(ckpts[-1]) if ckpts else None


def status(work, state=None, **extra):
    f = work / "status.json"
    if state is None:
        return json.loads(f.read_text()) if f.exists() else {"state": "new"}
    if is_main():
        common.write_json(f, {"state": state, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **extra})


def check_args(work, args, data_hash):
    """A resumed run must train on the same data with the same settings (the time limits may change)."""
    f = work / "args.json"
    mine = {k: v for k, v in vars(args).items() if k not in ("deadline", "reserve", "merge_reserve", "no_merge")}
    mine["data_sha"] = data_hash
    if f.exists():
        old = json.loads(f.read_text())
        diff = {k: (old.get(k), v) for k, v in mine.items() if old.get(k) != v}
        if diff:
            raise SystemExit(f"{work} was started with other settings {diff}; use a new --tag")
    elif is_main():
        work.mkdir(parents=True, exist_ok=True)
        common.write_json(f, mine)


def load_model(path, cpu):
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32 if cpu else torch.bfloat16,
                                                 attn_implementation="sdpa")
    model.config.use_cache = False
    return model


def lora(args):
    from peft import LoraConfig
    return LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout, target_modules=list(LORA_TARGETS),
                      bias="none", task_type="CAUSAL_LM")


def train_args(args, work, n_train, world, has_eval=True, **extra):
    """TrainingArguments (or a TRL config class passed as cls) with the pipeline's conventions."""
    cls = extra.pop("cls", None)
    if cls is None:
        from transformers import TrainingArguments as cls
    per_step = args.micro_batch * world
    if args.batch_size % per_step:
        raise SystemExit(f"--batch-size {args.batch_size} is not a multiple of micro batch x devices = {per_step}")
    steps = args.max_steps if args.max_steps > 0 else math.ceil(args.epochs * math.ceil(n_train / args.batch_size))
    every = max(1, round(args.eval_every * steps))
    return cls(output_dir=str(work), per_device_train_batch_size=args.micro_batch,
               per_device_eval_batch_size=args.micro_batch, gradient_accumulation_steps=args.batch_size // per_step,
               num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.lr,
               lr_scheduler_type="cosine", warmup_steps=args.warmup, weight_decay=0.0, max_grad_norm=1.0,
               bf16=not args.cpu, use_cpu=args.cpu, gradient_checkpointing=True,
               gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=max(1, min(10, every)),
               eval_strategy="steps" if has_eval else "no", eval_steps=every, save_strategy="steps",
               save_steps=every, save_total_limit=2,
               seed=args.seed, data_seed=args.seed, report_to="none", remove_unused_columns=False,
               train_sampling_strategy="group_by_length", length_column_name="length",
               ddp_find_unused_parameters=False, dataloader_num_workers=0 if args.cpu else 2,
               optim="adamw_torch" if args.cpu else "adamw_torch_fused", **extra)


def merge(base, adapter, out, cpu=False):
    """Merges the adapter into the base weights and saves a plain checkpoint (bf16 unless cpu) that vLLM loads; the
    config, generation config, tokenizer and chat template are the base's own files."""
    import torch
    from peft import PeftModel
    from safetensors import safe_open
    t0 = time.time()
    model = load_model(base, cpu)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.save_pretrained(out, max_shard_size="5GB")
    for name in common.COPIED:
        if (base / name).exists():
            shutil.copy2(base / name, out / name)
    keys = lambda d: {k for f in d.glob("*.safetensors") for k in safe_open(str(f), "pt").keys()}
    have, want = keys(out), keys(base)
    if have != want:
        raise SystemExit(f"merged weights differ from the base's tensors: {sorted(have ^ want)[:5]}")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log(f"[merge] {out} ({len(have)} tensors) in {time.time() - t0:.0f} s")


def provenance(out, args, base, data, metrics, stage):
    info = {"stage": stage, "base": str(base), "data": [str(common.path(p)) for p in data],
            "data_sha": sha(common.path(p) for p in data), "args": vars(args), "metrics": metrics,
            "packages": {p: metadata.version(p) for p in PACKAGES}, "python": sys.version.split()[0]}
    import calib
    for k, v in calib.MODELS.items():
        if Path(v) == Path(base):
            info["base_revision"] = calib.REVISIONS[k]
    common.write_json(out / "pf_train.json", info)


def finish(trainer, args, work, out, base, stage, metrics):
    """After training: save the adapter, record the metrics, merge in time or leave it to the next submission."""
    adapter = out / "adapter"
    if trainer is not None:
        if trainer.is_world_process_zero():
            trainer.model.save_pretrained(adapter)
            common.write_json(work / "log_history.json", trainer.state.log_history)
        status(work, "trained", metrics=metrics)
        trainer.accelerator.wait_for_everyone()
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()  # the other ranks are done; rank 0 merges alone
    if not is_main() or args.no_merge:
        return
    if args.deadline and time.time() > args.deadline - args.merge_reserve:
        log("[merge] not enough time left before the deadline; resubmit to merge")
        return
    merge(base, adapter, out, args.cpu)
    provenance(out, args, base, args.data, status(work).get("metrics", metrics), stage)
    status(work, "merged", metrics=status(work).get("metrics", metrics))


def main(argv=None):
    args = parse_args(argv, "sft")
    common.use_env(common.TRAIN_ENV)
    common.runtime_env()
    import torch
    from datasets import Dataset
    from peft import get_peft_model
    from transformers import AutoTokenizer, Trainer, set_seed

    base = base_dir(args.base)
    out = Path(args.out_root) / f"olmo3-7b-pf-sft-{args.tag}"
    work = out / "train"
    state = status(work)["state"]
    if state == "merged":
        log(f"[sft] {out} is done (status.json); nothing to do")
        return
    check_args(work, args, sha(common.path(p) for p in args.data))
    if state == "trained":
        finish(None, args, work, out, base, "sft", status(work).get("metrics", {}))
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    if args.cpu and "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(4)  # a shared login node: all 128 cores' threads only contend
    tok = AutoTokenizer.from_pretrained(base)
    items = load_items(args.data)
    train_items, eval_items, held = split(items, args.eval_frac, args.seed, args.eval_max)
    if is_main():
        common.write_json(work / "split.json", {"eval_profiles": held, "train": len(train_items),
                                                "eval": len(eval_items)})
    train_rows, dropped = tokenize(train_items, tok, args.max_len)
    eval_rows, dropped_eval = tokenize(eval_items, tok, args.max_len)
    log(f"[sft] {len(train_rows)} train and {len(eval_rows)} eval examples from {len(items)} items "
        f"({len(held)} held-out profiles); {dropped + dropped_eval} dropped over {args.max_len} tokens")

    set_seed(args.seed)  # before the LoRA initialization
    model = get_peft_model(load_model(base, args.cpu), lora(args))
    if is_main():
        model.print_trainable_parameters()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    callback = deadline_callback(args.deadline, args.reserve)
    resume = last_checkpoint(work)
    trainer = Trainer(model=model, args=train_args(args, work, len(train_rows), world, has_eval=bool(eval_rows),
                                                   eval_on_start=bool(eval_rows) and resume is None),
                      train_dataset=Dataset.from_list(train_rows),
                      eval_dataset=Dataset.from_list(eval_rows) if eval_rows else None,
                      data_collator=Collator(tok.pad_token_id), callbacks=[callback])
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=resume)
    if callback.hit and trainer.state.global_step < trainer.state.max_steps:
        status(work, "training", step=trainer.state.global_step, of=trainer.state.max_steps)
        log(f"[sft] stopped at step {trainer.state.global_step} of {trainer.state.max_steps} before the deadline; "
            "resubmit to continue")
        return
    metrics = {"train_loss": result.training_loss, "steps": trainer.state.global_step,
               "train_seconds": round(time.time() - t0)}
    if eval_rows:
        metrics |= trainer.evaluate()
    log(f"[sft] done: {metrics}")
    finish(trainer, args, work, out, base, "sft", metrics)


if __name__ == "__main__":
    main()
