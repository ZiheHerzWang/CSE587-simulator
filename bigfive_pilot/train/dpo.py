"""DPO, the second stage after sft.py (DECISIONS.md, 2026-11-21, step 4), on select.py's best-vs-worst pairs.

Same conventions as sft.py:
- the prompt rendered exactly as inference renders it (calib.chats with OLMo's empty system turn), and each reply
  closed as the chat template closes an assistant turn (reply and <|endoftext|>);
- LoRA r 16, alpha 32 on every attention and MLP projection, bf16, gradient checkpointing, fixed seeds;
- the held-out split by persona (the same profiles as sft.py for the same seed), checkpoints, --deadline, the merge.
TRL's DPOTrainer tokenizes the pairs; before training, its token ids are checked against this pipeline's own for the
first examples, so a change in TRL cannot change the rendering unnoticed.

Policy and reference: the base (by default the SFT model of the same tag, /work/nvme/bbmr/kseo1/models/
olmo3-7b-pf-sft-<tag>) with a new LoRA adapter; the reference is the same base with the adapter disabled.
Defaults: beta 0.1, lr 5e-6, 10% warmup then cosine decay, 1 epoch, global batch 32 pairs, micro batch 2 pairs.
Pairs sampled from the base model are off-policy for the SFT model; for on-policy pairs, sample the SFT model with
bon.py gen --model-path, judge, select, and train on that dpo.jsonl.

Output: /work/nvme/bbmr/kseo1/models/olmo3-7b-pf-dpo-<tag>/ (merged bf16 model; adapter/, train/, pf_train.json).

Usage:
  torchrun --standalone --nproc_per_node 4 train/dpo.py --data train/results/first/select/dpo.jsonl --tag first
  python train/dpo.py --data ... --tag smoke --base <tiny sft model> --cpu --max-steps 2   (test_smoke.py)
"""
import os
import time
from pathlib import Path

import common
import sft as S


def rows(items, tok, max_len):
    """TRL's prompt/chosen/rejected text (the prompt already rendered) and a length for the batching, dropping pairs
    longer than max_len (never truncated)."""
    out, dropped = [], 0
    for x in items:
        p, c = common.encode(tok, x["prompt"], x["chosen"])
        _, r = common.encode(tok, x["prompt"], x["rejected"])
        if len(p) + max(len(c), len(r)) > max_len:
            dropped += 1
            continue
        out.append({"id": x["id"], "prompt": common.render(tok, x["prompt"]), "chosen": x["chosen"],
                    "rejected": x["rejected"], "length": len(p) + max(len(c), len(r)),
                    "_ids": (p, c, r)})
    return out, dropped


def check_tokens(dataset, mine, k=8):
    """TRL's prompt_ids / chosen_ids / rejected_ids must equal common.encode's for the first k pairs."""
    for row, (p, c, r) in zip(dataset.select(range(min(k, len(dataset)))), mine):
        if (row["prompt_ids"], row["chosen_ids"], row["rejected_ids"]) != (p, c, r):
            raise SystemExit(f"TRL tokenized pair {row['id']} differently from the inference rendering")


def main(argv=None):
    args = S.parse_args(argv, "dpo")
    common.use_env(common.TRAIN_ENV)
    common.runtime_env()
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, set_seed
    from trl import DPOConfig, DPOTrainer

    out = Path(args.out_root) / f"olmo3-7b-pf-dpo-{args.tag}"
    if args.base is None:
        args.base = str(Path(args.out_root) / f"olmo3-7b-pf-sft-{args.tag}")  # the SFT model of the same tag
    base = S.base_dir(args.base)
    if not (base / "config.json").exists():
        raise SystemExit(f"no model at {base}; train the SFT stage first or pass --base")
    work = out / "train"
    state = S.status(work)["state"]
    if state == "merged":
        S.log(f"[dpo] {out} is done (status.json); nothing to do")
        return
    S.check_args(work, args, S.sha(common.path(p) for p in args.data))
    if state == "trained":
        S.finish(None, args, work, out, base, "dpo", S.status(work).get("metrics", {}))
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    if args.cpu and "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(4)  # a shared login node: all 128 cores' threads only contend
    tok = AutoTokenizer.from_pretrained(base)
    items = S.load_items(args.data)
    train_items, eval_items, held = S.split(items, args.eval_frac, args.seed, args.eval_max)
    if S.is_main():
        common.write_json(work / "split.json", {"eval_profiles": held, "train": len(train_items),
                                                "eval": len(eval_items)})
    train_rows, dropped = rows(train_items, tok, args.max_len)
    eval_rows, dropped_eval = rows(eval_items, tok, args.max_len)
    S.log(f"[dpo] {len(train_rows)} train and {len(eval_rows)} eval pairs from {len(items)} items "
          f"({len(held)} held-out profiles); {dropped + dropped_eval} dropped over {args.max_len} tokens")
    data = lambda rs: Dataset.from_list([{k: v for k, v in r.items() if k != "_ids"} for r in rs])

    set_seed(args.seed)  # before the LoRA initialization
    world = int(os.environ.get("WORLD_SIZE", "1"))
    callback = S.deadline_callback(args.deadline, args.reserve)
    resume = S.last_checkpoint(work)
    config = S.train_args(args, work, len(train_rows), world, has_eval=bool(eval_rows), cls=DPOConfig,
                          beta=args.beta, max_length=None, precompute_ref_log_probs=False,
                          eval_on_start=bool(eval_rows) and resume is None)
    trainer = DPOTrainer(model=S.load_model(base, args.cpu), args=config, train_dataset=data(train_rows),
                         eval_dataset=data(eval_rows) if eval_rows else None, processing_class=tok,
                         peft_config=S.lora(args), callbacks=[callback])
    check_tokens(trainer.train_dataset, [r["_ids"] for r in train_rows])
    if S.is_main():
        trainer.model.print_trainable_parameters()
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=resume)
    if callback.hit and trainer.state.global_step < trainer.state.max_steps:
        S.status(work, "training", step=trainer.state.global_step, of=trainer.state.max_steps)
        S.log(f"[dpo] stopped at step {trainer.state.global_step} of {trainer.state.max_steps} before the deadline; "
              "resubmit to continue")
        return
    metrics = {"train_loss": result.training_loss, "steps": trainer.state.global_step,
               "train_seconds": round(time.time() - t0)}
    if eval_rows:
        metrics |= trainer.evaluate()
    S.log(f"[dpo] done: {metrics}")
    S.finish(trainer, args, work, out, base, "dpo", metrics)


if __name__ == "__main__":
    main()
