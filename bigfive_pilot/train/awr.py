"""Advantage-weighted SFT on a best-of-n run: the cheap offline variant of grpo.py (DECISIONS.md, 2026-11-21).

A best-of-n run (bon.py, e.g. train/results/first) holds n samples per (profile, scene), each rated by both reply
judges. Instead of keeping only the best reply (select.py, sft.py), every sample is weighted by its group-relative
advantage, computed as grpo.py computes it online, but rated by the mean of both judges, since this is offline training
data and not the evaluation.

  data   python3 train/awr.py data --run train/results/first        -> <run>/awr/awr.jsonl, report.txt
  train  torchrun --standalone --nproc_per_node 4 train/awr.py train --data train/results/first/awr/awr.jsonl --tag first

Weights (data)
- A sample's reward is grpo.py's: - MAE between the two-judge mean rating and the target over the scene's aimed
  domains (select.score; the target is the plain cell's story reading in the run's profiles.json), minus grpo.py's
  penalties (trait word 25, copied persona 4-gram 50, judge-label text 50, fewer than 8 words 50).
- Advantage: the reward minus the mean reward of its item's rated samples, over the standard deviation of all rewards
  (grpo.py's scale_rewards="batch"). Items need at least two samples rated by both judges.
- Samples on scenes whose text the reviewed pool no longer has (select.stale_scenes) are dropped, and a run whose
  profiles use held-out text is refused, as in select.py and bon.py.
- Positive advantage: weighted SFT, weight = advantage / the mean positive advantage, capped at --max-weight (5) and
  renormalized, so the mean weight is 1 and the loss has sft.py's scale (the batch SD cancels).
- Negative advantage: no update. The alternatives were worse here:
  1. a negative-weighted likelihood term is unbounded below offline: with no ratio clip and no fresh samples it keeps
     paying to push a reply's likelihood toward zero, and pushing down a reply also pulls down the tokens it shares
     with the good replies of the same item (likelihood displacement, as DPO's chosen likelihood falls);
  2. token-level unlikelihood (-log(1 - p)) is bounded, but the samples of one item share most of their tokens (the
     same scene, often the same opening), and its gradient is largest on exactly those confident shared tokens.
  The group-centered positive weights already carry the contrast: a reply is trained on in proportion to how much
  better than its siblings it is. (This is filtered, advantage-weighted behavior cloning; AWR's exp(A/beta) would also
  give every below-average sample a positive weight.)
- The prompt is the sample's train_prompt when the run is amplified (bon.py --amplify), otherwise the sample's prompt.

Training (train) is sft.py with a per-example weight: loss = sum over reply tokens of weight x token NLL / the number
of reply tokens in the accumulated batch (with all weights 1 it is exactly sft.py's loss). Same defaults (LoRA r 16,
alpha 32, lr 1e-4, 1 epoch, global batch 32), the same held-out split by persona, checkpoints, --deadline and merge.
--base picks the start model as in sft.py. Output: /work/nvme/bbmr/kseo1/models/olmo3-7b-pf-awr-<tag>/.
"""
import argparse
import json
import os
import statistics as st
import sys
import time
from collections import defaultdict
from pathlib import Path

import common
import grpo as G
import prompts as P
import sft as S

SEL = G.SEL
DEFAULT_WEIGHTS = {"word": 25.0, "copy": 50.0, "label": 50.0, "short": 50.0}  # grpo.py's defaults


# ---------- data (no torch)

def advantages(groups):
    """{key: [advantage per reward]} for {key: [rewards]}: reward - group mean, over the SD of all rewards."""
    allr = [r for rs in groups.values() for r in rs]
    sd = st.stdev(allr) if len(allr) > 1 else 0.0  # Bessel-corrected, as TRL's nanstd
    return {k: [(r - st.mean(rs)) / (sd + 1e-4) for r in rs] for k, rs in groups.items()}, sd


def weights(advs, cap):
    """Positive advantages / their mean, capped at cap and renormalized to mean 1 (negative ones: no update)."""
    pos = [a for a in advs if a > 1e-9]
    if not pos:
        return []
    w = [min(cap, a / st.mean(pos)) for a in pos]
    m = st.mean(w)
    return [x / m for x in w]


def build(run, penalty=DEFAULT_WEIGHTS, cap=5.0, min_samples=2):
    """(rows, report lines) for a best-of-n run."""
    profiles, scenes, items, prompts, n = SEL.load(run)
    held = common.heldout_uses(list(profiles.values()), common.load_cells())
    if held:
        raise SystemExit(f"{run}: {len(held)} profile cells are held out of training (e.g. {held[0]})")
    stale = SEL.stale_scenes(scenes)
    paragraphs = P.load_paragraphs()
    trait = {pid: P.traits(p, paragraphs) for pid, p in profiles.items()}
    groups, info, dropped = {}, {}, defaultdict(int)
    for (pid, sid), item in sorted(items.items()):
        if sid in stale:
            dropped["stale"] += 1
            continue
        targets, dom = profiles[pid]["targets"], common.aim(scenes[sid])
        rated = SEL.score(item, targets, dom)
        if len(rated) < min_samples:
            dropped["too few rated"] += 1
            continue
        rs = []
        for s in rated:
            s["pen"] = G.penalties(s["output"], trait[pid])
            rs.append(G.reward_value(s["error"], s["pen"], penalty))
        groups[(pid, sid)], info[(pid, sid)] = rs, (rated, targets, dom)
    adv, sd = advantages(groups)
    keep = [(key, s, r, a) for key in groups for s, r, a in zip(info[key][0], groups[key], adv[key]) if a > 1e-9]
    w = weights([a for *_, a in keep], cap)
    rows = []
    for ((pid, sid), s, r, a), wt in zip(keep, w):
        _, targets, dom = info[(pid, sid)]
        rows.append({"id": f"{pid}/{sid}/k{s['k']}", "profile": pid, "scene": sid, "sample": s["k"], "aim": dom,
                     "targets": {d: targets[d] for d in dom}, "rating": {d: s["rating"][d] for d in dom},
                     "error": round(s["error"], 2), "reward": round(r, 2), "advantage": round(a, 4),
                     "weight": round(wt, 4),
                     "penalties": [k for k in G.PENALTIES if s["pen"][k]],
                     "prompt": prompts[(pid, sid)], "reply": s["output"]})
    lines = report(run, groups, info, rows, sd, n, dropped, stale, cap)
    return rows, lines


def report(run, groups, info, rows, sd, n, dropped, stale, cap):
    samples = sum(len(v) for v in groups.values())
    pen = defaultdict(int)
    for key in groups:
        for s in info[key][0]:
            for k in G.PENALTIES:
                pen[k] += s["pen"][k]
    ws = sorted(r["weight"] for r in rows)
    L = [f"== {run}: n = {n} samples per item; {len(groups)} items, {samples} samples rated by both judges",
         f"dropped items: {dict(dropped)}" + (f" (stale scenes: {' '.join(sorted(stale))})" if stale else ""),
         "penalties fired on: " + ", ".join(f"{k} {pen[k] / max(1, samples):.1%}" for k in G.PENALTIES),
         f"reward SD over all samples {sd:.1f}; {len(rows)} samples with a positive advantage ({len(rows) / max(1, samples):.0%})"
         f" are trained on, the rest get no update",
         f"weights (mean 1, cap {cap:g}): quantiles 0/25/50/75/90/100% " + " ".join(
             f"{q:.2f}" for q in SEL.quantiles(ws)),
         "\n== where the weighted data sits: mean signed error (rating - target), all samples vs weighted kept samples, "
         "by aimed domain and target band",
         f"  {'':10}{'samples':>9}{'signed avg':>12}{'weighted':>10}{'kept':>7}"]
    for d in P.DOMAINS:
        for b in SEL.BANDS:
            allx = [s["rating"][d] - targets[d] for rated, targets, dom in info.values() if d in dom
                    and SEL.band(targets[d]) == b for s in rated]
            kept = [(r["rating"][d] - r["targets"][d], r["weight"]) for r in rows
                    if d in r["aim"] and SEL.band(r["targets"][d]) == b]
            if allx:
                wm = sum(e * w for e, w in kept) / sum(w for _, w in kept) if kept else float("nan")
                L.append(f"  {d} {b:<8}{len(allx):>9}{SEL.fmt(SEL.mean(allx), '+12.1f')}{SEL.fmt(wm, '+10.1f')}"
                         f"{len(kept):>7}")
    return L


# ---------- training

def tokenize(items, tok, max_len):
    """sft.tokenize's rows with each item's weight."""
    rows, dropped = [], 0
    for x in items:
        p, c = common.encode(tok, x["prompt"], x["reply"])
        if len(p) + len(c) > max_len:
            dropped += 1
            continue
        rows.append({"input_ids": p + c, "labels": [-100] * len(p) + c, "length": len(p) + len(c),
                     "weight": float(x["weight"])})
    return rows, dropped


class Collator(S.Collator):
    def __call__(self, rows):
        import torch
        batch = super().__call__(rows)
        batch["weight"] = torch.tensor([r["weight"] for r in rows], dtype=torch.float32)
        return batch


def weighted_nll(logits, labels, weight, n_items=None):
    """sum over reply tokens of weight x NLL, divided by n_items (default: this batch's reply tokens). Logits at
    position t predict token t + 1; labels -100 carry no loss."""
    import torch
    lg, lab = logits[:, :-1].float(), labels[:, 1:]
    nll = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.size(-1)), lab.reshape(-1), ignore_index=-100,
                                            reduction="none").view(lab.shape)
    total = (nll * weight.to(nll.dtype)[:, None]).sum()
    n = (lab != -100).sum() if n_items is None else torch.as_tensor(n_items, device=total.device)
    return total / n.clamp(min=1)


def weighted_trainer():
    from transformers import Trainer

    class WeightedTrainer(Trainer):
        """compute_loss with per-example weights; normalized as transformers normalizes its own causal LM loss (the
        reply tokens of the whole accumulated batch when it counts them, else this micro batch's)."""

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            weight, labels = inputs.pop("weight"), inputs.pop("labels")
            out = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
            scaled = self.model_accepts_loss_kwargs and num_items_in_batch is not None
            loss = weighted_nll(out.logits, labels, weight, num_items_in_batch if scaled else None)
            if scaled and self.args.average_tokens_across_devices and self.accelerator.num_processes > 1:
                loss = loss * self.accelerator.num_processes  # DDP averages the gradients; the count is global
            return (loss, out) if return_outputs else loss

    return WeightedTrainer


def train(argv):
    args = S.parse_args(argv, "sft")  # sft.py's options and defaults
    common.use_env(common.TRAIN_ENV)
    common.runtime_env()
    import torch
    from datasets import Dataset
    from peft import get_peft_model
    from transformers import AutoTokenizer, set_seed

    base = G.resolve_base(args.base)
    out = Path(args.out_root) / f"olmo3-7b-pf-awr-{args.tag}"
    work = out / "train"
    state = S.status(work)["state"]
    if state == "merged":
        S.log(f"[awr] {out} is done (status.json); nothing to do")
        return
    S.check_args(work, args, S.sha(common.path(p) for p in args.data))
    if state == "trained":
        S.finish(None, args, work, out, base, "awr", S.status(work).get("metrics", {}))
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    if args.cpu and "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(base)
    items = S.load_items(args.data)
    train_items, eval_items, held = S.split(items, args.eval_frac, args.seed, args.eval_max)
    if S.is_main():
        common.write_json(work / "split.json", {"eval_profiles": held, "train": len(train_items),
                                                "eval": len(eval_items)})
    train_rows, dropped = tokenize(train_items, tok, args.max_len)
    eval_rows, dropped_eval = tokenize(eval_items, tok, args.max_len)
    S.log(f"[awr] {len(train_rows)} train and {len(eval_rows)} eval examples from {len(items)} weighted samples "
          f"({len(held)} held-out profiles); {dropped + dropped_eval} dropped over {args.max_len} tokens; "
          f"mean weight {sum(r['weight'] for r in train_rows) / max(1, len(train_rows)):.3f}")
    set_seed(args.seed)
    model = get_peft_model(S.load_model(base, args.cpu), S.lora(args))
    if S.is_main():
        model.print_trainable_parameters()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    callback = S.deadline_callback(args.deadline, args.reserve)
    resume = S.last_checkpoint(work)
    trainer = weighted_trainer()(
        model=model, args=S.train_args(args, work, len(train_rows), world, has_eval=bool(eval_rows),
                                       eval_on_start=bool(eval_rows) and resume is None, prediction_loss_only=True),
        train_dataset=Dataset.from_list(train_rows), eval_dataset=Dataset.from_list(eval_rows) if eval_rows else None,
        data_collator=Collator(tok.pad_token_id), callbacks=[callback])
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=resume)
    if callback.hit and trainer.state.global_step < trainer.state.max_steps:
        S.status(work, "training", step=trainer.state.global_step, of=trainer.state.max_steps)
        S.log(f"[awr] stopped at step {trainer.state.global_step} of {trainer.state.max_steps} before the deadline; "
              "resubmit to continue")
        return
    metrics = {"train_loss": result.training_loss, "steps": trainer.state.global_step,
               "train_seconds": round(time.time() - t0)}
    if eval_rows:
        metrics |= trainer.evaluate()
    S.log(f"[awr] done: {metrics}")
    S.finish(trainer, args, work, out, base, "awr", metrics)


def data(argv):
    ap = argparse.ArgumentParser(description="awr.py data: weighted samples from a best-of-n run")
    ap.add_argument("--run", required=True, help="best-of-n run directory (relative to bigfive_pilot/)")
    ap.add_argument("--out", help="output directory (default <run>/awr)")
    ap.add_argument("--max-weight", type=float, default=5.0)
    for k, w in DEFAULT_WEIGHTS.items():
        ap.add_argument(f"--penalty-{k}", type=float, default=w)
    args = ap.parse_args(argv)
    run = common.path(args.run)
    out = common.path(args.out) if args.out else run / "awr"
    rows, lines = build(run, {k: getattr(args, f"penalty_{k}") for k in DEFAULT_WEIGHTS}, args.max_weight)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "awr.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    lines.append(f"\nwrote {len(rows)} weighted samples to {out / 'awr.jsonl'}")
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in ("data", "train"):
        raise SystemExit(__doc__ + "\nusage: awr.py data --run <run> | awr.py train --data <awr.jsonl> --tag <tag> ...")
    (data if argv[0] == "data" else train)(argv[1:])


if __name__ == "__main__":
    main()
