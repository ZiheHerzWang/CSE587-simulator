"""CPU smoke test of sft.py and dpo.py on a tiny, randomly initialized Olmo3ForCausalLM (no download). It checks the
data collation and the loss masking, that training renders prompts exactly as inference does (calib.chats with
OLMo 3's real tokenizer and chat template), a few steps with eval, the resume from a checkpoint, the merge into a plain
checkpoint, and the DPO stage on the merged SFT model.

Run: python3 train/test_smoke.py   (re-executes itself with the training env's Python; about a minute on a login node)
Only tokenizer and template files are read from the OLMo 3 7B directory, never its weights.
"""
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import common

common.use_env(common.TRAIN_ENV)
common.runtime_env()
os.environ.setdefault("OMP_NUM_THREADS", "4")  # before torch: a login node's 128 threads only contend
import subprocess  # noqa: E402
import sys  # noqa: E402

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, Olmo3Config, Olmo3ForCausalLM  # noqa: E402

import calib  # noqa: E402
import make_profiles_train as M  # noqa: E402
import prompts as P  # noqa: E402
import sft  # noqa: E402

BASE7B = Path(calib.MODELS[common.BASE])
TEXT_FILES = [f for f in common.COPIED if f != "config.json"]  # tokenizer, chat template, generation config
REPLIES = ["I say sure and put it on my list for tomorrow.",
           "I shrug, tell them I will think about it, and go back to my room.",
           "\"Sounds good,\" I say, and I text them a thumbs-up an hour later.",
           "I ask what time works for them and write it on the calendar by the fridge right away."]


def tiny_model(path):
    """A two-layer Olmo3 (one sliding-window and one full-attention layer) with OLMo 3's tokenizer files."""
    tok = AutoTokenizer.from_pretrained(BASE7B)
    config = Olmo3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=4096,
                         layer_types=["sliding_attention", "full_attention"], pad_token_id=tok.pad_token_id,
                         eos_token_id=tok.eos_token_id, use_cache=False)
    torch.manual_seed(0)
    Olmo3ForCausalLM(config).save_pretrained(path)
    for name in TEXT_FILES:
        shutil.copy2(BASE7B / name, path / name)
    return tok


def items(profiles, scenes, n_scenes=2):
    """SFT items built like select.py's: the calib scene prompt of real training profiles, with made-up replies."""
    paragraphs = P.load_paragraphs()
    out = []
    for i, p in enumerate(profiles):
        text = P.persona(p, paragraphs)
        for j, s in enumerate(scenes[:n_scenes]):
            out.append({"id": f"{p['id']}/{s['id']}", "profile": p["id"], "scene": s["id"],
                        "prompt": P.scene_prompt(text, s["text"]), "reply": REPLIES[(i + j) % len(REPLIES)],
                        "rejected": REPLIES[(i + j + 1) % len(REPLIES)]})
    return out


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def run(script, *args):
    t0 = time.time()
    out = subprocess.run([sys.executable, "-u", str(common.HERE / script), *map(str, args)], capture_output=True,
                         text=True, cwd=common.PILOT)
    print(f"  {script} {' '.join(map(str, args[:4]))} ... -> exit {out.returncode} in {time.time() - t0:.0f} s")
    if out.returncode:
        raise AssertionError(f"{script} failed:\n{out.stdout[-3000:]}\n{out.stderr[-5000:]}")
    return out.stdout


def check_rendering_and_masks(tok, data, model):
    rows, dropped = sft.tokenize(data, tok, 4096)
    assert dropped == 0 and len(rows) == len(data)
    for x, r in zip(data, rows):
        text = common.render(tok, x["prompt"])
        assert text == calib.chats(tok, [{"prompt": x["prompt"]}], calib.SYSTEM["olmo3"])[0]
        assert text.startswith("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n") and text.endswith(
            "<|im_end|>\n<|im_start|>assistant\n")
        n = r["labels"].count(-100)
        prompt_ids, reply_ids = r["input_ids"][:n], r["input_ids"][n:]
        assert prompt_ids == tok(text, add_special_tokens=False)["input_ids"] == tok(text)["input_ids"]
        assert tok.decode(prompt_ids) == text and tok.decode(reply_ids) == x["reply"] + "<|endoftext|>"
        assert r["labels"][n:] == reply_ids and reply_ids[-1] == tok.eos_token_id and r["length"] == len(r["input_ids"])
    batch = sft.Collator(tok.pad_token_id)(rows[:3])
    lengths = [len(r["input_ids"]) for r in rows[:3]]
    assert batch["input_ids"].shape == (3, max(lengths)) and len(set(lengths)) > 1  # some padding to check
    for i, r in enumerate(rows[:3]):
        n, m = r["labels"].count(-100), lengths[i]
        assert batch["attention_mask"][i, :m].all() and not batch["attention_mask"][i, m:].any()
        assert (batch["input_ids"][i, m:] == tok.pad_token_id).all()
        assert (batch["labels"][i, :n] == -100).all() and (batch["labels"][i, m:] == -100).all()
        assert batch["labels"][i, n:m].tolist() == r["input_ids"][n:]
    # the model's loss is the mean cross-entropy over reply tokens only
    with torch.no_grad():
        out = model(**batch)
        logits, labels = out.logits[:, :-1].float(), batch["labels"][:, 1:]
        ce = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                                               ignore_index=-100)
        assert torch.allclose(out.loss, ce, atol=1e-5), (out.loss, ce)
        assert int((labels != -100).sum()) == sum(len(r["input_ids"]) - r["labels"].count(-100) for r in rows[:3])
    print(f"  rendering, collation and masks: {len(rows)} examples, prompts {min(lengths)}-{max(lengths)} tokens, "
          f"loss {out.loss.item():.3f} = reply-only cross-entropy {ce.item():.3f}")


def weights(path):
    from safetensors.torch import load_file
    return {k: v for f in sorted(Path(path).glob("*.safetensors")) for k, v in load_file(f).items()}


def test_smoke():
    tmp = Path(tempfile.mkdtemp(prefix="pf_smoke_"))
    try:
        base = tmp / "tiny-olmo3"
        tok = tiny_model(base)
        profiles = json.loads(M.OUT.read_text())[:6] if M.OUT.exists() else M.build(
            22, 0, M.cell_targets(P.load_paragraphs(), M.readings()), [])[:6]
        scenes = json.loads(common.PLACEHOLDER.read_text())
        data = items(profiles, scenes)
        check_rendering_and_masks(tok, data, AutoModelForCausalLM.from_pretrained(base))
        write_jsonl(tmp / "sft.jsonl", data)
        common_args = ["--base", base, "--out-root", tmp, "--cpu", "--max-steps", 3, "--batch-size", 4,
                       "--micro-batch", 2, "--eval-frac", 0.34, "--eval-every", 0.34]

        # SFT: a deadline already past saves after the first step; the rerun resumes there, finishes and merges
        out = tmp / "olmo3-7b-pf-sft-smoke"
        log = run("sft.py", "--data", tmp / "sft.jsonl", "--tag", "smoke", *common_args, "--deadline", time.time())
        st = json.loads((out / "train" / "status.json").read_text())
        assert st["state"] == "training" and st["step"] == 1 and (out / "train" / "checkpoint-1").exists(), st
        assert "stopped at step 1 of 3" in log
        log = run("sft.py", "--data", tmp / "sft.jsonl", "--tag", "smoke", *common_args)
        st = json.loads((out / "train" / "status.json").read_text())
        assert st["state"] == "merged" and st["metrics"]["steps"] == 3 and "eval_loss" in st["metrics"], st
        history = json.loads((out / "train" / "log_history.json").read_text())
        evals = [h["eval_loss"] for h in history if "eval_loss" in h]
        print(f"  sft: train loss {st['metrics']['train_loss']:.3f}, eval loss {evals}, "
              f"held-out profiles {json.loads((out / 'train' / 'split.json').read_text())['eval_profiles']}")
        assert (out / "adapter" / "adapter_model.safetensors").exists() and (out / "pf_train.json").exists()
        for name in common.COPIED:  # the base's own files, byte for byte
            if (base / name).exists():
                assert (out / name).read_bytes() == (base / name).read_bytes(), name
        merged, before = weights(out), weights(base)
        assert set(merged) == set(before) and not any("lora" in k for k in merged)
        changed = [k for k in merged if not torch.equal(merged[k], before[k])]
        assert changed and all(any(t in k for t in sft.LORA_TARGETS) for k in changed), changed[:5]
        reloaded = AutoTokenizer.from_pretrained(out)
        assert common.render(reloaded, data[0]["prompt"]) == common.render(tok, data[0]["prompt"])
        model = AutoModelForCausalLM.from_pretrained(out)  # a plain checkpoint: no peft needed to load it
        assert type(model).__name__ == "Olmo3ForCausalLM"
        print(f"  merge: {len(changed)} of {len(merged)} tensors changed, all LoRA targets; config, tokenizer, chat "
              "template and generation config identical to the base")
        assert "nothing to do" in run("sft.py", "--data", tmp / "sft.jsonl", "--tag", "smoke", *common_args)

        # DPO on the merged SFT model (the default base for the same tag), chosen vs rejected made-up replies
        pairs = [{"id": x["id"], "profile": x["profile"], "prompt": x["prompt"], "chosen": x["reply"],
                  "rejected": x["rejected"]} for x in data]
        write_jsonl(tmp / "dpo.jsonl", pairs)
        dpo_args = [a for a in common_args if a != base]
        dpo_args.remove("--base")
        log = run("dpo.py", "--data", tmp / "dpo.jsonl", "--tag", "smoke", *dpo_args, "--max-steps", 2)
        dout = tmp / "olmo3-7b-pf-dpo-smoke"
        st = json.loads((dout / "train" / "status.json").read_text())
        assert st["state"] == "merged" and st["metrics"]["steps"] == 2 and "eval_rewards/accuracies" in st["metrics"]
        assert json.loads((dout / "pf_train.json").read_text())["base"] == str(out)
        assert set(weights(dout)) == set(merged)
        print(f"  dpo: train loss {st['metrics']['train_loss']:.4f}, eval loss {st['metrics']['eval_loss']:.4f}, "
              f"eval reward accuracy {st['metrics']['eval_rewards/accuracies']:.2f}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
