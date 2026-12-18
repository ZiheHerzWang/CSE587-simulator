"""Token-reconstruction check (PLAN2 Task 1, amendment 1, user decisions 2026-11-28).

Plan 1 stored reply text only (calib keeps text.strip()), so acts.py must re-tokenize it for teacher forcing. This
check measures, on 512 new probe-train samples generated with the same model, tokenizer, template and sampling, how
far re-tokenized text is from the ids vLLM actually generated, and what that does to the hidden states.

  gen        vLLM, calib.load_vllm's engine settings: one sample per chosen prompt -> results/tokval/samples.jsonl
  compare    transformers bf16, batch 1: forwards of prompt+original ids and prompt+re-tokenized ids
             -> results/tokval/metrics.jsonl, states.npz (DP and R, both versions), report.txt
  --dry-run  the chosen prompts by aimed domain, and the CPU round trip decode(encode(text)) == text on every plan-1
             reply (tokenizer only)

The samples are new draws, used only to validate the procedure; plan 1's records are never touched. Every output is
written once: a phase whose output exists stops instead of overwriting it. The gate (user-approved) is in gate().
"""
import argparse
import json
import os
import random
import sys
from collections import Counter

import numpy as np

import config
import splits
import calib
import prompts as P
import provenance

OUT = config.RESULTS / "tokval"
N = 512
STOP_IDS = (100265, 100257)  # generation_config.json eos_token_id: <|im_end|>, <|endoftext|>


def select_prompts():
    """512 probe-train prompts (sample k0), stratified by the scene's first aim, seed 0."""
    scenes = splits.scenes_by_id()
    k0 = [j for j in splits.gen_jobs(P.load_paragraphs())[1] if j["split"] == "probe_train" and j["sample"] == 0]
    rng = random.Random(0)
    picked = []
    for i, d in enumerate(P.DOMAINS):
        pool = [j for j in k0 if scenes[j["scene"]]["aim"].split()[0] == d]
        picked += rng.sample(pool, N // len(P.DOMAINS) + (i < N % len(P.DOMAINS)))
    return sorted(picked, key=lambda j: j["id"])


def content_ids(token_ids, finish_reason):
    """The reply's own tokens: a final stop token is not part of the stored text."""
    ids = list(token_ids)
    return ids[:-1] if finish_reason == "stop" and ids and ids[-1] in STOP_IDS else ids


def compare_ids(ours, theirs):
    """Exact match, Levenshtein distance, first differing index."""
    first = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), None)
    if first is None and len(ours) != len(theirs):
        first = min(len(ours), len(theirs))
    prev = list(range(len(theirs) + 1))
    for i, a in enumerate(ours, 1):
        cur = [i]
        for j, b in enumerate(theirs, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return {"exact": first is None, "edit": prev[-1], "first_diff": first}


def layer_metrics(a, b):
    """Per layer: cosine similarity and relative L2 error ||a - b|| / ||a|| (a = original)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    cos = (a * b).sum(-1) / np.maximum(na * nb, 1e-300)
    return np.where((na == 0) & (nb == 0), 1.0, cos), np.linalg.norm(a - b, axis=-1) / np.maximum(na, 1e-300)


def prompt_match(hf_rendered, vllm_rendered, hf_ids, vllm_ids):
    """Our pipeline renders with the transformers chat template (calib.chats) and tokenizes that text; both the text
    and the ids must equal what vLLM rendered and tokenized."""
    return hf_rendered == vllm_rendered and list(hf_ids) == list(vllm_ids)


IDENTITY_KEYS = ("path", "revision", "files", "tokenizer", "dtype", "quantization")


def identity_mismatches(vllm_meta, hf_meta):
    """D7: both sides must load the same checkpoint (path, revision, file hashes, which cover config.json,
    tokenizer.json and chat_template.jinja), the tokenizer from the same directory, with the same dtype and
    quantization; returns the keys that differ."""
    return [k for k in IDENTITY_KEYS if vllm_meta.get(k) != hf_meta.get(k)]


def top_k_hits(logits, next_ids, k=20):
    """Share of positions whose actual next token is among the model's top-k logits (diagnostic only)."""
    import torch
    top = torch.topk(logits, k, dim=-1).indices
    return float((top == next_ids[:, None].to(top.device)).any(-1).float().mean())


def gate(s):
    """User-approved 2026-11-28: all prompt ids identical; reply ids identical for >= 99%; R cosine >= 0.999 at every
    layer for every sample; DP states identical; and (D7) the same model identity on the vLLM and transformers sides.
    Returns (verdict, failed criteria)."""
    fails = [name for name, ok in (
        ("model identity", not s.get("identity")),
        ("prompt ids", s["prompt_exact"] == s["n"]),
        ("reply ids >= 99%", s["reply_exact"] >= 0.99 * s["n"]),
        ("R cosine >= 0.999", s["r_cos_min"] >= 0.999),
        ("DP identical", s["dp_max_abs"] == 0.0)) if not ok]
    return ("FAIL" if fails else "PASS"), fails


def refuse_existing(path):
    if path.exists():
        sys.exit(f"{path} exists; outputs are write-once (move it aside only with the user's approval)")


def roundtrip(tok):
    recs = [r for r in calib.load_records(config.RESULTS / "scenes_olmo.jsonl") if r["valid"]]
    ok = sum(tok.decode(tok(r["output"], add_special_tokens=False)["input_ids"]) == r["output"] for r in recs)
    return ok, len(recs)


def gen_phase():
    refuse_existing(OUT / "samples.jsonl")
    import run
    run.set_cache_env()
    import torch
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM, SamplingParams
    # the engine settings of calib.load_vllm, kept literally so the samples come from the same engine configuration
    llm = LLM(model=str(config.OLMO), tensor_parallel_size=torch.cuda.device_count(), dtype="bfloat16",
              max_model_len=8192, gpu_memory_utilization=0.90, seed=0, language_model_only=True,
              enable_prefix_caching=True, generation_config="vllm", disable_custom_all_reduce=True)
    tok = llm.get_tokenizer()
    jobs = select_prompts()
    rendered = calib.chats(tok, jobs, calib.SYSTEM["olmo3"])
    s = calib.SAMPLING
    params = SamplingParams(temperature=s["temperature"], top_p=s["top_p"], top_k=s["top_k"], max_tokens=200)
    outs = llm.generate(rendered, [params] * len(jobs), use_tqdm=False)
    OUT.mkdir(parents=True, exist_ok=True)
    mc = llm.model_config  # D7: what vLLM actually loaded
    meta = provenance.model_identity(mc.model, config.REVISIONS["olmo3"], weights=True)
    meta |= {"dtype": str(mc.dtype).replace("torch.", ""), "quantization": mc.quantization,
             "tokenizer": str(mc.tokenizer), "max_model_len": mc.max_model_len, "packages": provenance.package_versions()}
    (OUT / "gen_meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    with (OUT / "samples.jsonl").open("w") as f:
        for j, text, o in zip(jobs, rendered, outs):
            c = o.outputs[0]
            f.write(json.dumps({"id": j["id"], "rendered": text, "prompt_token_ids": list(o.prompt_token_ids),
                                "token_ids": list(c.token_ids), "finish_reason": c.finish_reason,
                                "stop_reason": c.stop_reason, "raw_text": c.text, "stored_text": c.text.strip()})
                    + "\n")
    print(f"[gen] {len(jobs)} samples written", flush=True)


def compare_phase():
    for name in ("metrics.jsonl", "states.npz", "report.txt"):
        refuse_existing(OUT / name)
    samples = [json.loads(line) for line in (OUT / "samples.jsonl").read_text().splitlines()]
    if len(samples) != N or [s["id"] for s in samples] != [j["id"] for j in select_prompts()]:
        sys.exit(f"samples.jsonl does not hold the {N} selected prompts in order; stop")
    import run
    run.set_cache_env()
    import torch
    import acts
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(config.OLMO)
    model = AutoModelForCausalLM.from_pretrained(config.OLMO, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    model.eval()
    acts.raw_states(model)  # the same state definition and forward path as the extraction (acts.hidden, batch 1)
    hf_meta = provenance.model_identity(config.OLMO, config.REVISIONS["olmo3"], weights=True)
    hf_meta |= {"tokenizer": str(config.OLMO), "dtype": str(next(model.parameters()).dtype).replace("torch.", ""),
                "quantization": getattr(model.config, "quantization_config", None), "packages": provenance.package_versions()}
    vllm_meta = json.loads((OUT / "gen_meta.json").read_text())
    rows, dp_o, dp_t, r_o, r_t = [], [], [], [], []
    for s, job in zip(samples, select_prompts()):
        hf_rendered = calib.chats(tok, [job], calib.SYSTEM["olmo3"])[0]
        ours = tok(hf_rendered, add_special_tokens=False)["input_ids"]
        orig = content_ids(s["token_ids"], s["finish_reason"])
        retok = tok(s["stored_text"], add_special_tokens=False)["input_ids"]
        dp = len(ours) - 1
        states = []
        for k, reply in enumerate((orig, retok)):
            hb = acts.hidden(model, [{"ids": ours + reply}])[:, 0]  # [33, seq, 4096], bf16
            if k == 0:  # D7 diagnostic: logits at positions dp .. dp+len-1 predict the vLLM-sampled reply tokens
                with torch.inference_mode():
                    hits = top_k_hits(model.lm_head(model.model.norm(hb[-1, dp: dp + len(orig)])), torch.tensor(orig), k=20)
            h = hb.float()
            states.append((h[:, dp].cpu().numpy(), h[:, dp + 1: dp + 1 + len(reply)].mean(1).cpu().numpy()))
        (a_dp, a_r), (b_dp, b_r) = states
        cos, rel = layer_metrics(a_r, b_r)
        _, dp_rel = layer_metrics(a_dp, b_dp)
        rows.append({"id": s["id"], "prompt_exact": prompt_match(hf_rendered, s["rendered"], ours, s["prompt_token_ids"]),
                     **{f"reply_{k}": v for k, v in compare_ids(retok, orig).items()},
                     "len_orig": len(orig), "len_retok": len(retok), "finish_reason": s["finish_reason"],
                     "stripped": s["raw_text"] != s["stored_text"],
                     "dp_max_abs": float(np.abs(a_dp - b_dp).max()), "dp_rel": dp_rel.tolist(),
                     "r_cos": cos.tolist(), "r_rel": rel.tolist(), "top20_hit": hits})
        dp_o.append(a_dp), dp_t.append(b_dp), r_o.append(a_r), r_t.append(b_r)
    with (OUT / "metrics.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    np.savez(OUT / "states.npz", ids=np.array([s["id"] for s in samples]), dp_orig=np.array(dp_o, np.float16),
             dp_retok=np.array(dp_t, np.float16), r_orig=np.array(r_o, np.float16), r_retok=np.array(r_t, np.float16))
    ok, total = roundtrip(tok)
    report(rows, ok, total, tok, identity_mismatches(vllm_meta, hf_meta), vllm_meta, hf_meta)


def report(rows, rt_ok, rt_total, tok, identity, vllm_meta, hf_meta):
    n = len(rows)
    r_cos, r_rel, dp_rel = (np.array([r[k] for r in rows]) for k in ("r_cos", "r_rel", "dp_rel"))
    s = {"n": n, "prompt_exact": sum(r["prompt_exact"] for r in rows), "reply_exact": sum(r["reply_exact"] for r in rows),
         "r_cos_min": float(r_cos.min()), "dp_max_abs": float(max(r["dp_max_abs"] for r in rows)), "identity": identity}
    verdict, fails = gate(s)
    ident = provenance.model_identity(config.OLMO, config.REVISIONS["olmo3"], weights=False)
    pct = lambda x, q: float(np.percentile(x, q))
    lines = [f"Token-reconstruction check (PLAN2 Task 1). Gate: {verdict}" + (f" (failed: {', '.join(fails)})" if fails else ""),
             f"model {ident['path']}@{ident['revision']}; tokenizer.json {ident['files'].get('tokenizer.json', '')[:16]}; "
             f"chat_template.jinja {ident['files'].get('chat_template.jinja', '')[:16]}; {provenance.package_versions()}",
             f"model identity, vLLM vs transformers ({', '.join(IDENTITY_KEYS)}): "
             + ("identical" if not identity else f"DIFFERENT in {identity}")
             + f"; vLLM dtype {vllm_meta.get('dtype')}, quantization {vllm_meta.get('quantization')}; transformers dtype "
             f"{hf_meta.get('dtype')}, quantization {hf_meta.get('quantization')}",
             f"prompt text (transformers chat template) and ids identical to vLLM's: {s['prompt_exact']}/{n}",
             f"reply ids identical: {s['reply_exact']}/{n}; mismatches: edit distance "
             f"{Counter(r['reply_edit'] for r in rows if not r['reply_exact']).most_common(5)}, first diff at "
             f"{Counter('start' if r['reply_first_diff'] == 0 else 'end' if r['reply_first_diff'] >= min(r['len_orig'], r['len_retok']) - 1 else 'middle' for r in rows if not r['reply_exact'])}",
             f"stored text lost whitespace (raw != stripped): {sum(r['stripped'] for r in rows)}/{n}; "
             f"finish reasons {Counter(r['finish_reason'] for r in rows)}",
             f"DP: max abs diff {s['dp_max_abs']:.3g}; relative L2 per layer mean {dp_rel.mean():.3g}, max {dp_rel.max():.3g}",
             f"R cosine: min {s['r_cos_min']:.6f}; samples with any layer < 0.999: {(r_cos.min(1) < 0.999).sum()}/{n}",
             f"R relative L2 over samples x layers: mean {r_rel.mean():.3g}, 95th pct {pct(r_rel, 95):.3g}, max {r_rel.max():.3g}",
             "R relative L2 per layer (mean / 95th / max):"]
    lines += [f"  layer {k:2d}: {r_rel[:, k].mean():.3g} / {pct(r_rel[:, k], 95):.3g} / {r_rel[:, k].max():.3g}"
              for k in range(r_rel.shape[1])]
    hits = np.array([r["top20_hit"] for r in rows])
    lines.append(f"diagnostic (no threshold): vLLM-sampled reply tokens in transformers' top 20: mean {hits.mean():.4f}, "
                 f"min over samples {hits.min():.4f}")
    lines.append(f"plan-1 replies, decode(encode(text)) == text: {rt_ok}/{rt_total}")
    lines.append("Probe-effect check: pending (PLAN2 Task 6b, after the probes exist; its pass rule needs user approval).")
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def dry_run():
    from transformers import AutoTokenizer
    jobs = select_prompts()
    scenes = splits.scenes_by_id()
    print(f"[plan] tokval: {len(jobs)} prompts by first aim "
          f"{Counter(scenes[j['scene']]['aim'].split()[0] for j in jobs)}", flush=True)
    ok, total = roundtrip(AutoTokenizer.from_pretrained(config.OLMO))
    print(f"[roundtrip] plan-1 replies, decode(encode(text)) == text: {ok}/{total}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["gen", "compare", "dry-run"])
    args = ap.parse_args()
    {"gen": gen_phase, "compare": compare_phase, "dry-run": dry_run}[args.phase]()


if __name__ == "__main__":
    main()
