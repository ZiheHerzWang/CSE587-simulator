"""Residual-stream extraction (PLAN2 Task 3): OLMo 3 7B states at DP, R and P_end for every plan-1 acting prompt and
every reading (story-judge) prompt, into results/acts/run_<config hash>/.

Rows
- acting rows: one per (split, profile, scene) prompt, 8,280; each row's samples are teacher-forced (prompt ids +
  re-tokenized stored reply). DP and P_end come from sample k0 (identical prefix); R = mean over the reply's content
  tokens, averaged over the row's samples.
- profile rows: the 760 profiles with trait text; reading_dp / reading_pend from the story-judge prompt, acting_pend
  from the profile's first acting sequence (the persona precedes the scene, so P_end does not depend on it).
Arrays (fp16 memmaps): acting_dp, acting_r [rows, 33, 4096]; acting_pend, reading_pend [profiles, 5, 17, 4096]
(layers 0, 2, ..., 32; an omitted domain stays all zeros); acting_pend_word, reading_pend_word (the same, at each
paragraph's word-end token; user, 2026-11-28); reading_dp [profiles, 33, 4096].

A chunk (64 rows with all their samples) is marked done only after its arrays are flushed, so a killed job redoes at
most the chunk it was in. provenance.begin refuses a resume whose configuration differs in anything; manifest.json is
written once, after validate() finds every expected state filled. It needs results/tokval/report.txt to say PASS.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

import config
import splits
import calib
import positions
import prompts as P
import provenance

ROOT = config.RESULTS / "acts"
CODE = ("acts.py", "positions.py", "splits.py", "config.py", "provenance.py", "run.py")


def PEND_LAYERS(n_states):
    return list(range(0, n_states, 2))


def plan_rows():
    """(acting rows, profile rows) in plan 1's job order."""
    stories, scenes = splits.gen_jobs(P.load_paragraphs())
    acting, where = [], {}
    for j in scenes:
        rid = j["id"].rsplit("/", 1)[0]
        if rid not in where:
            where[rid] = len(acting)
            acting.append({"row": len(acting), "id": rid, "split": j["split"], "profile": j["profile"],
                           "scene": j["scene"], "prompt": j["prompt"], "samples": []})
        acting[where[rid]]["samples"].append(j["id"])
    prof = [{"prow": k, "profile": s["profile"], "split": s["split"], "prompt": s["prompt"]}
            for k, s in enumerate(stories)]
    return acting, prof


def profiles_by_id():
    return {p["id"]: p for p in splits.probe_train_profiles() + splits.probe_val_profiles() + splits.default_profiles()}


def build_sequences(tok, acting, prof, records, paragraphs):
    """One sequence per acting sample and per reading profile. A missing or invalid reply stops the build."""
    valid = {}
    for r in records:
        if r["kind"] == "scene" and r["valid"]:
            valid.setdefault(r["id"], r["output"])
    profiles, prow = profiles_by_id(), {p["profile"]: p["prow"] for p in prof}
    render = lambda prompt: calib.chats(tok, [{"prompt": prompt}], calib.SYSTEM["olmo3"])[0]
    seqs, pend_seen = [], set()
    for r in acting:
        text = render(r["prompt"])
        spans = positions.paragraph_spans(profiles[r["profile"]], paragraphs, text)
        for k, sid in enumerate(r["samples"]):
            if sid not in valid:
                sys.exit(f"no valid reply for {sid}; plan 1's records are incomplete, stop")
            pos = positions.positions(tok, text, spans, reply=valid[sid])
            source = k == 0 and r["profile"] in prow and r["profile"] not in pend_seen
            pend_seen |= {r["profile"]} if source else set()
            seqs.append(pos | {"kind": "acting", "row": r["row"], "k": k, "prow": prow.get(r["profile"]),
                               "pend_source": source})
    for p in prof:
        text = render(p["prompt"])
        pos = positions.positions(tok, text, positions.paragraph_spans(profiles[p["profile"]], paragraphs, text))
        seqs.append(pos | {"kind": "reading", "prow": p["prow"]})
    return seqs


def chunks(seqs, chunk_rows=64):
    """[(chunk id, sequences)]: consecutive acting rows with all their samples, then reading profiles."""
    out = []
    for kind, key in (("acting", "row"), ("reading", "prow")):
        mine = [s for s in seqs if s["kind"] == kind]
        keys = sorted({s[key] for s in mine})
        for i in range(0, len(keys), chunk_rows):
            ks = set(keys[i:i + chunk_rows])
            out.append((f"{kind}/{i // chunk_rows}", [s for s in mine if s[key] in ks]))
    return out


def open_arrays(run_dir, n_rows, n_prof, n_states, hidden_size):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    np_ = len(PEND_LAYERS(n_states))
    shapes = {"acting_dp": (n_rows, n_states, hidden_size), "acting_r": (n_rows, n_states, hidden_size),
              "acting_pend": (n_prof, 5, np_, hidden_size), "reading_dp": (n_prof, n_states, hidden_size),
              "reading_pend": (n_prof, 5, np_, hidden_size),
              # word-end states (user, 2026-11-28): the same layers, at every paragraph's word-end token
              "acting_pend_word": (n_prof, 5, np_, hidden_size), "reading_pend_word": (n_prof, 5, np_, hidden_size)}
    arrays = {}
    for name, shape in shapes.items():
        path = run_dir / f"{name}.npy"
        if path.exists():
            arrays[name] = np.lib.format.open_memmap(path, mode="r+")
            if arrays[name].shape != shape or arrays[name].dtype != np.float16:
                sys.exit(f"{path}: shape {arrays[name].shape} {arrays[name].dtype}, expected {shape} float16")
        else:
            arrays[name] = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=shape)
    return arrays


def raw_states(model):
    """State 32 = block 32's own output. transformers otherwise substitutes the final-normed output for the last
    hidden state (output_capturing, tie_last_hidden_states); DESIGN defines every state as a residual-stream state."""
    model.config.tie_last_hidden_states = False
    return model


def hidden(model, batch):
    """[states, batch, tokens, hidden] for right-padded sequences (positions start at 0 for every sequence). The
    base model is called directly, so no logits are computed."""
    import torch
    raw_states(model)
    base = getattr(model, "model", model)
    device = next(model.parameters()).device
    width = max(len(s["ids"]) for s in batch)
    ids = torch.tensor([s["ids"] + [0] * (width - len(s["ids"])) for s in batch], device=device)
    mask = torch.tensor([[1] * len(s["ids"]) + [0] * (width - len(s["ids"])) for s in batch], device=device)
    with torch.inference_mode():
        return torch.stack(base(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states, 0)


def self_check(model, seqs, n=16, tol=5e-2, out=None):
    """At job start: the batched, right-padded forward must reproduce single-sequence forwards (DP and R states,
    every layer) on the real model. Returns per-layer cosine, relative L2 and max |difference| for DP and R, plus the
    largest relative L2, and stops above tol. With out, the states themselves go to <out>.npz (float32,
    [sequences, states, hidden]) so the report can apply the probes to both and give readout differences.

    Why tol = 5e-2 (relative L2): bf16 keeps 8 significant bits (unit roundoff 2^-8 = 3.9e-3), and batch-dependent
    kernel choices (padding changes the matmul tiling and the reduction order) typically move 32-layer residual
    states by about 1e-3 to 1e-2 relative. A padding or attention-mask error lets pad tokens into real positions and
    moves states by order 0.1 to 1. 5e-2 sits between the two ranges; the per-layer numbers are recorded so the
    actual GPU margin is reported, not assumed."""
    import sys
    import torch
    part = [s for s in seqs if s["kind"] == "acting"][:n]
    batched = hidden(model, part)
    pairs = {"dp": ([], []), "r": ([], [])}
    for b, s in enumerate(part):
        single = hidden(model, [s])[:, 0]
        a, e = s["reply"]
        pairs["dp"][0].append(batched[:, b, s["dp"]].float())
        pairs["dp"][1].append(single[:, s["dp"]].float())
        pairs["r"][0].append(batched[:, b, a:e].float().mean(1))
        pairs["r"][1].append(single[:, a:e].float().mean(1))
    res, arrays = {}, {}
    for k, (xs, ys) in pairs.items():
        x, y = torch.stack(xs), torch.stack(ys)  # [sequences, states, hidden]
        d = x - y
        res[f"{k}_cos"] = torch.nn.functional.cosine_similarity(x, y, dim=-1).min(0).values.tolist()
        res[f"{k}_rel"] = (d.norm(dim=-1) / y.norm(dim=-1).clamp_min(1e-12)).max(0).values.tolist()
        res[f"{k}_maxabs"] = d.abs().amax(dim=(0, 2)).tolist()
        arrays[f"{k}_batched"], arrays[f"{k}_single"] = x.cpu().numpy(), y.cpu().numpy()
    res["max_rel"] = max(max(res["dp_rel"]), max(res["r_rel"]))
    res["n"], res["tol"] = len(part), tol
    if out is not None:
        out = Path(out)
        np.savez(out.with_suffix(".npz"), rows=np.array([s["row"] for s in part]), k=np.array([s["k"] for s in part]), **arrays)
        out.with_suffix(".json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"[self-check] batched vs single forward, {len(part)} sequences: max relative L2 {res['max_rel']:.2e} "
          f"(stop above {tol}); min cosine DP {min(res['dp_cos']):.6f}, R {min(res['r_cos']):.6f}", flush=True)
    if res["max_rel"] > tol:
        sys.exit(f"batched and single forwards disagree (relative L2 {res['max_rel']:.2e} > {tol}); stop")
    return res


def all_done(run_dir, plan):
    return {cid for cid, _ in plan} <= done_chunks(run_dir)


def check_tokval_identity(report, model_dir):
    """The tokenizer and chat template acts uses must be the ones tokval validated."""
    import re
    import sys
    text = Path(report).read_text()
    for name in ("tokenizer.json", "chat_template.jinja"):
        m = re.search(re.escape(name) + r" ([0-9a-f]{16})", text)
        if not m or m.group(1) != provenance.sha256_file(Path(model_dir) / name)[:16]:
            sys.exit(f"{name} differs from the one tokval validated ({report}); stop")


def done_chunks(run_dir):
    path = Path(run_dir) / "progress.jsonl"
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text().splitlines():
        try:
            done.add(json.loads(line)["chunk"])
        except json.JSONDecodeError:
            pass  # a line cut by a kill: that chunk was not marked, so it is redone
    return done


def mark_done(run_dir, chunk_id):
    with (Path(run_dir) / "progress.jsonl").open("a") as f:
        f.write(json.dumps({"chunk": chunk_id}) + "\n")


def extract(model, chunk_list, arrays, run_dir, batch=16):
    done = done_chunks(run_dir)
    for cid, seqs in chunk_list:
        if cid in done:
            continue
        r_sum, r_n = {}, {}
        for i in range(0, len(seqs), batch):
            part = seqs[i:i + batch]
            h = hidden(model, part)
            pend_layers = PEND_LAYERS(h.shape[0])
            for b, s in enumerate(part):
                if s["kind"] == "acting":
                    if s["k"] == 0:
                        arrays["acting_dp"][s["row"]] = h[:, b, s["dp"]].float().cpu().numpy()
                    a, e = s["reply"]
                    r_sum[s["row"]] = r_sum.get(s["row"], 0) + h[:, b, a:e].float().mean(1).cpu().numpy()
                    r_n[s["row"]] = r_n.get(s["row"], 0) + 1
                    if s["pend_source"]:
                        for di, d in enumerate(P.DOMAINS):
                            if d in s["pend"]:
                                arrays["acting_pend"][s["prow"], di] = h[pend_layers, b, s["pend"][d]].float().cpu().numpy()
                                arrays["acting_pend_word"][s["prow"], di] = h[pend_layers, b, s["word_end"][d]].float().cpu().numpy()
                else:
                    arrays["reading_dp"][s["prow"]] = h[:, b, s["dp"]].float().cpu().numpy()
                    for di, d in enumerate(P.DOMAINS):
                        if d in s["pend"]:
                            arrays["reading_pend"][s["prow"], di] = h[pend_layers, b, s["pend"][d]].float().cpu().numpy()
                            arrays["reading_pend_word"][s["prow"], di] = h[pend_layers, b, s["word_end"][d]].float().cpu().numpy()
        for row, total in r_sum.items():
            arrays["acting_r"][row] = total / r_n[row]
        for a in arrays.values():
            a.flush()
        mark_done(run_dir, cid)
        print(f"[chunk] {cid} done ({len(seqs)} sequences)", flush=True)


def validate(arrays, seqs):
    """Every expected state is filled and every omitted-domain slot is still zero; [] means valid."""
    bad = []
    nz = lambda x: bool(np.any(np.asarray(x) != 0))
    for name, a in arrays.items():
        if not np.isfinite(np.asarray(a)).all():
            bad.append(f"{name} holds non-finite values")
    for s in seqs:
        if s["kind"] == "acting" and s["k"] == 0:
            if not nz(arrays["acting_dp"][s["row"]]) or not nz(arrays["acting_r"][s["row"]]):
                bad.append(f"acting row {s['row']} empty")
        if s["kind"] == "reading" or s.get("pend_source"):
            ctx = "reading" if s["kind"] == "reading" else "acting"
            if s["kind"] == "reading" and not nz(arrays["reading_dp"][s["prow"]]):
                bad.append(f"reading profile {s['prow']} empty")
            for name in (f"{ctx}_pend", f"{ctx}_pend_word"):
                for di, d in enumerate(P.DOMAINS):
                    if nz(arrays[name][s["prow"], di]) != (d in s["pend"]):
                        bad.append(f"{name} profile {s['prow']} domain {d} filled={not (d in s['pend'])}")
    return bad


def index_lines(acting, prof, seqs):
    profiles = profiles_by_id()
    act = [json.dumps({k: r[k] for k in ("row", "id", "split", "profile", "scene")} | {"n_samples": len(r["samples"])})
           for r in acting]
    pro = [json.dumps({"prow": p["prow"], "profile": p["profile"], "split": p["split"],
                       "cells": profiles[p["profile"]]["cells"]}) for p in prof]
    tok = [json.dumps({k: s.get(k) for k in ("kind", "row", "k", "prow", "dp", "reply", "pend", "pend_merged",
                                             "span_tokens", "order", "word_end", "pend_token", "word_end_token",
                                             "pend_source")} | {"ids": s["ids"]}) for s in seqs]
    return {"index_acting.jsonl": act, "index_profiles.jsonl": pro, "tokens.jsonl": tok}


def write_once(path, lines):
    text = "".join(line + "\n" for line in lines)
    if path.exists():
        if path.read_text() != text:
            sys.exit(f"{path} differs from the rebuilt one; resume refused")
        return
    path.write_text(text)


def run_config(tok, seqs, lines, gpu, weights=True):
    h = lambda b: hashlib.sha256(b).hexdigest()
    inputs = [config.RESULTS / "scenes_olmo.jsonl"] + [P.HERE / f for f in (
        "profiles_pull.json", "train/profiles_train.json", "train/targets.json", "scenes.json", "scenes_train.json",
        "prompts.py", "calib.py")] + sorted(P.PARAGRAPH_DIR.glob("[OCEAN].json")) + sorted(P.PARAGRAPH_V2.glob("[OCEAN].json"))
    return {"model": provenance.model_identity(config.OLMO, config.REVISIONS["olmo3"], weights=weights),
            "packages": provenance.package_versions(), "gpu": gpu,
            "code": {f: provenance.sha256_file(config.HERE / f) for f in CODE},
            "inputs": {str(p): provenance.sha256_file(p) for p in inputs},
            "rows": {name: h("".join(v).encode()) for name, v in lines.items()},
            "counts": {"sequences": len(seqs), "acting_rows": len(lines["index_acting.jsonl"]),
                       "profiles": len(lines["index_profiles.jsonl"])},
            "positions": positions.__doc__, "states": "hidden_states 0..32 (embeddings + the raw output of each of the 32 blocks; tie_last_hidden_states off)",
            "pend_layers": PEND_LAYERS(33), "compute": "bf16, sdpa attention, right padding, batch 16",
            "storage": "float16", "chunk_rows": 64, "system_turn": calib.SYSTEM["olmo3"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    import run
    run.set_cache_env()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(config.OLMO)
    acting, prof = plan_rows()
    seqs = build_sequences(tok, acting, prof, calib.load_records(config.RESULTS / "scenes_olmo.jsonl"),
                           P.load_paragraphs())
    lines = index_lines(acting, prof, seqs)
    gb = (2 * len(acting) * 33 + len(prof) * 33 + 4 * len(prof) * 5 * 17) * 4096 * 2 / 1e9
    merged = sum(v for s in seqs if s["kind"] == "reading" or s["pend_source"] for v in s["pend_merged"].values())
    print(f"[plan] acts: {len(seqs)} sequences, {len(acting)} acting rows, {len(prof)} profile rows, "
          f"{len(chunks(seqs))} chunks, arrays {gb:.1f} GB; P_end tokens that also cover separators: {merged}",
          flush=True)
    if args.dry_run:
        print(f"[plan] light config hash (no weight hashes): {provenance.config_hash(run_config(tok, seqs, lines, None, weights=False))[:12]}")
        return
    report = config.RESULTS / "tokval" / "report.txt"
    if not report.exists() or not report.read_text().startswith("Token-reconstruction check (PLAN2 Task 1). Gate: PASS"):
        sys.exit("tokval has not passed (results/tokval/report.txt); extraction waits for it or for the user's decision")
    check_tokval_identity(report, config.OLMO)
    import torch
    from transformers import AutoModelForCausalLM
    cfg = run_config(tok, seqs, lines, torch.cuda.get_device_name(0))
    run_dir = ROOT / f"run_{provenance.config_hash(cfg)[:12]}"
    provenance.begin(run_dir, cfg)
    for name, v in lines.items():
        write_once(run_dir / name, v)
    model = AutoModelForCausalLM.from_pretrained(config.OLMO, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    model.eval()
    raw_states(model)
    job = os.environ.get("SLURM_JOB_ID", "local")
    self_check(model, seqs, out=run_dir / f"self_check_{job}")  # one record per job: every job's forward is checked
    arrays = open_arrays(run_dir, len(acting), len(prof), model.config.num_hidden_layers + 1, model.config.hidden_size)
    plan = chunks(seqs)
    extract(model, plan, arrays, run_dir)
    if not all_done(run_dir, plan):
        print(f"[status] acts: {len(done_chunks(run_dir))}/{len(plan)} chunks INCOMPLETE", flush=True)
        return
    bad = validate(arrays, seqs)
    if bad:
        print(f"[status] acts: FAILED validation ({len(bad)} problems, e.g. {bad[:3]})", flush=True)
        sys.exit(1)
    files = [f"{n}.npy" for n in arrays] + list(lines) + sorted(f.name for f in run_dir.glob("self_check_*"))
    provenance.finish(run_dir, {"status": "COMPLETE", "config_hash": provenance.config_hash(cfg),
                                "shapes": {n: list(a.shape) for n, a in arrays.items()},
                                "files": {f: provenance.sha256_file(run_dir / f) for f in files},
                                "chunks": len(plan), "pend_merged": merged})
    print(f"[status] acts: {len(plan)}/{len(plan)} chunks COMPLETE ({run_dir.name})", flush=True)


if __name__ == "__main__":
    main()
