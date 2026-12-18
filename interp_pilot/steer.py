"""Does behaviour follow the persona level in OLMo's state before the reply? (STEER.md: design and decision rules,
written 2026-12-15 before any run.)

For a persona prompt, d = DP state with trait text - DP state without trait text (same shell and scene, stored by
acts.py). An arm adds (dose - 1) * d to the residual stream after block L, at the last prompt token and at every
generated token. Dose 1 is the unchanged model, 2 doubles the persona's effect on the state, 0 removes it. The swap
arm adds the d of another persona of the same shell with a very different target.

  prepare  CPU: verifies the acts run, writes results/steer/{vectors.npy, index.json, config.json}
  gen      one process per GPU (--shard i/N): OLMo replies for every arm -> results/steer/replies.<i>of<N>.jsonl
  judge    Qwen3.6, the reply judge of run.py -> results/steer/reply_qwen.jsonl
  report   CPU -> results/steer/report.txt and report.json

Probe-val only; the test split is never loaded. Every step resumes from its files.
"""
import argparse
import json
import re
import sys
from collections import defaultdict

import numpy as np

import config
import splits
import calib
import labels
import prompts as P
import provenance

OUT = config.RESULTS / "steer"
ARMS = {  # name: (layer, dose, whose d)
    "base": (20, 1, "own"),
    "L20_x2": (20, 2, "own"),  # primary
    "L20_x3": (20, 3, "own"),
    "L20_x0": (20, 0, "own"),
    "L16_x2": (16, 2, "own"),
    "L24_x2": (24, 2, "own"),
    "L20_swap": (20, 2, "swap"),
}
LAYERS = sorted({a[0] for a in ARMS.values()})
MIN_WORDS, MAX_BROKEN = 8, 0.10
CODE = ("steer.py", "splits.py", "config.py")


# ---------- plan

def personas():
    """Probe-val personas with trait text: {id: profile}."""
    return {p["id"]: p for p in splits.probe_val_profiles() if any(p["cells"].values())}


def swap_partner(people, target):
    """{persona: the persona of the same shell whose targets are farthest (mean |difference| over shared domains)};
    ties go to the smaller id, so the choice is deterministic."""
    out = {}
    for p, prof in people.items():
        def gap(q):
            both = [d for d in P.DOMAINS if target[p][d] is not None and target[q][d] is not None]
            return sum(abs(target[p][d] - target[q][d]) for d in both) / len(both)
        others = [q for q in sorted(people) if q != p and people[q]["shell"] == prof["shell"]]
        out[p] = max(others, key=gap)  # max keeps the first of equals
    return out


def jobs(rows, partner):
    return [{"id": f"steer/{arm}/{r['profile']}/{r['scene']}/k0", "kind": "scene", "profile": r["profile"],
             "split": "probe_val", "scene": r["scene"], "sample": 0, "arm": arm,
             "source": partner[r["profile"]] if ARMS[arm][2] == "swap" else r["profile"],
             "prompt": r["prompt"], "max_new_tokens": 200}
            for arm in ARMS for r in rows]


def plan():
    import acts
    people = personas()
    cells = P.load_json("train/targets.json")["cells"]
    target = {p: labels.targets(prof, cells)[0] for p, prof in people.items()}
    acting, _ = acts.plan_rows()
    rows = [r for r in acting if r["split"] == "probe_val" and r["profile"] in people]
    default = {(r["profile"], r["scene"]): r["row"] for r in acting if r["split"] == "default"}
    return people, target, rows, default


def prepare():
    import acts
    import report_a123
    people, target, rows, default = plan()
    run_dir = report_a123.complete_run(acts.ROOT)  # sha256 of every array
    dp = np.load(run_dir / "acting_dp.npy", mmap_mode="r")
    vec = np.zeros((len(rows), len(LAYERS), dp.shape[2]), dtype=np.float32)
    for k, r in enumerate(rows):
        base = default[(f"D-{people[r['profile']]['shell']}", r["scene"])]
        vec[k] = dp[r["row"], LAYERS].astype(np.float32) - dp[base, LAYERS].astype(np.float32)
    if not np.isfinite(vec).all() or (np.abs(vec).sum((1, 2)) == 0).any():
        sys.exit("a persona vector is empty or not finite; stop")
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "vectors.npy", vec)
    (OUT / "index.json").write_text(json.dumps({"rows": [[r["profile"], r["scene"]] for r in rows],
                                                "partner": swap_partner(people, target)}) + "\n")
    cfg = {"arms": {k: list(v) for k, v in ARMS.items()}, "acts_run": run_dir.name, "sampling": calib.SAMPLING,
           "code": {f: provenance.sha256_file(config.HERE / f) for f in CODE},
           "vectors": provenance.sha256_file(OUT / "vectors.npy"), "olmo": config.REVISIONS["olmo3"]}
    path = OUT / "config.json"
    if path.exists() and json.loads(path.read_text()) != cfg:
        sys.exit(f"{path} was written by another configuration; resume refused (move results/steer away to restart)")
    path.write_text(json.dumps(cfg, indent=1) + "\n")
    norms = np.linalg.norm(vec, axis=2)
    print(f"[status] prepare: {len(rows)} prompts x {len(ARMS)} arms; |d| per layer "
          + ", ".join(f"L{l} {norms[:, i].mean():.1f}" for i, l in enumerate(LAYERS)), flush=True)


# ---------- generation

class Steer:
    """Adds one vector per sequence to the output of block L, at the last position of every forward call: the last
    prompt token in the prefill (left padding) and the new token afterwards."""

    def __init__(self, model, layers=LAYERS):
        self.vec = {}
        for l in layers:
            model.model.layers[l - 1].register_forward_hook(self._hook(l))

    def _hook(self, l):
        def add(module, args, output):
            v = self.vec.get(l)
            if v is None:
                return output
            h = output[0] if isinstance(output, tuple) else output
            h = h.clone()
            h[:, -1] += v.to(h.dtype)
            return (h,) + output[1:] if isinstance(output, tuple) else h
        return add


def batch_vectors(part, vec, where, layers=LAYERS):
    """{layer: [batch, hidden]} of (dose - 1) * d; zero at the layers an arm does not touch."""
    out = {l: np.zeros((len(part), vec.shape[2]), dtype=np.float32) for l in layers}
    for b, j in enumerate(part):
        layer, dose, _ = ARMS[j["arm"]]
        out[layer][b] = (dose - 1) * vec[where[(j["source"], j["scene"])], layers.index(layer)]
    return out


def make_generate(model, tok, vec, where, layers=LAYERS):
    import torch
    steer = Steer(model, layers)

    def generate(part, sampling):
        enc = tok(calib.chats(tok, part, calib.SYSTEM["olmo3"]), return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        steer.vec = {l: torch.tensor(v, device=model.device) for l, v in batch_vectors(part, vec, where, layers).items()}
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=max(j["max_new_tokens"] for j in part),
                                 pad_token_id=tok.pad_token_id, **sampling)
        steer.vec = {}
        new = gen[:, enc["input_ids"].shape[1]:]
        return (tok.batch_decode(new, skip_special_tokens=True), int((new != tok.pad_token_id).sum()),
                f"{new.shape[1]} steps")
    return generate


def gen(shard, batch):
    i, n = map(int, shard.split("/"))
    index = json.loads((OUT / "index.json").read_text())
    cfg = json.loads((OUT / "config.json").read_text())
    if cfg["code"]["steer.py"] != provenance.sha256_file(config.HERE / "steer.py"):
        sys.exit("steer.py changed since prepare; stop")
    _, _, rows, _ = plan()
    if [[r["profile"], r["scene"]] for r in rows] != index["rows"]:
        sys.exit("the rows differ from prepare's; stop")
    mine = jobs(rows, index["partner"])[i::n]
    path = OUT / f"replies.{i}of{n}.jsonl"
    if [p.name for p in OUT.glob("replies.*") if not p.name.endswith(f"of{n}.jsonl")]:
        sys.exit("results/steer holds replies from another number of GPUs; resume with the same number")
    records = calib.load_records(path)
    import run
    run.check_prompts(mine, records)
    if run.n_pending(mine, records):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.manual_seed(1000 * i + len(records))
        tok = AutoTokenizer.from_pretrained(config.OLMO, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(config.OLMO, dtype=torch.bfloat16, attn_implementation="sdpa")
        model = model.cuda().eval()
        vec = np.load(OUT / "vectors.npy", mmap_mode="r")
        where = {tuple(r): k for k, r in enumerate(index["rows"])}
        calib.run(mine, records, make_generate(model, tok, vec, where), batch, calib.SAMPLING, path, {}, "olmo3/hf-steer")
    print(f"[status] gen {shard}: {run.n_pending(mine, records)} calls pending", flush=True)


def all_replies():
    return [r for p in sorted(OUT.glob("replies.*.jsonl")) for r in calib.load_records(p)]


def judge():
    import run
    index = json.loads((OUT / "index.json").read_text())
    _, _, rows, _ = plan()
    replies = all_replies()
    missing = {j["id"] for j in jobs(rows, index["partner"])} - {r["id"] for r in replies if r["valid"]}
    if missing:
        sys.exit(f"{len(missing)} replies are missing (e.g. {sorted(missing)[0]}); finish gen before judging")
    todo = splits.reply_jobs(replies, splits.scenes_by_id())
    path = OUT / "reply_qwen.jsonl"
    records = calib.load_records(path)
    run.check_prompts(todo, records)
    if run.n_pending(todo, records):
        calib.run(todo, records, calib.load_vllm(config.QWEN, 0, None), run.BATCH, calib.GREEDY, path, {}, "qwen/vllm")
    print(f"[status] judge: {run.n_pending(todo, records)} calls pending", flush=True)


# ---------- report

def broken(text):
    words = re.findall(r"[a-z']+", text.lower())
    return len(words) < MIN_WORDS or len(words) > 140 or (len(words) >= 20 and len(set(words)) / len(words) < 0.45)


def persona_table(ratings, scenes, target):
    """{arm: {domain: {persona: mean acted level over the scenes aimed at the domain}}}; ratings: {(arm, persona,
    scene): {domain: level}}."""
    per = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for (arm, p, s), v in ratings.items():
        for d in scenes[s]["aim"].split():
            if target[p][d] is not None:
                per[arm][d][p].append(v[d])
    return {a: {d: {p: float(np.mean(x)) for p, x in q.items()} for d, q in dd.items()} for a, dd in per.items()}


def mean_gain(table, target, people):
    """Mean over the five traits of the slope of acted level on target, over the given personas (repeats allowed)."""
    slopes = []
    for d in P.DOMAINS:
        ids = [p for p in people if p in table[d]]
        x, y = np.array([target[p][d] for p in ids]), np.array([table[d][p] for p in ids])
        x = x - x.mean()
        slopes.append(float((x * y).sum() / (x * x).sum()))
    return float(np.mean(slopes)), slopes


def verdict(diff, broken_share):
    """STEER.md's rule. diff: {name: (estimate, low, high)}."""
    primary = ("base", "L20_x2", "L20_swap")
    if any(broken_share[a] > broken_share["base"] + MAX_BROKEN for a in primary):
        return "NOT INTERPRETABLE: the primary arm or its control broke the text"
    if diff["L20_x2 - base"][1] > 0 and diff["L20_x2 - L20_swap"][1] > 0:
        return "FOLLOWS: behaviour follows the persona part of the state; the level is there, but too weak"
    if diff["L20_x2 - base"][2] < 0.05:
        return "DOES NOT FOLLOW: doubling the persona part of the state leaves behaviour almost unchanged"
    return "UNDECIDED"


def report(n_boot=2000):
    import lint
    index = json.loads((OUT / "index.json").read_text())
    people, target, rows, _ = plan()
    expected = {j["id"]: j for j in jobs(rows, index["partner"])}
    texts = {r["id"]: r["output"] for r in all_replies() if r["valid"]}
    got = {}
    for r in calib.load_records(OUT / "reply_qwen.jsonl"):
        if r["valid"]:
            got.setdefault(r["id"].removesuffix("/reply_qwen"), P.parse_judge(r["output"]))
    missing = set(expected) - set(got)
    if missing or set(expected) - set(texts):
        sys.exit(f"INCOMPLETE: {len(missing)} of {len(expected)} ratings missing; no report written")
    ratings = {(j["arm"], j["profile"], j["scene"]): got[i] for i, j in expected.items()}
    table = persona_table(ratings, splits.scenes_by_id(), target)
    ids = sorted(people)
    rng = np.random.default_rng(0)
    draws = [rng.choice(ids, len(ids)) for _ in range(n_boot)]
    boot = {a: np.array([mean_gain(table[a], target, d)[0] for d in draws]) for a in ARMS}
    gain = {a: mean_gain(table[a], target, ids) for a in ARMS}
    ci = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]
    pairs = [(a, "base") for a in ARMS if a != "base"] + [("L20_x2", "L20_swap")]
    diff = {f"{a} - {b}": (gain[a][0] - gain[b][0], *ci(boot[a] - boot[b])) for a, b in pairs}
    paragraphs = P.load_paragraphs()
    traits = {p: P.traits(prof, paragraphs) for p, prof in people.items()}
    out = {"arms": {}, "diff": diff}
    for a in ARMS:
        mine = [(j, texts[i]) for i, j in expected.items() if j["arm"] == a]
        err = [abs(table[a][d][p] - target[p][d]) for d in P.DOMAINS for p in table[a][d]]
        bias = {b: {d: float(np.mean([table[a][d][p] - target[p][d] for p in table[a][d]
                                      if (target[p][d] < 35 if b == "low" else target[p][d] > 65)])) for d in P.DOMAINS}
                for b in ("low", "high")}
        partner_gain = None
        if a == "L20_swap":
            moved = {d: {p: v for p, v in table[a][d].items() if target[index["partner"][p]][d] is not None}
                     for d in P.DOMAINS}
            other = {p: target[index["partner"][p]] for p in ids}
            partner_gain = {"swap arm": mean_gain(moved, other, ids)[0],
                            "base arm": mean_gain({d: {p: table["base"][d][p] for p in moved[d]} for d in P.DOMAINS},
                                                  other, ids)[0]}
        out["arms"][a] = {
            "gain": gain[a][0], "ci": ci(boot[a]), "gain_by_trait": dict(zip(P.DOMAINS, gain[a][1])),
            "mae": float(np.mean(err)), "bias": bias, "gain_on_partner_target": partner_gain,
            "broken": float(np.mean([broken(t) for _, t in mine])),
            "words": float(np.mean([len(t.split()) for _, t in mine])),
            "trait_words": float(np.mean([bool(lint.BANNED_RE.search(t)) for _, t in mine])),
            "copied_4gram": float(np.mean([bool(P.shared_ngrams(t, traits[j["profile"]], 4)) for j, t in mine]))}
    out["verdict"] = verdict(diff, {a: v["broken"] for a, v in out["arms"].items()})
    (OUT / "report.json").write_text(json.dumps(out, indent=1) + "\n")
    L = [f"Steering along the persona part of the state (STEER.md). Probe-val, {len(ids)} personas, {len(rows)} prompts "
         f"per arm, Qwen reply judge. COMPLETE.", f"VERDICT: {out['verdict']}", "",
         "arm        gain [95% CI]          O     C     E     A     N    MAE  broken words trait-words copied"]
    for a, v in out["arms"].items():
        g = v["gain_by_trait"]
        L.append(f"{a:9s} {v['gain']:+.3f} [{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}] " + " ".join(f"{g[d]:+.2f}" for d in P.DOMAINS)
                 + f"  {v['mae']:5.1f}  {v['broken']:.3f} {v['words']:5.1f} {v['trait_words']:.3f} {v['copied_4gram']:.3f}")
    L += ["", "difference in gain, paired bootstrap over personas:"]
    L += [f"  {k:22s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for k, v in diff.items()]
    L += ["", f"gain on the partner's target: {out['arms']['L20_swap']['gain_on_partner_target']}", "",
          "bias (acted - target), targets below 35 / above 65:"]
    L += [f"  {a:9s} " + "  ".join(f"{d} {v['bias']['low'][d]:+.0f}/{v['bias']['high'][d]:+.0f}" for d in P.DOMAINS)
          for a, v in out["arms"].items()]
    (OUT / "report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["prepare", "gen", "judge", "report"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    import run as _run
    _run.set_cache_env()
    {"prepare": prepare, "gen": lambda: gen(args.shard, args.batch), "judge": judge, "report": report}[args.phase]()
