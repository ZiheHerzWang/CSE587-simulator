"""Tests for grpo.py (online GRPO), awr.py (advantage-weighted SFT) and bon.py --amplify (amplified-text generation),
on CPU: a tiny randomly initialized Olmo3ForCausalLM with OLMo 3's real tokenizer and chat template (test_smoke.py's),
and fake judges. Nothing loads the 7B weights or a judge model.

Run: python3 train/test_grpo.py   (re-executes itself with the training env's Python; a few minutes on a login node)
Covers: reward and advantage math (through TRL's own advantage code), the penalties and the unparsable-judge fallback,
the guards (held-out text, evaluation scenes, stale scenes, targets, start model), prompt rendering equal to
calib.chats and TRL's tokenization of it, checkpoint resume and merge for GRPO (also from a fine-tuned start) and AWR,
and the amplified cells, prompts and selection.
"""
import argparse
import copy
import json
import os
import shutil
import statistics as st
import tempfile
import time
from pathlib import Path

import common

common.use_env(common.TRAIN_ENV)
common.runtime_env()
os.environ.setdefault("OMP_NUM_THREADS", "4")
import subprocess  # noqa: E402
import sys  # noqa: E402

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import awr as A  # noqa: E402
import bon  # noqa: E402
import calib  # noqa: E402
import grpo as G  # noqa: E402
import prompts as P  # noqa: E402
import test_smoke as TS  # noqa: E402  (tiny_model, run)

SEL = G.SEL
CELLS = common.load_cells()
PROFILES = json.loads((common.HERE / "profiles_train.json").read_text())
PLACEHOLDER = json.loads(common.PLACEHOLDER.read_text())  # six scenes, ids x01..x06, not evaluation scenes
PARAGRAPHS = P.load_paragraphs()
W = {"word": 25.0, "copy": 50.0, "label": 50.0, "short": 50.0}


def ratings(**vals):
    return "\n".join(f"{d}: {vals.get(d, 50)}" for d in P.DOMAINS)


def expect_exit(fn, text):
    try:
        fn()
    except SystemExit as e:
        assert text in str(e), (text, str(e))
        return
    raise AssertionError(f"no SystemExit ({text})")


# ---------- reward, penalties, fallback

def test_reward_math_and_penalties():
    rating, err = G.judge_score(ratings(C=80, A=20), ["C"], {"C": 30.0, "A": 60.0})
    assert rating == {"C": 80} and err == 50
    rating, err = G.judge_score(ratings(N=40, A=70), ["N", "A"], {"N": 80.0, "A": 60.0})
    assert rating == {"N": 40, "A": 70} and err == (40 + 10) / 2
    assert G.judge_score("I cannot rate this.", ["C"], {"C": 30.0}) == (None, None)
    trait = P.traits(PROFILES[0], PARAGRAPHS)
    clean = "I walk over, pick up the book about zippers, and flip to the first page while the printer starts up."
    pen = G.penalties(clean, trait)
    assert not any(pen[k] for k in G.PENALTIES)
    assert G.reward_value(12.5, pen, W) == -12.5
    # a trait word in any of its forms (BANNED_RE: -ly, -ness, -s), and a reply that is too short
    for reply, fired in [("I quietly nod and keep walking past the display without stopping.", {"word"}),
                         ("I thank the librarian politely, then take two of the books home.", {"word"}),
                         ("I nod.", {"short"}),
                         ("My agreeableness shows: I let them have the last copy of it.", {"label"}),
                         ("I take one.\nC: 10\nThen I leave the library with it under my arm.", {"label"}),
                         ("I take a book. " + " ".join(trait.split()[:12]), {"copy"})]:
        pen = G.penalties(reply, trait)
        assert {k for k in G.PENALTIES if pen[k]} == fired, (reply, pen)
        assert G.reward_value(20.0, pen, W) == -20.0 - sum(W[k] for k in fired)
    assert G.penalties("I quietly nod.", trait)["words"] == ["quietly"]
    # the copy check is prompts.shared_ngrams on word 4-grams of the persona's trait text
    four = " ".join(trait.split()[3:7])
    assert G.penalties(f"I say {four} out loud and smile at the clerk.", trait)["copy"] == bool(
        P.shared_ngrams(f"I say {four} out loud", trait, 4))
    # an unparsable judge reply: no signal by default (None), or the worst MAE plus the penalties
    pen = G.penalties("I quietly nod and keep walking past the display without stopping.", trait)
    assert G.reward_value(None, pen, W) is None and G.reward_value(None, pen, W, "worst") == -100 - 25


def fidelity(judge, profiles, scenes, rollouts=None):
    return G.Fidelity(judge, profiles, scenes, CELLS, PARAGRAPHS, W, "skip", rollouts, "test/hf", rank=1)


def test_fidelity_rewards_logs_and_rollouts():
    p1, p2 = PROFILES[0], PROFILES[1]
    scenes = [s for s in PLACEHOLDER if s["id"] in ("x01", "x06")]  # aims C and "E A"
    replies = ["I put the form in my bag and walk straight to the printer, then back out to the bus stop.",
               "I take three books, sit down on the floor by the display and start reading the one about forks.",
               "I quietly take one book and leave without a word to anyone at the desk.",
               "",  # an empty reply: the fake judge gives no answer, and it is short
               "I wave the whole group over and ask the librarian loudly which of these she would pick for us.",
               "I shrug and keep printing.  Nobody needs to hear from me about the books, I think, so I just wait.",
               "I ask the woman next to me if she wants one, and hand her the one she points at with a smile.",
               "I grab one and leave."]
    judged = {r: ratings(C=(10 * i) % 101, E=(7 * i + 30) % 101, A=(13 * i) % 101) for i, r in enumerate(replies)}
    judged[""] = "No response."
    got = []
    judge = lambda pairs: [got.append(p) or judged[p[1]] for p in pairs]
    with tempfile.TemporaryDirectory() as tmp:
        roll = Path(tmp) / "samples.1of2.jsonl"
        f = fidelity(judge, [p1, p2], scenes, roll)
        logs = {}
        log = lambda k, v: logs.setdefault(k, []).append(v)
        ids = [f"{p1['id']}/x01"] * 4 + [f"{p2['id']}/x06"] * 4
        state = argparse.Namespace(global_step=6)
        r = f(prompts=["p"] * 8, completions=[" " + x + " " for x in replies], profile=[p1["id"]] * 4 + [p2["id"]] * 4,
              scene=["x01"] * 4 + ["x06"] * 4, prompt_id=ids, trainer_state=state, log_metric=log)
        assert [p[0] for p in got] == [scenes[0]["text"]] * 4 + [scenes[1]["text"]] * 4  # the scene, stripped reply
        assert [p[1] for p in got] == replies
        t1, t2 = G.targets_of(p1, CELLS), G.targets_of(p2, CELLS)
        for i, (reply, rew) in enumerate(zip(replies, r)):
            tg, aim = (t1, ["C"]) if i < 4 else (t2, ["E", "A"])
            if reply == "":
                assert rew is None
                continue
            v = P.parse_judge(judged[reply])
            err = sum(abs(v[d] - tg[d]) for d in aim) / len(aim)
            pen = G.penalties(reply, P.traits(p1 if i < 4 else p2, PARAGRAPHS))
            assert abs(rew - (-err - sum(W[k] for k in G.PENALTIES if pen[k]))) < 1e-9, (i, rew, err)
        assert logs["penalty/judge_unparsable"] == [0, 0, 0, 1, 0, 0, 0, 0]
        assert logs["penalty/word"][2] == 1 and logs["penalty/short"][3] == 1 and logs["penalty/short"][7] == 1
        assert len(logs["fidelity/mae"]) == 7 and len(logs["fidelity/group_spread"]) == 2
        # pull: rating - target per aimed domain and per band of the target
        c_band = f"pull/C_{G.band(t1['C'])}"
        assert logs["pull/C"] == logs[c_band] == [P.parse_judge(judged[x])["C"] - t1["C"] for x in replies[:3]]
        assert len(logs["pull/E"]) == len(logs["pull/A"]) == 4
        # rollouts in bon.py's sample format, with the rating, the reward and the penalties
        recs = [json.loads(line) for line in roll.open()]
        assert len(recs) == 8 and len({x["id"] for x in recs}) == 8
        assert [x["sample"] for x in recs] == [0, 1, 2, 3] * 2 and {x["step"] for x in recs} == {7}
        assert recs[2]["penalties"] == ["word"] and recs[3]["rating"] is None and recs[3]["judge_output"]
        assert recs[0]["id"].startswith(f"{p1['id']}/x01/g7.") and not recs[0]["eval"]
        run = Path(tmp)
        common.write_json(run / "scenes.json", scenes)
        samples = bon.valid_samples(run)
        assert len(samples) == 7  # the empty reply is not a valid sample
        jj = bon.judge_jobs(samples, scenes, "gemma")
        assert jj[0]["prompt"] == P.reply_judge_prompt(scenes[0]["text"], replies[0])


# ---------- guards

def guard_args(**kw):
    return argparse.Namespace(**{"profiles": "train/profiles_train.json", "scenes": None, "limit": None,
                                 "dry_run": False, **kw})


def test_guards_held_out_text_evaluation_scenes_stale_scenes_targets_and_start_model():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        prof, scn = tmp / "p.json", tmp / "s.json"
        common.write_json(prof, PROFILES[:3])
        common.write_json(scn, PLACEHOLDER)
        # fine: frozen on the first start, read back on the resume
        args = guard_args(profiles=str(prof), scenes=str(scn))
        profiles, scenes, dropped = G.prompt_set(args, tmp / "w1", CELLS)
        assert len(profiles) == 3 and len(scenes) == 6 and not dropped and (tmp / "w1" / "scenes.json").exists()
        assert G.prompt_set(args, tmp / "w1", CELLS)[:2] == (profiles, scenes)
        # 1. a held-out text version (B) in a profile
        bad = copy.deepcopy(PROFILES[:2])
        bad[1]["cells"]["E"] = ["M", "B"]
        bad[1]["targets"]["E"] = CELLS[("E", "M", "B")]["target"]
        common.write_json(prof, bad)
        expect_exit(lambda: G.prompt_set(guard_args(profiles=str(prof), scenes=str(scn)), tmp / "w2", CELLS),
                    "held out of training")
        # a profile whose target disagrees with targets.json
        bad = copy.deepcopy(PROFILES[:2])
        bad[0]["targets"]["C"] += 5
        common.write_json(prof, bad)
        expect_exit(lambda: G.prompt_set(guard_args(profiles=str(prof), scenes=str(scn)), tmp / "w3", CELLS),
                    "differs from targets.json")
        common.write_json(prof, PROFILES[:2])
        # 2. an evaluation scene's text under a training id
        common.write_json(scn, PLACEHOLDER + [{"id": "z1", "aim": "C", "text": P.load_scenes()[3]["text"]}])
        expect_exit(lambda: G.prompt_set(guard_args(profiles=str(prof), scenes=str(scn)), tmp / "w4", CELLS),
                    "repeat an evaluation scene")
        # 3. stale: a frozen copy of a pool scene with other text is dropped at the first start ...
        pool = json.loads(common.SCENES_TRAIN.read_text())
        old = [{**pool[0], "text": pool[0]["text"] + " (old wording)"}, pool[1]]
        common.write_json(scn, old)
        profiles, scenes, dropped = G.prompt_set(guard_args(profiles=str(prof), scenes=str(scn)), tmp / "w5", CELLS)
        assert dropped == {pool[0]["id"]} and [s["id"] for s in scenes] == [pool[1]["id"]]
        # ... and a resume whose frozen copy has turned stale is refused
        common.write_json(tmp / "w5" / "scenes.json", old)
        expect_exit(lambda: G.prompt_set(guard_args(profiles=str(prof), scenes=str(scn)), tmp / "w5", CELLS),
                    "start a new --tag")
        # the start model must be OLMo 3 with OLMo's chat template
        fake = tmp / "fake-base"
        fake.mkdir()
        (fake / "config.json").write_text(json.dumps({"model_type": "olmo3"}))
        (fake / "chat_template.jinja").write_text("{{ messages }}")
        expect_exit(lambda: G.check_base(fake), "another chat template")
        (fake / "config.json").write_text(json.dumps({"model_type": "llama"}))
        expect_exit(lambda: G.check_base(fake), "not an OLMo 3 model")
        assert G.resolve_base("olmo3") == Path(calib.MODELS["olmo3"])
        assert G.resolve_base(str(fake)) == fake
    # the held-out personas: sft.held_out's, never in training rows
    rows = G.prompt_rows(PROFILES[:60], PLACEHOLDER, PARAGRAPHS, lambda p: p)
    train, ev, held = G.split_rows(rows, 0.05, 32, 0)
    assert held and not {r["profile"] for r in train} & set(held) and {r["profile"] for r in ev} <= set(held)
    assert len(ev) == min(32, sum(r["profile"] in held for r in rows)) and len(train) + sum(
        r["profile"] in held for r in rows) == len(rows)


# ---------- rendering

def test_prompts_render_as_calib_chats_and_trl_tokenizes_them_the_same():
    tok = AutoTokenizer.from_pretrained(calib.MODELS["olmo3"])
    rows = G.prompt_rows(PROFILES[:3], PLACEHOLDER, PARAGRAPHS, lambda p: common.render(tok, p))
    assert len(rows) == 18
    for r in rows:
        p = next(x for x in PROFILES if x["id"] == r["profile"])
        s = next(x for x in PLACEHOLDER if x["id"] == r["scene"])
        raw = P.scene_prompt(P.persona(p, PARAGRAPHS), s["text"])
        assert r["prompt"] == calib.chats(tok, [{"prompt": raw}], calib.SYSTEM["olmo3"])[0]
        assert r["prompt"].startswith("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n")
        # TRL tokenizes a plain-text prompt as processing_class(text=[...]): the same ids as the inference prompt
        assert tok(text=[r["prompt"]])["input_ids"][0] == tok(r["prompt"], add_special_tokens=False)["input_ids"]
        assert r["prompt_id"] == f"{p['id']}/{s['id']}"
    # the judge prompt is rendered with Qwen's template as calib.chats renders it for bon.py judge
    qtok = AutoTokenizer.from_pretrained(calib.MODELS["qwen"])
    seen = {}

    class Capture(G.ServerJudge):
        def _request(self, path, body=None):
            seen["body"] = body
            return {"choices": [{"index": i, "text": f"out{i}"} for i in reversed(range(len(body["prompt"])))]}

    out = Capture("http://x", qtok)([("scene a", "reply a"), ("scene b", "reply b")])
    assert out == ["out0", "out1"]
    body = seen["body"]
    assert body["prompt"][1] == calib.chats(qtok, [{"prompt": P.reply_judge_prompt("scene b", "reply b")}], None)[0]
    assert body["temperature"] == 0 and body["max_tokens"] == 40 and body["model"] == "qwen"


# ---------- advantages through TRL's own code

def test_advantages_are_group_centered_over_the_batch_sd_and_none_is_left_out():
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    import sft as S
    tmp = Path(tempfile.mkdtemp(prefix="pf_grpo_adv_"))
    try:
        base = tmp / "tiny"
        tok = TS.tiny_model(base)
        profiles, scenes = PROFILES[:2], [s for s in PLACEHOLDER if s["id"] in ("x01", "x03")]
        rows = G.prompt_rows(profiles, scenes, PARAGRAPHS, lambda p: common.render(tok, p))[:2]
        # a judge that rates the aimed domain about `error` points off the target; None: an unparsable reply
        targets = {r["prompt_id"]: G.targets_of(next(p for p in profiles if p["id"] == r["profile"]), CELLS)
                   for r in rows}
        aims = {r["prompt_id"]: common.aim(next(s for s in scenes if s["id"] == r["scene"])) for r in rows}
        queue = []

        def exact(pairs):
            out = []
            for _ in pairs:
                pid, e = queue.pop(0)
                if e is None:
                    out.append("unparsable")
                    continue
                t = targets[pid]
                vals = {d: round(t[d] + e) if t[d] + e <= 100 else round(t[d] - e) for d in aims[pid]}
                out.append(ratings(**vals))
            return out

        f = G.Fidelity(exact, profiles, scenes, CELLS, PARAGRAPHS, {k: 0.0 for k in W})
        args = argparse.Namespace(r=4, alpha=8, dropout=0.0)
        config = GRPOConfig(output_dir=str(tmp / "out"), per_device_train_batch_size=4, gradient_accumulation_steps=2,
                            num_generations=4, max_completion_length=6, temperature=0.7, top_p=0.8, top_k=20, beta=0.04,
                            scale_rewards="batch", use_cpu=True, bf16=False, report_to="none",
                            remove_unused_columns=False, max_steps=1, logging_steps=1, disable_dropout=True)
        trainer = GRPOTrainer(model=S.load_model(base, True), reward_funcs=[f], args=config,
                              train_dataset=Dataset.from_list(rows), processing_class=tok, peft_config=S.lora(args))
        f.trainer = trainer
        trainer.model.train()
        batch = [rows[0]] * 4 + [rows[1]] * 4
        queue[:] = [(rows[0]["prompt_id"], e) for e in (10, 20, 30, 40)] + [(rows[1]["prompt_id"], e)
                                                                           for e in (None, 5, 5, 35)]
        out = trainer._generate_and_score_completions(batch)
        rewards = [x["reward"] for x in f.last]
        assert rewards[4] is None and all(abs(r + e) <= 0.5 for r, e in zip(rewards, (10, 20, 30, 40, 0, 5, 5, 35))
                                          if r is not None), rewards  # ratings are whole numbers
        valid = [r for r in rewards if r is not None]
        sd = st.stdev(valid)  # batch SD (Bessel), over the scorable completions
        g1, g2 = st.mean(rewards[:4]), st.mean(rewards[5:])
        want = [(r - g1) / (sd + 1e-4) for r in rewards[:4]] + [0.0] + [(r - g2) / (sd + 1e-4) for r in rewards[5:]]
        adv = out["advantages"].tolist()
        assert all(abs(a - b) < 1e-4 for a, b in zip(adv, want)), (adv, want)
        assert "ref_per_token_logps" in out  # beta > 0: the KL reference is the start model (adapter off)
        print(f"  advantages {[round(a, 3) for a in adv]} = (reward - group mean) / batch SD {sd:.2f}; "
              "the unparsable reply gets 0 and stays out of its group's mean")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------- AWR

def test_awr_advantages_weights_and_weighted_loss():
    adv, sd = A.advantages({"a": [-10.0, -20.0, -30.0], "b": [-5.0, -5.0]})
    allr = [-10, -20, -30, -5, -5]
    assert abs(sd - st.stdev(allr)) < 1e-9
    assert [round(x * (sd + 1e-4), 6) for x in adv["a"]] == [10.0, 0.0, -10.0] and adv["b"] == [0.0, 0.0]
    w = A.weights([2.0, 1.0, -3.0, 0.0, 0.5], cap=5)
    assert len(w) == 3 and abs(st.mean(w) - 1) < 1e-9 and w[0] / w[1] == 2
    w = A.weights([100.0, 1.0, 1.0], cap=2)  # capped at 2 times the mean positive advantage, then renormalized
    assert abs(st.mean(w) - 1) < 1e-9 and w[1] == w[2] and w[0] / w[1] == 2 / (1 / (102 / 3))
    assert A.weights([-1.0, 0.0], 5) == []
    # the weighted loss: with weights 1 it is the model's own causal LM loss (sft.py's); else weight x token NLL
    tmp = Path(tempfile.mkdtemp(prefix="pf_awr_loss_"))
    try:
        tok = TS.tiny_model(tmp / "tiny")
        model = AutoModelForCausalLM.from_pretrained(tmp / "tiny")
        items = [{"prompt": P.scene_prompt("You are a test.", s["text"]), "reply": TS.REPLIES[i], "weight": 1.0}
                 for i, s in enumerate(PLACEHOLDER[:3])]
        rows, _ = A.tokenize(items, tok, 4096)
        batch = A.Collator(tok.pad_token_id)(rows)
        with torch.no_grad():
            out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"])
            same = A.weighted_nll(out.logits, batch["labels"], torch.ones(3))
            assert torch.allclose(same, out.loss, atol=1e-5), (same, out.loss)
            w = torch.tensor([2.0, 0.0, 0.5])
            per = []
            for i in range(3):
                lab = batch["labels"][i, 1:]
                nll = torch.nn.functional.cross_entropy(out.logits[i, :-1].float(), lab, ignore_index=-100,
                                                        reduction="sum")
                per.append(nll)
            n = (batch["labels"][:, 1:] != -100).sum()
            want = (2 * per[0] + 0.5 * per[2]) / n
            assert torch.allclose(A.weighted_nll(out.logits, batch["labels"], w), want, atol=1e-5)
            assert torch.allclose(A.weighted_nll(out.logits, batch["labels"], w, n_items=2 * n), want / 2, atol=1e-6)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def judged_run(run, profiles, scenes, samples, offsets, amplify=0):
    """A best-of-n run on disk: frozen profiles/scenes, samples through calib.run, both judges' replies with each
    sample's error set by offsets[(scene, k)] = (qwen, gemma) points away from the target, toward the middle."""
    bon.freeze(run, "profiles.json", profiles)
    bon.freeze(run, "scenes.json", scenes)
    jobs = bon.gen_jobs(profiles, PARAGRAPHS, scenes, samples, amplify=amplify, cells=CELLS)
    calib.run(jobs, [], TS_fake(lambda j: f"I look up and reply to sample {j['id']} with a short, plain sentence."),
              64, calib.SAMPLING, run / "samples.jsonl", {}, "olmo3/vllm")
    by_id = {p["id"]: p for p in profiles}
    for i, jn in enumerate(common.JUDGES):
        def reply(j, i=i):
            t = by_id[j["profile"]]["targets"]
            dom = common.aim(next(s for s in scenes if s["id"] == j["scene"]))
            off = offsets[(j["scene"], j["sample"])][i]
            return ratings(**{d: round(t[d] + (off if t[d] < 50 else -off)) for d in dom})
        calib.run(bon.judge_jobs(bon.valid_samples(run), scenes, jn), [], TS_fake(reply), 64, calib.GREEDY,
                  run / f"reply_{jn}.jsonl", {}, f"{jn}/vllm")
    return jobs


def TS_fake(reply):
    def generate(part, sampling):
        texts = [reply(j) for j in part]
        return texts, sum(len(t.split()) for t in texts), "fake"
    return generate


def test_awr_data_from_a_judged_run():
    profiles = PROFILES[:2]
    scenes = [s for s in PLACEHOLDER if s["id"] in ("x01", "x03")]
    offsets = {("x01", 0): (40, 40), ("x01", 1): (20, 20), ("x01", 2): (0, 10), ("x01", 3): (30, 30),
               ("x03", 0): (10, 10), ("x03", 1): (10, 10), ("x03", 2): (10, 10), ("x03", 3): (10, 10)}
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp)
        judged_run(run, profiles, scenes, 4, offsets)
        rows, lines = A.build(run)
        # x03: all four samples equal, no advantage, no rows; x01: errors about 40 20 5 30, two above the average
        assert {r["scene"] for r in rows} == {"x01"} and sorted({r["sample"] for r in rows}) == [1, 2]
        assert abs(st.mean(r["weight"] for r in rows) - 1) < 1e-9 and len(rows) == 4
        _, _, items, _, _ = SEL.load(run)
        for p in profiles:  # the errors select.score gives (two-judge mean rating, aimed domains)
            e = {s["k"]: s["error"] for s in SEL.score(items[(p["id"], "x01")], p["targets"], ["C"])}
            m = st.mean(e.values())
            w = {r["sample"]: r for r in rows if r["profile"] == p["id"]}
            assert abs(w[2]["weight"] / w[1]["weight"] - (m - e[2]) / (m - e[1])) < 1e-3
            for k, r in w.items():
                assert abs(r["error"] - e[k]) < 0.01 and abs(r["reward"] + e[k]) < 0.01
                assert r["prompt"] == P.scene_prompt(P.persona(p, PARAGRAPHS), scenes[0]["text"])
        assert any("no update" in line for line in lines)


# ---------- amplified generation

def test_amplified_cells_prompts_and_selection():
    amp = lambda d, c, k=2: bon.amplify_cell(d, c, k, CELLS)
    assert amp("C", ["L2", "A"]) == ["L4", "A"] and amp("C", ["L1", "C"]) == ["L3", "C"]
    assert amp("O", ["M-", "A"]) == ["L2", "A"] and amp("O", ["M+", "A"]) == ["H2", "A"]
    assert amp("N", ["M", "A"]) == ["M", "A"] and amp("E", ["H3", "C"]) == ["H4", "C"]
    assert amp("A", ["H4", "A"]) == ["H4", "A"] and amp("C", ["L3", "A"], 5) == ["L4", "A"]
    # the version falls back to the far step's training version when it lacks the given one (never a held-out one)
    cells = {("C", "L4", "A"): {"split": "train"}, ("C", "L4", "C"): {"split": "heldout"},
             ("C", "L2", "C"): {"split": "train"}}
    assert bon.amplify_cell("C", ["L2", "C"], 2, cells) == ["L4", "A"]
    # every training profile, amplified, uses training text only
    for k in (1, 2, 3, 10):
        assert not common.heldout_uses([bon.amplified(p, k, CELLS) for p in PROFILES], CELLS)
    p = PROFILES[0]
    jobs = bon.gen_jobs([p], PARAGRAPHS, PLACEHOLDER[:1], 2, amplify=2, cells=CELLS)
    gen = bon.amplified(p, 2, CELLS)
    assert jobs[0]["prompt"] == P.scene_prompt(P.persona(gen, PARAGRAPHS), PLACEHOLDER[0]["text"])
    assert jobs[0]["train_prompt"] == P.scene_prompt(P.persona(p, PARAGRAPHS), PLACEHOLDER[0]["text"])
    assert jobs[0]["cells"] == p["cells"] and jobs[0]["gen_cells"] == gen["cells"] and jobs[0]["amplify"] == 2
    assert jobs[0]["prompt"] != jobs[0]["train_prompt"] or all(c[0] == "M" for c in p["cells"].values())
    assert "train_prompt" not in bon.gen_jobs([p], PARAGRAPHS, PLACEHOLDER[:1], 1)[0]  # plain runs unchanged
    # selection trains on the plain prompt with the plain cell's target
    profiles = PROFILES[:2]
    scenes = [s for s in PLACEHOLDER if s["id"] == "x01"]
    offsets = {("x01", k): (o, o) for k, o in enumerate((40, 20, 0, 30))}
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp)
        judged_run(run, profiles, scenes, 4, offsets, amplify=2)
        recs = [json.loads(line) for line in (run / "samples.jsonl").open()]
        assert all(r["gen_cells"] == bon.amplified(next(x for x in profiles if x["id"] == r["profile"]), 2,
                                                    CELLS)["cells"] and r["amplify"] == 2 for r in recs)
        _, sft_rows, dpo_rows, _ = SEL.select(run, margin=15, tol=10)
        assert len(sft_rows) == 2 and len(dpo_rows) == 2
        for x in sft_rows + dpo_rows:
            q = next(y for y in profiles if y["id"] == x["profile"])
            assert x["prompt"] == P.scene_prompt(P.persona(q, PARAGRAPHS), scenes[0]["text"])  # the plain text
            assert x["targets"] == {"C": q["targets"]["C"]}
        rows, _ = A.build(run)  # AWR uses the plain prompt too
        assert rows and all(r["prompt"] == next(x["prompt"] for x in sft_rows if x["profile"] == r["profile"])
                            for r in rows)
    out = subprocess.run([sys.executable, str(common.HERE / "bon.py"), "gen", "--run", "train/results/none",
                          "--limit", "1", "--amplify", "2", "--dry-run"], capture_output=True, text=True,
                         cwd=common.PILOT)
    assert out.returncode == 0 and "generated with" in out.stdout and "trained on" in out.stdout, out.stderr[-2000:]


# ---------- training runs: resume, merge, start model

def test_awr_then_grpo_from_it_resume_and_merge():
    tmp = Path(tempfile.mkdtemp(prefix="pf_grpo_smoke_"))
    try:
        base = tmp / "tiny-olmo3"
        tok = TS.tiny_model(base)
        profiles = PROFILES[:6]
        prof = tmp / "profiles.json"
        common.write_json(prof, profiles)
        # AWR on made-up weighted samples: stop after one step at a past deadline, then resume, finish and merge
        items = [{**x, "weight": [0.5, 1.0, 1.5, 2.0][i % 4]} for i, x in enumerate(TS.items(profiles, PLACEHOLDER))]
        TS.write_jsonl(tmp / "awr.jsonl", items)
        aargs = ["--data", tmp / "awr.jsonl", "--tag", "smoke", "--base", base, "--out-root", tmp, "--cpu",
                 "--max-steps", 3, "--batch-size", 4, "--micro-batch", 2, "--eval-frac", 0.34, "--eval-every", 0.34]
        log = TS.run("awr.py", "train", *aargs, "--deadline", time.time())
        aout = tmp / "olmo3-7b-pf-awr-smoke"
        assert "stopped at step 1 of 3" in log and json.loads((aout / "train" / "status.json").read_text())[
            "state"] == "training"
        TS.run("awr.py", "train", *aargs)
        st_ = json.loads((aout / "train" / "status.json").read_text())
        assert st_["state"] == "merged" and st_["metrics"]["steps"] == 3 and "eval_loss" in st_["metrics"], st_
        prov = json.loads((aout / "pf_train.json").read_text())
        assert prov["stage"] == "awr" and prov["base"] == str(base)
        print(f"  awr: train loss {st_['metrics']['train_loss']:.3f}, eval loss {st_['metrics']['eval_loss']:.3f}")

        # GRPO from the AWR model (fine-tuned start): stop at step 1, resume to 3 with an eval at step 2, merge
        gargs = ["--tag", "smoke", "--base", aout, "--out-root", tmp, "--profiles", prof, "--scenes",
                 common.PLACEHOLDER, "--cpu", "--judge-url", "fake", "--num-generations", 4, "--prompts-per-step", 2,
                 "--micro-batch", 4, "--max-new", 12, "--max-steps", 3, "--save-every", 1, "--eval-every", 2,
                 "--eval-prompts", 2, "--eval-generations", 2, "--lr", 1e-3]
        gout = tmp / "olmo3-7b-pf-grpo-smoke"
        log = TS.run("grpo.py", "train", *gargs, "--deadline", time.time())
        status = json.loads((gout / "train" / "status.json").read_text())
        assert "stopped at step 1 of 3" in log and status["state"] == "training" and status["step"] == 1, log[-2000:]
        assert (gout / "train" / "checkpoint-1").exists()
        # a resume with other settings is refused
        out = subprocess.run([sys.executable, str(common.HERE / "grpo.py"), "train", *map(str, gargs), "--beta", "0.1"],
                             capture_output=True, text=True, cwd=common.PILOT)
        assert out.returncode != 0 and "other settings" in out.stderr + out.stdout, out.stderr[-1500:]
        log = TS.run("grpo.py", "train", *gargs)
        status = json.loads((gout / "train" / "status.json").read_text())
        assert status["state"] == "merged" and status["metrics"]["steps"] == 3, status
        metrics = [json.loads(line) for line in (gout / "train" / "metrics.jsonl").open()]
        train_steps = [m["step"] for m in metrics if "reward" in m]
        assert train_steps == [1, 2, 3], train_steps  # step 1 from the first job, 2 and 3 after the resume
        m = next(x for x in metrics if x["step"] == 2 and "reward" in x)
        for k in ("kl", "fidelity/mae", "penalty/word", "penalty/judge_unparsable", "judge/seconds", "entropy"):
            assert k in m, (k, sorted(m))
        assert any(k.startswith("pull/") and "_" in k[5:] for k in m)
        assert any("eval_reward" in x for x in metrics)  # the held-out-persona eval at step 2
        rolls = [json.loads(line) for line in (gout / "train" / "samples.0of1.jsonl").open()]
        assert {r["step"] for r in rolls if not r["eval"]} == {1, 2, 3} and len({r["id"] for r in rolls}) == len(rolls)
        assert sum(not r["eval"] for r in rolls) == 3 * 2 * 4 and any(r["eval"] for r in rolls)
        split = json.loads((gout / "train" / "split.json").read_text())
        assert not {r["profile"] for r in rolls if not r["eval"]} & set(split["eval_profiles"])
        assert "[grpo] step 3:" in log and "[grpo eval] step 2:" in log
        prov = json.loads((gout / "pf_train.json").read_text())
        assert prov["stage"] == "grpo" and prov["base"] == str(aout) and prov["start"]["pf_train"]["stage"] == "awr"
        merged, before = TS.weights(gout), TS.weights(aout)
        changed = [k for k in merged if not torch.equal(merged[k], before[k])]
        assert set(merged) == set(before) and changed and all(any(t in k for t in ("q_proj", "k_proj", "v_proj",
                                                                                       "o_proj", "gate_proj", "up_proj",
                                                                                       "down_proj")) for k in changed)
        for name in common.COPIED:
            if (aout / name).exists():
                assert (gout / name).read_bytes() == (aout / name).read_bytes(), name
        assert "nothing to do" in TS.run("grpo.py", "train", *gargs)
        # the audit reads the rollouts (Qwen only until a held-out judge has rated them)
        audit = subprocess.run([sys.executable, str(common.HERE / "grpo.py"), "audit", "--work", gout / "train"],
                               capture_output=True, text=True, cwd=common.PILOT)
        assert audit.returncode == 0 and "no held-out judge yet" in audit.stdout, audit.stderr[-1500:]
        print(f"  grpo: {len(changed)} tensors changed by the merge; metrics per step: "
              f"{', '.join(f'{k} {m[k]:.3g}' for k in ('reward', 'fidelity/mae', 'kl') if m.get(k) is not None)}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"ok {name} ({time.time() - t0:.0f} s)", flush=True)
