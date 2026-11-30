"""Tests for the calibration pilot; no model or GPU. Run with pytest, or call each test_* function."""
from collections import Counter

import calib
import lint
import prompts as P

PROFILES = P.load_json("profiles.json")
PARAGRAPHS = P.load_paragraphs()
SCENES = P.load_scenes()
INSTS = {name: P.load_instrument(name) for name in ("bfi2", "ipip50")}


def test_profiles_balance_cells_shells_and_preamble_pairs():
    main = [p for p in PROFILES if p["id"].startswith("P")]
    assert len(main) == 320 and len(PROFILES) == 352
    for d in P.DOMAINS:
        cells = Counter(tuple(p["cells"][d]) if p["cells"][d] else None for p in main if not p["preamble"])
        assert cells[None] == 16 and all(cells[(s, v)] == 8 for s in P.STEPS for v in "AB"), d
    assert set(Counter(p["shell"] for p in main).values()) == {80}
    by_id = {p["id"]: p for p in PROFILES}
    for p in main:
        twin = by_id[p["id"][:-1] + ("n" if p["preamble"] else "p")]
        assert twin["cells"] == p["cells"] and twin["order"] == p["order"] and twin["preamble"] != p["preamble"]


def test_steps_compose_nested_parts_and_mid():
    doc = PARAGRAPHS["E"]
    assert P.trait_text("E", ["L3", "B"], PARAGRAPHS) == " ".join(doc["low"]["B"][:3])
    assert P.trait_text("E", ["H1", "A"], PARAGRAPHS) == doc["high"]["A"][0]
    assert P.trait_text("E", ["M", "A"], PARAGRAPHS) == doc["mid"]["A"]


def test_stage3_text_adds_lean_steps_and_versions_without_replacing_frozen_text():
    import json
    import tempfile
    from pathlib import Path

    import make_profiles_s3
    add = {"lean": {"low": {"A": "lo A", "B": "lo B"}, "high": {"A": "hi A", "B": "hi B"}},
           "high": {"C": ["c1", "c2", "c3", "c4"], "D": ["d1", "d2", "d3", "d4"]}}
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "E.json").write_text(json.dumps(add))
        docs = P.load_paragraphs(extra=Path(tmp))
        (Path(tmp) / "E.json").write_text(json.dumps({"high": {"A": ["x"] * 4}}))
        try:
            P.load_paragraphs(extra=Path(tmp))
            raise AssertionError("replaced frozen text")
        except AssertionError as e:
            assert "frozen" in str(e)
    assert P.trait_text("E", ["M-", "A"], docs) == "lo A" and P.trait_text("E", ["M+", "B"], docs) == "hi B"
    assert P.trait_text("E", ["H2", "D"], docs) == "d1 d2"
    v1 = P.load_paragraphs(extra=None)
    assert docs["E"]["high"]["A"] == v1["E"]["high"]["A"] and docs["O"] == v1["O"]
    assert make_profiles_s3.new_cells(add) == [("M-", ("A", "B")), ("M+", ("A", "B"))] + [
        (f"H{k}", ("C", "D")) for k in range(1, 5)]


def test_persona_follows_order_omits_unwritten_and_adds_preamble_only_when_set():
    p = next(p for p in PROFILES if not p["preamble"] and sum(c is None for c in p["cells"].values()) == 1)
    text = P.persona(p, PARAGRAPHS)
    pos = [text.index(P.trait_text(d, p["cells"][d], PARAGRAPHS)) for d in p["order"] if p["cells"][d]]
    assert pos == sorted(pos) and P.PREAMBLE not in text
    assert P.PREAMBLE in P.persona({**p, "preamble": True}, PARAGRAPHS)
    base = next(p for p in PROFILES if p["id"].startswith("B_") and not p["preamble"])
    assert "\n\n" not in P.persona(base, PARAGRAPHS)


def test_questionnaire_lists_every_item_once_in_a_stable_shuffled_order():
    for name, inst in INSTS.items():
        a, b = P.item_order("x/0", inst), P.item_order("x/1", inst)
        assert sorted(a) == sorted(i["n"] for i in inst["items"]) and a != b and a == P.item_order("x/0", inst)
        prompt = P.questionnaire_prompt("You are someone.", inst, a)
        assert all(f"Q{n}. " in prompt for n in a)


def test_scoring_reverses_keyed_items_and_balanced_keys_give_the_midpoint():
    for name, inst in INSTS.items():
        reply = "\n".join(f"Q{i['n']}: 5" for i in inst["items"])
        answers = P.parse_answers(reply, inst)
        means = P.score(answers, inst)
        for d in P.DOMAINS:
            items = [i for i in inst["items"] if i["domain"] == d]
            k = sum(i["reverse"] for i in items)
            assert means[d] == (5 * (len(items) - k) + 1 * k) / len(items), (name, d)
        assert P.parse_answers(reply.rsplit("\n", 1)[0], inst) is None


def test_percentile_is_50_at_the_norm_mean_and_rises():
    norm = {"mean": 3.5, "sd": 0.7}
    assert abs(P.percentile(3.5, norm) - 50) < 1e-9 and P.percentile(4.2, norm) > 80 > 20 > P.percentile(2.8, norm)


def test_judge_parse_needs_all_five():
    assert P.parse_judge("O: 10\nC: 20\nE: 30\nA: 40\nN: 50") == {"O": 10, "C": 20, "E": 30, "A": 40, "N": 50}
    assert P.parse_judge("O: 10\nC: 20\nE: 30\nA: 40") is None and P.parse_judge("O: 10\nC: 20\nE: 30\nA: 40\nN: 150") is None


def test_job_ids_unique_and_judges_wait_for_all_replies():
    jobs = calib.character_jobs(PROFILES[:3], PARAGRAPHS, SCENES, INSTS)
    assert len({j["id"] for j in jobs}) == len(jobs) == 3 * (calib.N_BFI2 + 1 + len(SCENES))
    records = [{"id": j["id"], "kind": j["kind"], "valid": True, "output": "reply"} for j in jobs if j["kind"] == "scene"]
    full = calib.judge_jobs(PROFILES[:3], PARAGRAPHS, SCENES, records, "qwen", INSTS)
    assert Counter(j["kind"] for j in full)["judge_all"] == Counter(j["kind"] for j in full)["observer"] == 3
    partial = calib.judge_jobs(PROFILES[:3], PARAGRAPHS, SCENES, records[1:], "qwen", INSTS)
    assert Counter(j["kind"] for j in partial)["judge_all"] == Counter(j["kind"] for j in partial)["observer"] == 2
    # the reply judge does not wait: every reply that is in gets its own call
    assert Counter(j["kind"] for j in full)["judge_reply"] == 3 * len(SCENES)
    assert Counter(j["kind"] for j in partial)["judge_reply"] == 3 * len(SCENES) - 1
    assert len({j["id"] for j in full}) == len(full)


def test_reply_judge_shows_one_scene_and_reply_and_parses_like_the_scene_judge():
    prompt = P.reply_judge_prompt("A roommate asks for a favor.", "I say sure and do it that evening.")
    assert prompt.count("Situation:") == 1 and "Response: I say sure" in prompt and prompt.endswith("N: <0-100>")
    assert calib.is_valid("judge_reply", "O: 50\nC: 70\nE: 50\nA: 80\nN: 50", INSTS)
    assert not calib.is_valid("judge_reply", "C: 70", INSTS)


def test_paragraphs_and_preamble_pass_the_lint():
    items, _ = lint.descriptors()
    assert lint.check(PARAGRAPHS, items) == []
    have = lint.content(P.PREAMBLE)
    assert not lint.BANNED_RE.search(P.PREAMBLE) and not any(c <= have for _, c in items)


def test_scenes_presuppose_nothing_obvious_and_ids_are_unique():
    assert len({s["id"] for s in SCENES}) == len(SCENES)
    assert all(not lint.BANNED_RE.search(s["text"]) for s in SCENES)


def test_gate_sampler_follows_spec_6_1_ranges_and_level_rules():
    import random

    import make_profiles_gate as G
    rng = random.Random(1)
    for _ in range(50):
        for kind, (lo, hi, rule) in G.PAIRS.items():
            pair = G.sample_pair(rng, lo, hi, rule)
            a, b = (list(p.values()) for p in pair["people"])
            assert all(5 <= x <= 95 for x in a + b) and all(25 <= x <= 75 for x in pair["m"])
            assert abs(sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5 - pair["dist"]) < 1e-6 and lo <= pair["dist"] <= hi
            same = sum(G.level(x) == G.level(y) for x, y in zip(a, b))
            assert same >= 4 if rule == "share" else same <= 1
    cells = [{"step": "L1", "measured": 30.0}, {"step": "M", "measured": 50.0}]
    assert G.nearest(cells, 38)["step"] == "L1" and G.nearest(cells, 42)["step"] == "M"


def test_observer_form_parses_x_and_scores_only_rated_balanced_domains():
    inst = INSTS["bfi2"]
    order = P.item_order("x/observer_qwen", inst)
    prompt = P.observer_prompt(["s1", "s2"], ["r1", "r2"], inst, order)
    assert all(f"Q{n}. This person is someone who " in prompt for n in order) and "X = no evidence" in prompt
    c_items = [i for i in inst["items"] if i["domain"] == "C"]
    fwd = [i["n"] for i in c_items if not i["reverse"]]
    rev = [i["n"] for i in c_items if i["reverse"]]
    rated = {fwd[0]: 5, fwd[1]: 5, rev[0]: 1, rev[1]: 2}  # four C items, both keyings: (5 + 5 + 5 + 4) / 4
    reply = "\n".join(f"Q{n}: {rated.get(n, 'X')}" for n in order)
    answers = P.parse_observer(reply, inst)
    assert answers[fwd[2]] is None and P.parse_observer(reply.rsplit("\n", 1)[0], inst) is None
    scores = P.score_observer(answers, inst)
    assert scores["C"] == 4.75 and all(scores[d] is None for d in "OEAN")
    one_way = {n: 5 for n in fwd[:5]}
    reply = "\n".join(f"Q{n}: {one_way.get(n, 'X')}" for n in order)
    assert P.score_observer(P.parse_observer(reply, inst), inst)["C"] is None  # five items, one keying only
    assert calib.is_valid("observer", "\n".join(f"Q{n}: X" for n in order), INSTS)


RATINGS = "O: 40\nC: 55\nE: 30\nA: 60\nN: 45"
DRAFT = "O: 90\nC: 10\nE: 10\nA: 10\nN: 10"  # ratings in the analysis channel must never be read
ANALYSIS = f"<|channel|>analysis<|message|>{DRAFT}<|end|>"


def test_harmony_final_reads_only_the_last_final_message_and_no_final_is_invalid():
    final = f"<|start|>assistant<|channel|>final<|message|>{RATINGS}"
    assert calib.harmony_final(ANALYSIS + final + "<|return|>") == RATINGS
    assert calib.harmony_final(ANALYSIS + final) == RATINGS  # vLLM leaves the stop token out of the text
    assert calib.harmony_final(f"<|channel|>final<|message|>\n{RATINGS}<|end|>") == RATINGS  # no analysis
    assert calib.harmony_final(f"{ANALYSIS} <|start|>assistant <|channel|> final <|message|>{RATINGS}") == RATINGS
    assert calib.harmony_final(f"<|channel|>final<|message|>{DRAFT}<|end|>{ANALYSIS}{final}") == RATINGS  # the last
    # cut off in the analysis (budget used up), no channels at all, empty: no answer, so invalid, and nothing raises
    for text in (ANALYSIS, f"<|channel|>analysis<|message|>{DRAFT}", DRAFT, "", "<|channel|>final<|message|>"):
        answer = calib.harmony_final(text)
        assert answer == "" and not calib.is_valid("judge_all", answer, INSTS), text
    cut = calib.harmony_final(ANALYSIS + final[:-12])  # the answer itself cut short: present but unparsable
    assert cut and not calib.is_valid("judge_reply", cut, INSTS)


def test_run_records_the_final_answer_keeps_the_raw_completion_and_retries_a_missing_one():
    import tempfile
    import time
    from pathlib import Path

    import analyze
    jobs = [{"id": f"{p}/judge_all_gptoss", "kind": "judge_all", "profile": p, "judge": "gptoss", "prompt": p,
             "max_new_tokens": 40} for p in ("x", "y")]
    good = f"{ANALYSIS}<|start|>assistant<|channel|>final<|message|>{RATINGS}"

    def generate(part, sampling):
        time.sleep(0.001)
        return [good if j["profile"] == "x" else ANALYSIS for j in part], 1000, "fake"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "r.jsonl"
        calib.run(jobs, [], generate, 8, calib.GREEDY, out, INSTS, "gptoss/vllm", calib.harmony_final)
        saved = calib.load_records(out)
        x, y = ([r for r in saved if r["profile"] == p] for p in ("x", "y"))
        assert len(x) == 1 and x[0]["valid"] and x[0]["output"] == RATINGS and x[0]["raw"] == good
        assert x[0]["judge"] == "gptoss" and x[0]["model"] == "gptoss/vllm"
        assert len(y) == calib.MAX_ATTEMPTS and not any(r["valid"] or r["output"] for r in y)
        meas = analyze.measures([r for r in saved if r["valid"]], INSTS)
        assert meas["x"]["judge_all_gptoss"] == P.parse_judge(RATINGS) and "y" not in meas
        plain = Path(tmp) / "plain.jsonl"  # the other judges: no final step, no raw, output as generated
        calib.run(jobs[:1], [], lambda part, s: ([RATINGS] * len(part), 1000, "fake"), 8, calib.GREEDY, plain, INSTS,
                  "qwen/vllm")
        (rec,) = calib.load_records(plain)
        assert rec["valid"] and rec["output"] == RATINGS and "raw" not in rec


def test_third_judge_is_evaluation_only():
    import subprocess
    import sys
    assert calib.JUDGES == ("qwen", "gemma") and calib.EVAL_JUDGES == ("gptoss",)
    assert calib.MODELS["gptoss"].name == "gpt-oss-120b" and len(calib.REVISIONS["gptoss"]) == 40
    jobs = calib.judge_jobs(PROFILES[:1], PARAGRAPHS, SCENES,
                            [{"id": f"{PROFILES[0]['id']}/{s['id']}", "kind": "scene", "valid": True, "output": "r"}
                             for s in SCENES], "gptoss", INSTS)
    assert jobs and all(j["judge"] == "gptoss" and j["id"].endswith("_gptoss") for j in jobs)
    # training (train/common.py: JUDGES = calib.JUDGES) and the drift pilot (calib.JUDGES) never see it
    for f in sorted((P.HERE / "train").glob("*.py")) + sorted((P.HERE.parent / "drift_pilot").glob("*.py")):
        text = f.read_text()
        assert not any(w in text for w in ("EVAL_JUDGES", "gptoss", "gpt-oss")), f
    # --judge takes it (the engine check comes after argument parsing, before any model or env is touched)
    run = lambda *a: subprocess.run([sys.executable, str(P.HERE / "calib.py"), "--phase", "judge", *a],
                                    capture_output=True, text=True)
    res = run("--judge", "gptoss", "--engine", "hf")
    assert res.returncode == 2 and "vllm only" in res.stderr, res.stderr
    assert "invalid choice" in run("--judge", "llama", "--engine", "hf").stderr


def test_gptoss_renders_harmony_at_low_effort_and_decodes_its_channels():
    """With the real tokenizer; needs transformers (the vLLM env's Python), skipped under the login node's python3."""
    import json
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("  skip: no transformers here; run with /work/nvme/bbmr/kseo1/envs/vllm/bin/python test_calib.py")
        return
    path = calib.MODELS["gptoss"]
    tok = AutoTokenizer.from_pretrained(path)
    long_reply = " ".join(["I say something and do something else about it, then I leave the room."] * 6)
    prompt = P.observer_prompt([s["text"] for s in SCENES], [long_reply] * len(SCENES), INSTS["bfi2"],
                               P.item_order("x/observer_gptoss", INSTS["bfi2"]))  # longer than any real prompt
    (text,) = calib.chats(tok, [{"prompt": prompt}], calib.SYSTEM.get("gptoss"), calib.HARMONY["gptoss"])
    assert text.startswith("<|start|>system<|message|>") and "\nReasoning: low\n" in text
    assert "\nCurrent date: 2026-11-22\n" in text and "developer" not in text
    assert text.endswith(f"<|start|>user<|message|>{prompt}<|end|><|start|>assistant")
    default = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True)
    assert "Reasoning: medium" in default  # the template's own default, so ours was taken
    n = len(tok(text, add_special_tokens=False)["input_ids"])
    assert n + 10 * len(INSTS["bfi2"]["items"]) + calib.REASONING_TOKENS <= calib.HARMONY_MAX_LEN, n
    # the channel markers are special tokens, which vLLM drops by default; decoded with them, only the final is read
    markers = ("<|channel|>", "<|message|>", "<|end|>", "<|start|>", "<|return|>")
    assert all(len(tok(m, add_special_tokens=False)["input_ids"]) == 1 for m in markers)
    ids = tok(f"{ANALYSIS}<|start|>assistant<|channel|>final<|message|>{RATINGS}<|return|>",
              add_special_tokens=False)["input_ids"]
    assert "<|channel|>" not in tok.decode(ids, skip_special_tokens=True)
    assert P.parse_judge(calib.harmony_final(tok.decode(ids, skip_special_tokens=False))) == P.parse_judge(RATINGS)
    assert calib.harmony_final(tok.decode(ids[:9], skip_special_tokens=False)) == ""  # cut off in the analysis
    # generation stops at <|return|> (end of the turn), not at the <|end|> that closes the analysis message
    eos = set(json.loads((path / "generation_config.json").read_text())["eos_token_id"])
    assert tok.convert_tokens_to_ids("<|return|>") in eos and tok.convert_tokens_to_ids("<|end|>") not in eos


def test_judge3_report_pairs_the_same_profiles_and_aimed_reply_domains():
    import analyze
    import judge3_report as J
    rate = lambda base: "\n".join(f"{d}: {base + k}" for k, d in enumerate(P.DOMAINS))
    recs = []
    for p, base in (("a", 10), ("b", 40), ("c", 70)):
        for j, shift in (("qwen", 0), ("gemma", 5), ("gptoss", -3)):
            if (p, j) == ("c", "gemma"):
                continue  # c lacks a Gemma rating: not compared
            recs.append({"id": f"{p}/judge_all_{j}", "kind": "judge_all", "profile": p, "judge": j, "valid": True,
                         "output": rate(base + shift), "raw": "" if j != "gptoss" else ANALYSIS + "final"})
            recs.append({"id": f"{p}/s05/reply_{j}", "kind": "judge_reply", "profile": p, "scene": "s05", "judge": j,
                         "valid": True, "output": rate(base + shift)})
    recs.append({"id": "a/story_gptoss", "kind": "story", "profile": "a", "judge": "gptoss", "valid": False,
                 "output": "", "raw": ANALYSIS})
    meas = analyze.measures([r for r in recs if r["valid"]], INSTS)
    per = J.profile_triples(meas, "judge_all", "gptoss", ["a", "b", "c"])
    assert per["O"] == [(7, 10, 15), (37, 40, 45)] and all(len(v) == 2 for v in per.values())
    reply = J.reply_triples(recs, "gptoss", {s["id"]: s for s in SCENES})
    assert reply["N"] == [(11, 14, 19), (41, 44, 49)] and not any(reply[d] for d in "OCEA")  # s05 aims at N only
    lines = J.calls(recs, "gptoss")
    assert any("judge_all" in x and "3 of 3" in x for x in lines)
    assert any("story" in x and "0 of 1" in x and "1 without a final answer" in x for x in lines)
    table = J.agreement_table("t", per)
    assert table[-1].split()[:2] == ["all", "10"] and "-3.0" in table[-1] and "-8.0" in table[-1]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
