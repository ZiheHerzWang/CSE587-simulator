"""CPU tests of steer.py on a tiny random OLMo 3 and made-up ratings; nothing here writes to results/."""
import numpy as np
import pytest
import torch

import config
import prompts as P
import splits
import steer
from testutil import tiny_olmo


def tiny(layers):
    model = tiny_olmo()
    return model, steer.Steer(model, layers)


def test_vector_is_added_only_at_the_last_position_and_only_after_its_block():
    model, s = tiny([1])
    ids = torch.randint(5, 900, (2, 7))
    run = lambda: model.model(input_ids=ids, output_hidden_states=True).hidden_states
    with torch.inference_mode():
        clean = run()
        s.vec = {1: torch.stack([torch.zeros(64), torch.full((64,), 2.0)])}
        moved = run()
    assert torch.equal(clean[0], moved[0])
    d = moved[1] - clean[1]
    assert torch.allclose(d[1, -1], torch.full((64,), 2.0), atol=1e-5)
    assert d[1, :-1].abs().max() == 0 and d[0].abs().max() == 0


def test_every_generated_token_is_steered_and_left_padding_keeps_the_prompt_end_last():
    model, s = tiny([1])
    seen = []
    model.model.layers[1].register_forward_pre_hook(lambda m, a, k: seen.append((a[0] if a else k["hidden_states"]).clone()),
                                                    with_kwargs=True)
    ids, mask = torch.randint(5, 900, (1, 6)), torch.tensor([[0, 0, 1, 1, 1, 1]])
    kw = dict(attention_mask=mask, max_new_tokens=3, min_new_tokens=3, do_sample=False, pad_token_id=0)
    with torch.inference_mode():
        s.vec = {1: torch.full((1, 64), 100.0)}
        model.generate(ids, **kw)
    assert len(seen) == 3  # prefill, then one call per further token
    assert all(h[0, -1].mean() > 50 for h in seen) and seen[0][0, :-1].abs().max() < 50


def test_batch_vectors_use_the_dose_the_layer_and_the_source():
    vec = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    where = {("p", "s01"): 0, ("q", "s01"): 1}
    part = [{"arm": a, "source": "q" if a == "L20_swap" else "p", "scene": "s01"}
            for a in ("base", "L20_x2", "L20_x3", "L20_x0", "L16_x2", "L24_x2", "L20_swap")]
    out = steer.batch_vectors(part, vec, where)
    assert steer.LAYERS == [16, 20, 24]
    assert np.array_equal(out[20][1], vec[0, 1]) and np.array_equal(out[20][2], 2 * vec[0, 1])
    assert np.array_equal(out[20][3], -vec[0, 1]) and np.array_equal(out[20][6], vec[1, 1])
    assert np.array_equal(out[16][4], vec[0, 0]) and np.array_equal(out[24][5], vec[0, 2])
    assert all(np.abs(out[l][0]).sum() == 0 for l in out) and np.abs(out[16][1]).sum() == 0


def test_plan_holds_only_probe_val_and_every_arm_sees_the_same_prompts():
    people, target, rows, default = steer.plan()
    assert len(people) == 160 and len(rows) == 160 * 16 and all(r["split"] == "probe_val" for r in rows)
    partner = steer.swap_partner(people, target)
    assert all(partner[p] != p and people[partner[p]]["shell"] == people[p]["shell"] for p in people)
    js = steer.jobs(rows, partner)
    assert len({j["id"] for j in js}) == len(js) == len(rows) * len(steer.ARMS)
    by = {a: [j["prompt"] for j in js if j["arm"] == a] for a in steer.ARMS}
    assert all(v == by["base"] for v in by.values())
    assert all((f"D-{people[r['profile']]['shell']}", r["scene"]) in default for r in rows)
    sources = {(j["source"], j["scene"]) for j in js}
    assert sources <= {(r["profile"], r["scene"]) for r in rows}


def test_mean_gain_recovers_a_known_slope():
    target = {f"p{i}": {d: float(i) for d in P.DOMAINS} for i in range(10)}
    table = {d: {p: 30 + 0.25 * t[d] for p, t in target.items()} for d in P.DOMAINS}
    g, by = steer.mean_gain(table, target, sorted(target))
    assert g == pytest.approx(0.25) and by == pytest.approx([0.25] * 5)


def test_persona_table_uses_aimed_scenes_and_written_domains_only():
    scenes = {"a": {"aim": "C A"}, "b": {"aim": "C"}}
    target = {"p": dict.fromkeys(P.DOMAINS, 10.0) | {"A": None}}
    v = lambda c: dict.fromkeys(P.DOMAINS, 0) | {"C": c, "A": 99}
    t = steer.persona_table({("base", "p", "a"): v(40), ("base", "p", "b"): v(60)}, scenes, target)
    assert t == {"base": {"C": {"p": 50.0}}}


def test_verdict_rules():
    ok = dict.fromkeys(steer.ARMS, 0.01)
    d = lambda own, swap: {"L20_x2 - base": own, "L20_x2 - L20_swap": swap}
    assert steer.verdict(d((.1, .05, .15), (.2, .1, .3)), ok).startswith("FOLLOWS")
    assert steer.verdict(d((.1, .05, .15), (.0, -.1, .1)), ok) == "UNDECIDED"
    assert steer.verdict(d((.0, -.02, .02), (.0, -.1, .1)), ok).startswith("DOES NOT FOLLOW")
    assert steer.verdict(d((.1, .05, .15), (.2, .1, .3)), ok | {"L20_x2": 0.3}).startswith("NOT INTERPRETABLE")


def test_broken_replies():
    assert steer.broken("I nod.") and steer.broken("no " * 40) and steer.broken(" ".join(f"w{chr(97 + i % 26)}{'x' * (i // 26)}" for i in range(200)))
    assert not steer.broken("I put my phone down, look at the letter again and tell them which two lines I would cut first.")


def test_end_to_end_on_fake_files(tmp_path, monkeypatch):
    """prepare -> gen (tiny model) -> made-up ratings -> report, on two shells' worth of nothing: 8 personas x 16 scenes."""
    import json
    import report_a123
    people, target, rows, default = steer.plan()
    keep = [p for p in sorted(people) if all(target[p][d] is not None for d in P.DOMAINS)][:8]
    small = {p: people[p] for p in keep}
    rows = [r for r in rows if r["profile"] in small]
    monkeypatch.setattr(steer, "OUT", tmp_path / "steer")
    monkeypatch.setattr(steer, "plan", lambda: (small, {p: target[p] for p in small}, rows, default))
    monkeypatch.setattr(steer, "swap_partner", lambda pe, t: {p: keep[(i + 1) % len(keep)] for i, p in enumerate(keep)})
    run_dir = tmp_path / "acts" / "run_x"
    run_dir.mkdir(parents=True)
    n = max(max(r["row"] for r in rows), max(default.values())) + 1
    dp = np.lib.format.open_memmap(run_dir / "acting_dp.npy", mode="w+", dtype=np.float16, shape=(n, 33, 64))
    for r in [x["row"] for x in rows] + list(default.values()):
        dp[r] = np.random.default_rng(r).normal(size=(33, 64))
    monkeypatch.setattr(report_a123, "complete_run", lambda root: run_dir)
    steer.prepare()
    steer.prepare()  # the same configuration resumes
    vec, index = np.load(steer.OUT / "vectors.npy"), json.loads((steer.OUT / "index.json").read_text())
    assert vec.shape == (len(rows), 3, 64)
    js = steer.jobs(rows, index["partner"])
    rng = np.random.default_rng(0)
    with (steer.OUT / "replies.0of1.jsonl").open("w") as f:
        for j in js:
            f.write(json.dumps(j | {"attempt": 1, "valid": True, "model": "fake", "output": "I look up, say hello and keep reading my book at the table."}) + "\n")
    with (steer.OUT / "reply_qwen.jsonl").open("w") as f:
        for j in js:
            k = {"base": .1, "L20_x2": .4, "L20_x3": .5, "L20_x0": 0, "L16_x2": .2, "L24_x2": .2, "L20_swap": 0}[j["arm"]]
            v = {d: int(min(100, max(0, 50 + k * (target[j["profile"]][d] - 50) + rng.normal()))) for d in P.DOMAINS}
            f.write(json.dumps({"id": j["id"] + "/reply_qwen", "valid": True, "output": "\n".join(f"{d}: {x}" for d, x in v.items())}) + "\n")
    steer.report(n_boot=50)
    out = json.loads((steer.OUT / "report.json").read_text())
    assert out["verdict"].startswith("FOLLOWS") and out["arms"]["L20_x2"]["gain"] == pytest.approx(0.4, abs=0.03)
    lines = (steer.OUT / "reply_qwen.jsonl").read_text().splitlines()
    (steer.OUT / "reply_qwen.jsonl").write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(SystemExit, match="INCOMPLETE"):
        steer.report(n_boot=5)


def test_generate_steers_each_sequence_by_its_own_arm(monkeypatch):
    """The real generation path on the tiny model: the base arm equals an unsteered model, a huge dose does not."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(config.OLMO, padding_side="left")
    monkeypatch.setattr(steer, "ARMS", {"base": (1, 1, "own"), "big": (1, 2, "own")})
    vec = np.random.default_rng(0).normal(size=(1, 1, 64)).astype(np.float32) * 50
    part = [{"arm": a, "source": "p", "scene": "s01", "prompt": q, "max_new_tokens": 6}
            for a, q in (("base", "Hello there."), ("big", "Hello there."), ("base", "A much longer prompt, to force padding."))]
    greedy = {"do_sample": False}
    steered = steer.make_generate(tiny_olmo(), tok, vec, {("p", "s01"): 0}, layers=[1])(part, greedy)[0]
    plain = steer.make_generate(tiny_olmo(), tok, vec * 0, {("p", "s01"): 0}, layers=[1])(part, greedy)[0]
    assert steered[0] == plain[0] and steered[2] == plain[2] and steered[1] != plain[1]
