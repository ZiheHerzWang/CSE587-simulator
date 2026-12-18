import numpy as np

import splits
import tokval


def test_compare_ids():
    assert tokval.compare_ids([1, 2, 3], [1, 2, 3]) == {"exact": True, "edit": 0, "first_diff": None}
    assert tokval.compare_ids([1, 9, 3], [1, 2, 3]) == {"exact": False, "edit": 1, "first_diff": 1}
    assert tokval.compare_ids([1, 2], [1, 2, 3]) == {"exact": False, "edit": 1, "first_diff": 2}


def test_content_ids_drop_only_a_final_stop_token():
    assert tokval.content_ids([5, 6, 100265], "stop") == [5, 6]
    assert tokval.content_ids([5, 6, 100257], "stop") == [5, 6]
    assert tokval.content_ids([5, 6, 7], "length") == [5, 6, 7]


def test_layer_metrics():
    a = np.array([[1.0, 0.0], [3.0, 4.0]])
    b = np.array([[1.0, 0.0], [3.0, 4.5]])
    cos, rel = tokval.layer_metrics(a, b)
    assert cos[0] == 1.0 and rel[0] == 0.0
    assert abs(rel[1] - 0.5 / 5.0) < 1e-12 and cos[1] < 1.0


def summary(**kw):
    return {"n": 100, "prompt_exact": 100, "reply_exact": 99, "r_cos_min": 0.9995, "dp_max_abs": 0.0, "identity": []} | kw


def test_gate_thresholds():
    assert tokval.gate(summary())[0] == "PASS"
    assert tokval.gate(summary(reply_exact=98))[0] == "FAIL"


def test_prompt_ids_must_match():
    assert tokval.gate(summary(prompt_exact=99))[0] == "FAIL"


def test_gate_other_criteria():
    assert tokval.gate(summary(r_cos_min=0.9989))[0] == "FAIL"
    assert tokval.gate(summary(dp_max_abs=1e-3))[0] == "FAIL"


def test_select_prompts():
    picked = tokval.select_prompts()
    scenes = splits.scenes_by_id()
    assert len(picked) == 512 and len({j["id"] for j in picked}) == 512
    assert all(j["split"] == "probe_train" and j["sample"] == 0 for j in picked)
    first_aim = [scenes[j["scene"]]["aim"].split()[0] for j in picked]
    assert sorted(first_aim.count(d) for d in "OCEAN") == [102, 102, 102, 103, 103]
    assert [j["id"] for j in picked] == [j["id"] for j in tokval.select_prompts()]


def test_prompt_match_requires_same_render_and_ids():
    assert tokval.prompt_match("abc", "abc", [1, 2], [1, 2])
    assert not tokval.prompt_match("abc", "abd", [1, 2], [1, 2])
    assert not tokval.prompt_match("abc", "abc", [1, 2], [1, 3])


def test_identity_mismatch_fails_gate():
    assert tokval.gate(summary(identity=["dtype"]))[0] == "FAIL"


def test_identity_mismatches():
    a = {"path": "/m", "revision": "r", "files": {"x": "1"}, "dtype": "bfloat16", "quantization": None}
    assert tokval.identity_mismatches(a, dict(a)) == []
    assert tokval.identity_mismatches(a, a | {"dtype": "float16"}) == ["dtype"]


def test_top20_hits():
    import torch
    logits = torch.tensor([[0.0, 5.0, 1.0], [3.0, 0.0, 1.0]])
    assert tokval.top_k_hits(logits, torch.tensor([1, 2]), k=1) == 0.5
    assert tokval.top_k_hits(logits, torch.tensor([1, 2]), k=2) == 1.0


def test_top20_logits_are_the_model_logits():
    """D7: lm_head(norm(raw last state)) at positions dp.. must be the model's own next-token logits."""
    import torch
    import acts
    from testutil import tiny_olmo
    m = tiny_olmo()
    ids = [5, 9, 2, 7, 11, 3]
    hb = acts.hidden(m, [{"ids": ids}])[:, 0]
    with torch.inference_mode():
        ref = m(input_ids=torch.tensor([ids])).logits[0]
        got = m.lm_head(m.model.norm(hb[-1]))
    assert torch.allclose(ref, got, atol=1e-5)
