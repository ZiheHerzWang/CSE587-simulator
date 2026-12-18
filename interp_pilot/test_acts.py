import numpy as np
import pytest

import acts
import config
import prompts as P

PAR = P.load_paragraphs()


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(config.OLMO)


@pytest.fixture(scope="module")
def small(tok):
    """Two probe-val profiles (one with text, one shell-only baseline) x 2 scenes; probe-val has 1 sample per prompt,
    so one row gets a second synthetic sample to test the mean over samples."""
    acting, prof = acts.plan_rows()
    keep = {"P001n", "B_Ethann0"}
    rows = [r for r in acting if r["profile"] in keep and r["scene"] in ("s01", "s02")]
    rows[0] = rows[0] | {"samples": rows[0]["samples"] + [rows[0]["samples"][0][:-1] + "1"]}
    rows = [r | {"row": k} for k, r in enumerate(rows)]
    profs = [p | {"prow": k} for k, p in enumerate(q for q in prof if q["profile"] in keep)]
    replies = ["I wave and say hi.", "I say I can do it tomorrow.", "Sure.", "I nod.", "Okay, I will.", "Fine by me."]
    records = [{"id": s, "kind": "scene", "valid": True, "output": replies[i % len(replies)]}
               for i, s in enumerate(s for r in rows for s in r["samples"])]
    seqs = acts.build_sequences(tok, rows, profs, records, PAR)
    return rows, profs, seqs


def run_extract(tmp_path, model, rows, profs, seqs, chunk_rows=1):
    arrays = acts.open_arrays(tmp_path, len(rows), len(profs), model.config.num_hidden_layers + 1,
                              model.config.hidden_size)
    acts.extract(model, acts.chunks(seqs, chunk_rows), arrays, tmp_path, batch=2)
    return arrays


def direct(model, ids):
    import torch
    with torch.inference_mode():
        hs = model(torch.tensor([ids]), output_hidden_states=True).hidden_states
    return torch.stack(hs, 0)[:, 0].float().numpy()


def test_dp_matches_direct_forward(tmp_path, small):
    from testutil import tiny_olmo
    rows, profs, seqs = small
    model = tiny_olmo()
    arrays = run_extract(tmp_path, model, rows, profs, seqs)
    for s in seqs:
        h = direct(model, s["ids"])
        if s["kind"] == "acting" and s["k"] == 0:
            assert np.allclose(arrays["acting_dp"][s["row"]], h[:, s["dp"]], atol=2e-3, rtol=2e-3)
        if s["kind"] == "reading":
            assert np.allclose(arrays["reading_dp"][s["prow"]], h[:, s["dp"]], atol=2e-3, rtol=2e-3)
            for i, d in enumerate(P.DOMAINS):
                if d in s["pend"]:
                    assert np.allclose(arrays["reading_pend"][s["prow"], i], h[acts.PEND_LAYERS(h.shape[0]), s["pend"][d]],
                                       atol=2e-3, rtol=2e-3)


def test_r_is_mean_over_samples(tmp_path, small):
    from testutil import tiny_olmo
    rows, profs, seqs = small
    model = tiny_olmo()
    arrays = run_extract(tmp_path, model, rows, profs, seqs)
    mine = [s for s in seqs if s["kind"] == "acting" and s["row"] == 0]
    assert len(mine) == 2
    want = np.mean([direct(model, s["ids"])[:, s["reply"][0]: s["reply"][1]].mean(1) for s in mine], axis=0)
    assert np.allclose(arrays["acting_r"][0], want, atol=2e-3, rtol=2e-3)


def test_resume_redoes_unfinished_chunk(tmp_path, small, monkeypatch):
    from testutil import tiny_olmo
    rows, profs, seqs = small
    model = tiny_olmo()
    ref = run_extract(tmp_path / "ref", model, rows, profs, seqs)
    real = acts.mark_done
    calls = []

    def crash_on_second(run_dir, chunk_id):
        calls.append(chunk_id)
        if len(calls) == 2:
            raise RuntimeError("killed")
        real(run_dir, chunk_id)
    monkeypatch.setattr(acts, "mark_done", crash_on_second)
    with pytest.raises(RuntimeError):
        run_extract(tmp_path / "res", model, rows, profs, seqs)
    monkeypatch.setattr(acts, "mark_done", real)
    forwarded = []
    real_hidden = acts.hidden
    monkeypatch.setattr(acts, "hidden", lambda m, b: forwarded.append(len(b)) or real_hidden(m, b))
    out = run_extract(tmp_path / "res", model, rows, profs, seqs)
    total_chunks = len(acts.chunks(seqs, 1))
    assert len(acts.done_chunks(tmp_path / "res")) == total_chunks
    assert sum(forwarded) == len(seqs) - len(acts.chunks(seqs, 1)[0][1])  # the first chunk is not redone
    for k in ref:
        assert np.array_equal(np.asarray(ref[k]), np.asarray(out[k]))


def test_missing_record_stops(tok):
    acting, prof = acts.plan_rows()
    rows = [r | {"row": 0} for r in acting if r["profile"] == "P001n"][:1]
    with pytest.raises(SystemExit):
        acts.build_sequences(tok, rows, [], [], PAR)


def test_validate_detects_zero_row(tmp_path, small):
    from testutil import tiny_olmo
    rows, profs, seqs = small
    model = tiny_olmo()
    arrays = run_extract(tmp_path, model, rows, profs, seqs)
    assert acts.validate(arrays, seqs) == []
    arrays["acting_dp"][1] = 0
    assert acts.validate(arrays, seqs) != []


def test_word_end_states_match_direct_forward(tmp_path, small):
    from testutil import tiny_olmo
    rows, profs, seqs = small
    model = tiny_olmo()
    arrays = run_extract(tmp_path, model, rows, profs, seqs)
    checked = 0
    for s in seqs:
        if s["kind"] == "reading" or s.get("pend_source"):
            name = "reading_pend_word" if s["kind"] == "reading" else "acting_pend_word"
            h = direct(model, s["ids"])
            for i, d in enumerate(P.DOMAINS):
                if d in s["word_end"]:
                    assert np.allclose(arrays[name][s["prow"], i], h[acts.PEND_LAYERS(h.shape[0]), s["word_end"][d]],
                                       atol=2e-3, rtol=2e-3)
                    checked += 1
    assert checked > 0


def test_validate_detects_zero_word_slot(tmp_path, small):
    from testutil import tiny_olmo
    rows, profs, seqs = small
    arrays = run_extract(tmp_path, tiny_olmo(), rows, profs, seqs)
    assert acts.validate(arrays, seqs) == []
    reading = next(s for s in seqs if s["kind"] == "reading")
    d = next(iter(reading["word_end"]))
    arrays["reading_pend_word"][reading["prow"], P.DOMAINS.index(d)] = 0
    assert acts.validate(arrays, seqs) != []


def test_last_state_is_raw_block_output(small):
    """Review I1: state 32 must be block 32's output, not the final-normed output transformers substitutes."""
    import torch
    from testutil import tiny_olmo
    _, _, seqs = small
    model = tiny_olmo()
    acts.raw_states(model)
    seen = {}
    hook = model.model.layers[-1].register_forward_hook(lambda m, i, o: seen.update(out=(o[0] if isinstance(o, tuple) else o)))
    h = acts.hidden(model, [seqs[0]])
    hook.remove()
    assert torch.allclose(h[-1, 0].float(), seen["out"][0].float(), atol=1e-6)
    assert not torch.allclose(h[-1, 0].float(), model.model.norm(seen["out"])[0].float(), atol=1e-3)


def test_validate_detects_nan(tmp_path, small):
    from testutil import tiny_olmo
    rows, profs, seqs = small
    arrays = run_extract(tmp_path, tiny_olmo(), rows, profs, seqs)
    arrays["acting_r"][0, 1, 5] = np.nan
    assert any("finite" in b for b in acts.validate(arrays, seqs))


def test_self_check_catches_padding_bug(small, monkeypatch):
    from testutil import tiny_olmo
    _, _, seqs = small
    model = tiny_olmo()
    res = acts.self_check(model, seqs[:4])
    assert res["max_rel"] < 1e-3
    real = acts.hidden
    monkeypatch.setattr(acts, "hidden", lambda m, b: real(m, b) * (1.0 if len(b) == 1 else 1.1))  # a batch-only error
    with pytest.raises(SystemExit):
        acts.self_check(model, seqs[:4])


def test_all_done_compares_sets(tmp_path):
    plan = [("acting/0", []), ("acting/1", [])]
    acts.mark_done(tmp_path, "acting/0")
    acts.mark_done(tmp_path, "acting/9")  # a stray id must not stand in for a missing chunk
    assert not acts.all_done(tmp_path, plan)
    acts.mark_done(tmp_path, "acting/1")
    assert acts.all_done(tmp_path, plan)


def test_tokval_identity_must_match(tmp_path):
    import provenance
    h = provenance.sha256_file(config.OLMO / "tokenizer.json")[:16]
    good = tmp_path / "good.txt"
    good.write_text(f"Token-reconstruction check (PLAN2 Task 1). Gate: PASS\nmodel x@y; tokenizer.json {h}; chat_template.jinja "
                    f"{provenance.sha256_file(config.OLMO / 'chat_template.jinja')[:16]}; {{}}\n")
    acts.check_tokval_identity(good, config.OLMO)
    bad = tmp_path / "bad.txt"
    bad.write_text(good.read_text().replace(h, "0" * 16))
    with pytest.raises(SystemExit):
        acts.check_tokval_identity(bad, config.OLMO)


def test_self_check_records_per_layer_metrics(small, tmp_path):
    from testutil import tiny_olmo
    _, _, seqs = small
    res = acts.self_check(tiny_olmo(), seqs[:4], out=tmp_path / "self_check")
    for k in ("dp_cos", "dp_rel", "dp_maxabs", "r_cos", "r_rel", "r_maxabs"):
        assert len(res[k]) == 3  # one value per hidden state of the tiny model
    z = np.load(tmp_path / "self_check.npz")
    assert z["dp_batched"].shape == z["dp_single"].shape == (len([s for s in seqs[:4] if s["kind"] == "acting"]), 3, 64)
