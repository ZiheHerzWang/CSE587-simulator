"""CPU end-to-end check of probes.main and report_a123.main on a FAKE activation run (3 states x 8 dimensions of
random numbers) with the real plan-1 labels. It checks wiring, key names and INCOMPLETE reporting only; the fake
arrays live in pytest's tmp directory and can never reach results/."""
import sys

import numpy as np
import pytest

import config


def test_pipeline_end_to_end(tmp_path, monkeypatch):
    import json
    import acts
    import labels
    import probes
    import prompts as P
    import provenance
    import report_a123
    from transformers import AutoTokenizer
    real = config.RESULTS
    for f in ("scenes_olmo.jsonl", "reply_qwen.jsonl", "a0_story_olmo.jsonl"):
        (tmp_path / f).symlink_to(real / f)
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    rng = np.random.default_rng(0)
    (tmp_path / "tokval").mkdir()
    (tmp_path / "tokval" / "report.txt").write_text("Token-reconstruction check (PLAN2 Task 1). Gate: PASS (fake)\n")
    np.savez(tmp_path / "tokval" / "states.npz", ids=np.arange(512),
             **{k: rng.normal(size=(512, 3, 8)).astype(np.float16) for k in ("dp_orig", "dp_retok", "r_orig", "r_retok")})
    with (tmp_path / "tokval" / "metrics.jsonl").open("w") as f:  # 3 fake reply-id mismatches
        f.writelines(json.dumps({"id": i, "prompt_exact": True, "reply_exact": i not in (5, 50, 500)}) + "\n" for i in range(512))
    acting, prof = acts.plan_rows()
    tok = AutoTokenizer.from_pretrained(config.OLMO)
    seqs = acts.build_sequences(tok, [], prof, [], P.load_paragraphs())
    run = tmp_path / "acts" / "run_fake"
    provenance.begin(run, {"fake": True})
    for name, lines in acts.index_lines(acting, prof, seqs).items():
        (run / name).write_text("".join(line + "\n" for line in lines))
    t_act = np.array([[r["t"][d] if r["t"][d] is not None else 50.0 for d in P.DOMAINS] for r in labels.load_acting()])
    t_read = np.array([[r["t"][d] if r["t"][d] is not None else 50.0 for d in P.DOMAINS] for r in labels.load_reading()])
    arrays = acts.open_arrays(run, len(acting), len(prof), 3, 8)
    for a in arrays.values():
        a[:] = rng.normal(size=a.shape).astype(np.float16)
    # a planted linear signal (dims 0-4 = the five targets / 10), so the A2 branch (layer band >= 0.80) runs too
    for name, t in (("acting_dp", t_act), ("acting_r", t_act), ("reading_dp", t_read)):
        arrays[name][:, :, :5] += (t[:, None, :] / 10).astype(np.float16)
    for name in ("acting_pend", "reading_pend", "acting_pend_word", "reading_pend_word"):
        for di in range(5):
            arrays[name][:, di, :, 0] += (t_read[:, di, None] / 10).astype(np.float16)
    for a in arrays.values():
        a.flush()
    z = {f"{k}_{v}": rng.normal(size=(16, 3, 8)).astype(np.float32) for k in ("dp", "r") for v in ("batched", "single")}
    np.savez(run / "self_check_fake.npz", rows=np.arange(16), k=np.zeros(16, int), **z)
    (run / "self_check_fake.json").write_text(json.dumps({"n": 16, "max_rel": 1e-3, "tol": 5e-2, "dp_cos": [1.0] * 3,
                                                          "r_cos": [0.99] * 3, "dp_rel": [0.0] * 3, "r_rel": [1e-3] * 3}))
    # fake IPIP-50 (user decision B): three version-B O profiles without a complete answer after 6 attempts, one
    # valid only on attempt 5, every other profile valid on attempt 1
    reading = labels.load_reading()
    sel_o = [r["profile"] for r in reading if r["split"] == "probe_val" and r["cell"]["O"] and r["cell"]["O"][1] == "B"]
    gone, late = set(sel_o[:3]), sel_o[3]
    inst = P.load_instrument("ipip50")
    rows = []
    for k, pid in enumerate(acts.profiles_by_id()):
        good = "\n".join(f"Q{i['n']}: {1 + (k + i['n']) % 5}" for i in inst["items"])
        n_bad = 6 if pid in gone else 4 if pid == late else 0
        rows += [{"id": f"{pid}/ipip50_0", "kind": "ipip50", "profile": pid, "attempt": a, "valid": False,
                  "output": "Q1: 3"} for a in range(1, n_bad + 1)]
        if n_bad < 6:
            rows.append({"id": f"{pid}/ipip50_0", "kind": "ipip50", "profile": pid, "attempt": n_bad + 1, "valid": True,
                         "output": good})
    (tmp_path / "ipip_olmo.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    files = [f"{n}.npy" for n in arrays] + ["index_acting.jsonl", "index_profiles.jsonl", "tokens.jsonl",
                                            "self_check_fake.npz", "self_check_fake.json"]
    provenance.finish(run, {"status": "COMPLETE", "files": {f: provenance.sha256_file(run / f) for f in files}})
    monkeypatch.setattr(sys, "argv", ["probes.py"])
    probes.main()
    report_a123.main()
    text = next((tmp_path / "reports").glob("report_a123_*.txt")).read_text()
    assert "DECODABILITY ONLY" in text and "status: INCOMPLETE" in text  # the Qwen story readings are absent
    assert "IPIP-50 self-report" not in text.splitlines()[2]  # IPIP is not what makes the run incomplete
    # user decision B: counts, the decision's timing, and IPIP statistics on the complete profiles only
    assert ("complete answer within attempts 1-3: 776; added in attempts 4-6: 1; no complete answer after 6"
            " attempts (left out of IPIP statistics only): 3") in text
    assert "decided after seeing the completion rate of the first three attempts" in text
    o_line = next(line for line in text.splitlines() if line.startswith("  O (n_profiles"))
    assert f"n_profiles {len(sel_o)}," in o_line and f"(n {len(sel_o) - 3} with a complete IPIP-50" in o_line
    assert f"aligned by profile ID, the same {len(sel_o) - 3} profiles: probe r" in text
    for section in ("A1.", "Constructs", "A2 validation preview", "A3.", "Task 6b"):
        assert section in text
    assert "band layers" in text and "verdict (preview)" in text  # the planted signal reaches the A2 branch
    for section in ("primary: P_end probe, all rows", "S1A:", "S1B:", "word-end at the same fixed layer",
                    "word-end at its own probe-train best layer", "By paragraph order", "E3_B order 1"):
        assert section in text, section
    assert len(list((tmp_path / "probes").glob("run_*/units/*.npz"))) == len(probes.unit_list(3, 2))
    probes_run = next((tmp_path / "probes").glob("run_*"))
    assert (probes_run / "fits.json").exists() and (probes_run / "directions_reading_dp.npz").exists()
    assert next((tmp_path / "reports").glob("fig_a1_layers_*.png")).stat().st_size > 0
    assert next((tmp_path / "reports").glob("tokval_probe_effect_*.tsv")).exists()
    assert text.count("[decodability only]") >= 7  # every analysis section carries the label
    assert "pooled" not in text.lower()  # no cross-domain pooled metric
    assert "each scored against its own labels" in text
    assert "token-mismatched samples (prompt or reply ids differ): 3/512" in text and "D3 verdict:" in text
    assert "mismatched samples alone" in text
    assert "word-end transfer per layer" in text
    assert "matched pairs 4800; probe-train rows without a default match 0" in text  # D1
    assert "within-group descriptive" in text and "acts self-check" in text and "self_check_fake" in text
    lim = text[text.index("Limitations"):]
    for item in ("Position-merge confound", "Few independent cells", "related wording only", "length baseline",
                 "no text baseline", "chance level is not 0"):
        assert item in lim, item
