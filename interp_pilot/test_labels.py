import pytest

import acts
import labels
import prompts as P

CELLS = P.load_json("train/targets.json")["cells"]
SCENES = {s["id"]: s for s in P.load_json("scenes.json")}
PROF = {"id": "X", "cells": {"O": ["H1", "A"], "C": None, "E": ["L2", "B"], "A": ["M", "A"], "N": ["H3", "A"]}}


def judged(sid, **vals):
    out = "\n".join(f"{d}: {vals.get(d, 50)}" for d in "OCEAN")
    return {"id": f"{sid}/reply_qwen", "kind": "judge_reply", "valid": True, "output": out}


def test_missing_rating_stops():
    rows = [{"row": 0, "id": "probe_val/X/s01", "split": "probe_val", "profile": "X", "scene": "s01",
             "samples": ["probe_val/X/s01/k0", "probe_val/X/s01/k1"]}]
    with pytest.raises(SystemExit):
        labels.acting_table(rows, [judged("probe_val/X/s01/k0", A=40)], {"X": PROF}, CELLS, SCENES)


def test_prompt_mean_and_targets():
    rows = [{"row": 0, "id": "probe_val/X/s01", "split": "probe_val", "profile": "X", "scene": "s01",
             "samples": ["probe_val/X/s01/k0", "probe_val/X/s01/k1"]}]
    recs = [judged("probe_val/X/s01/k0", A=40, C=20), judged("probe_val/X/s01/k1", A=60, C=30)]
    row = labels.acting_table(rows, recs, {"X": PROF}, CELLS, SCENES)[0]
    assert SCENES["s01"]["aim"] == "A C"
    assert row["a"] == {"A": 50.0, "C": 25.0} and row["n"] == 2
    assert row["t"]["C"] is None and row["t"]["O"] == CELLS["O"]["H1"]["A"]["target"]
    assert row["held_out"] == {"O": False, "C": None, "E": True, "A": False, "N": False}


def test_shell_only_rows_have_no_targets():
    table = labels.load_acting()
    shell = [r for r in table if r["profile"].startswith(("B_", "D-"))]
    assert shell and all(all(v is None for v in r["t"].values()) for r in shell)


def test_counts():
    table = labels.load_acting()
    assert len(table) == 8280
    assert all(r["n"] == 4 for r in table if r["split"] == "probe_train")
    assert len(labels.load_reading()) == 760


def test_self_report_scoring():
    inst = P.load_instrument("ipip50")
    rec = {"id": "X/ipip50_0", "kind": "ipip50", "profile": "X", "valid": True,
           "output": "\n".join(f"Q{i['n']}: 3" for i in inst["items"])}
    s = labels.self_report([rec], inst, ["X"])["X"]
    for d in "OCEAN":
        assert abs(s[d] - P.percentile(3.0, inst["norms"][d])) < 1e-9


def test_self_report_stops_on_missing():
    inst = P.load_instrument("ipip50")
    with pytest.raises(SystemExit):
        labels.self_report([], inst, ["X"])


def test_qwen_story_stops_on_missing():
    with pytest.raises(SystemExit):
        labels.ratings_by_profile([], ["X"], "qwen story")


def ipip_rec(pid, attempt, valid, inst):
    out = "\n".join(f"Q{i['n']}: 3" for i in inst["items"]) if valid else "Q1: 3"
    return {"id": f"{pid}/ipip50_0", "kind": "ipip50", "profile": pid, "attempt": attempt, "valid": valid, "output": out}


def test_self_report_leaves_out_profiles_exhausted_at_six():
    """User decision B (2026-11-28): no complete answer after the 6th attempt -> left out of IPIP statistics."""
    inst = P.load_instrument("ipip50")
    recs = [ipip_rec("X", 1, True, inst)] + [ipip_rec("Y", k, False, inst) for k in range(1, 7)]
    assert set(labels.self_report(recs, inst, ["X", "Y"])) == {"X"}


def test_self_report_stops_while_an_attempt_remains():
    inst = P.load_instrument("ipip50")
    recs = [ipip_rec("X", 1, True, inst)] + [ipip_rec("Y", k, False, inst) for k in range(1, 6)]  # a 6th is due
    with pytest.raises(SystemExit):
        labels.self_report(recs, inst, ["X", "Y"])


def test_ipip_summary_counts():
    inst = P.load_instrument("ipip50")
    recs = ([ipip_rec("A", 1, True, inst)] + [ipip_rec("B", k, False, inst) for k in (1, 2, 3)]
            + [ipip_rec("B", 4, True, inst)] + [ipip_rec("C", k, False, inst) for k in range(1, 7)]
            + [ipip_rec("D", 1, False, inst), ipip_rec("D", 2, True, inst)])
    assert labels.ipip_summary(recs, ["A", "B", "C", "D"]) == {"n": 4, "cap": 6, "valid_1_3": 2, "valid_4_6": 1,
                                                                "missing": ["C"]}
