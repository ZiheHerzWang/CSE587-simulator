import a0_report
import prompts as P

CELLS = P.load_json("train/targets.json")["cells"]
X = {"id": "X", "cells": {"O": ["L4", "A"], "C": ["H4", "A"], "E": None, "A": ["M", "A"], "N": ["L1", "A"]}}
Y = {"id": "Y", "cells": {"O": ["H4", "A"], "C": ["L4", "A"], "E": ["M", "A"], "A": ["H2", "A"], "N": ["H1", "A"]}}
Z = {"id": "Z", "cells": {"O": ["M", "A"], "C": ["M", "A"], "E": ["M", "A"], "A": ["M", "A"], "N": ["M", "A"]}}


def rec(pid, output):
    return {"id": f"story/{pid}", "kind": "story", "profile": pid, "split": "s", "valid": P.parse_judge(output) is not None,
            "output": output}


RECORDS = [rec("X", "O: 10\nC: 20\nE: 30\nA: 40\nN: 50"), rec("Y", "O: 90\nC: 80\nE: 70\nA: 60\nN: 50"),
           rec("Z", "I cannot rate this.")]


def t(d, cell):
    return CELLS[d][cell[0]][cell[1]]["target"]


def test_a0_table():
    table = a0_report.a0_table(RECORDS, [X, Y, Z], CELLS)
    o = table[("s", "O")]
    assert o["n"] == 2
    assert abs(o["bias"] - ((10 - t("O", X["cells"]["O"])) + (90 - t("O", Y["cells"]["O"]))) / 2) < 1e-9
    assert abs(o["mae"] - (abs(10 - t("O", X["cells"]["O"])) + abs(90 - t("O", Y["cells"]["O"]))) / 2) < 1e-9
    assert table[("s", "E")]["n"] == 1  # X omits E, Z is unparsable
    assert table[("all", "O")]["n"] == 2


def test_parse_rate():
    assert a0_report.parse_rate(RECORDS) == (2, 3)


def test_coverage_line():
    assert "700/760" in a0_report.coverage_line(700, 760) and "WARNING" in a0_report.coverage_line(700, 760)
    assert "WARNING" not in a0_report.coverage_line(760, 760)


def test_gate_verdict():
    ok = {("all", d): {"r": 0.9} for d in "OCEAN"}
    bad = ok | {("all", "C"): {"r": 0.5}}
    assert a0_report.gate_verdict(ok, 760, 760) == "PASS"
    assert a0_report.gate_verdict(bad, 760, 760) == "FAIL"
    assert a0_report.gate_verdict(ok, 759, 760) == "INCOMPLETE"
