import numpy as np
import pytest

import report_a123 as R


def test_a2_verdict_rules():
    assert R.a2_verdict(5, 40, 0, "high", True) == "H1"
    assert R.a2_verdict(25, 40, 0, "high", True) == "H2"
    assert R.a2_verdict(10, 40, -10, "high", True) == "mixed: control band compressed"  # D2 (a)
    assert R.a2_verdict(5, 40, 0, "high", False) == "no valid transfer"
    assert R.a2_verdict(-5, -47, 0, "low", True) == "H1"  # high-N pulled down: signs aligned with the pull
    assert R.a2_verdict(-25, -47, 0, "low", True) == "H2"


def test_cluster_bootstrap_resamples_cells():
    rng = np.random.default_rng(0)
    cells = np.repeat(["a", "b", "c", "d"], 250)
    profs = np.array([f"p{i}" for i in range(1000)])
    shift = {"a": -30.0, "b": -10.0, "c": 10.0, "d": 30.0}
    x = np.array([shift[c] for c in cells]) + rng.normal(size=1000)
    lo, hi = R.cluster_ci(lambda idx: float(x[idx].mean()), cells, profs, n=300, seed=0)
    assert hi - lo > 10  # four clusters, not 1,000 independent rows
    assert (lo, hi) == R.cluster_ci(lambda idx: float(x[idx].mean()), cells, profs, n=300, seed=0)


def test_cell_level_r():
    y = np.array([10, 10, 50, 50, 90, 90.0])
    pred = np.array([12, 8, 49, 51, 88, 92.0])
    r, n = R.cell_level_r(pred, y, np.array(["a", "a", "b", "b", "c", "c"]))
    assert n == 3 and r > 0.99


def test_partial_r_removes_target():
    rng = np.random.default_rng(1)
    t = rng.uniform(0, 100, 500)
    noise = rng.normal(size=500)
    a = t + 5 * noise
    readout = t + 5 * noise  # shares the non-target part with a
    assert R.partial_r(readout, a, t) > 0.95
    assert abs(R.partial_r(t + rng.normal(size=500), a, t)) < 0.15


def test_metrics_are_per_domain():
    y = np.array([10, 20, 30, 40.0])
    m = R.metrics(np.array([12, 18, 33, 41.0]), y)
    assert set(m) == {"pearson", "spearman", "mae"}


def test_probe_effect_summary():
    orig = np.array([10.0, 20.0, 30.0])
    retok = np.array([10.5, 20.0, 29.0])
    s = R.probe_effect(orig, retok)
    assert s["max"] == 1.0 and abs(s["mean"] - 0.5) < 1e-12


def test_report_stops_on_incomplete(tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    with pytest.raises(SystemExit):
        R.main()


def test_mean_baseline_reports_mae_only():
    y = np.array([10.0, 30.0, 50.0, 70.0])
    ps = {"E1": (np.array([40.0, 41.0, 39.0, 40.0]), y, np.array(list("abcd")), np.array(list("pqrs")))}
    text, rows = R.baseline_line("mean", "C", ps)
    assert "MAE" in text and "r " not in text and "rho" not in text
    assert np.isnan(rows[0][4]) and np.isnan(rows[0][5])  # no correlation is recorded for the mean baseline
    text, _ = R.baseline_line("tfidf", "C", ps)
    assert "r " in text


def test_band_dict_is_rounded():
    assert R.fmt_bands({"low": 45.90277, "high": -19.96}) == "high -20.0, low +45.9"


def test_small_label():
    assert "small" in R.small_label(29, 10) and "small" in R.small_label(30, 4)
    assert R.small_label(30, 5) == ""


def test_restrict_keeps_only_selected_rows():
    pops = {"E2": (np.arange(6.0), np.arange(6.0) * 2, np.array(list("aabbcc")), np.array(list("pqrstu")))}
    keep = {"E2": np.array([True, False, True, False, True, True])}
    out = R.restrict(pops, keep)
    assert out["E2"][0].tolist() == [0.0, 2.0, 4.0, 5.0] and out["E2"][2].tolist() == ["a", "b", "c", "c"]


def test_subgroup_line_reports_counts_and_label():
    y = np.array([10.0, 20, 30, 40, 50, 60])
    line = R.subgroup_line("order 2", y + 1, y, np.array(list("aabbcc")), np.array(list("pqrstu")))
    assert "n_rows 6" in line and "n_cells 3" in line and "small: descriptive only" in line


def test_selectivity_uses_control_labels():
    """Review C1: a probe that only knows which text is present must get selectivity near 0."""
    import probes
    rng = np.random.default_rng(2)
    cells = np.repeat([f"c{i}" for i in range(12)], 20)
    prof = np.array([f"p{i}" for i in range(240)])
    level = {f"c{i}": float(5 + 8 * i) for i in range(12)}
    y = np.array([level[c] for c in cells])
    X = np.eye(12)[np.repeat(np.arange(12), 20)] + 0.01 * rng.normal(size=(240, 12))  # text identity only
    u = probes.run_unit(X, y, cells, prof, np.ones(240, bool), controls=5)
    real, ctrl = R.control_scores(u["E1"], u["Ylab"])
    assert real > 0.95 and abs(real - np.mean(ctrl)) < 0.1


def test_within_cell_r():
    rng = np.random.default_rng(3)
    cells = np.repeat(list("abcdef"), 50)
    shift = {c: 20.0 * i for i, c in enumerate("abcdef")}
    common = rng.normal(size=300)
    x = np.array([shift[c] for c in cells]) + common
    z = np.array([shift[c] for c in cells]) + common + 0.1 * rng.normal(size=300)
    assert R.within_cell_r(x, z, cells) > 0.95
    assert abs(R.within_cell_r(np.array([shift[c] for c in cells]) + rng.normal(size=300), z, cells)) < 0.2


def test_best_layer_reports_undefined_layers():
    assert R.best_layer([0.1, 0.5, float("nan"), 0.3]) == (1, [2])


def test_transfer_status_untested():
    assert R.transfer_status([]) == "untested (no P_end layer in the band)"
    assert R.transfer_status([(0.9, 1.0), (0.85, -2.0)]) == "valid"
    assert R.transfer_status([(0.9, 8.0), (0.9, -8.0)]) == "not valid"  # per-layer |delta|, no sign cancellation


def test_a2_verdict_user_rules_d2():
    assert R.a2_verdict(-25, 54, 0, "high", True) == "mixed"  # (b) |delta| > 10 in the opposite direction is not H1
    assert R.a2_verdict(5, 8, 0, "high", True).startswith("pull magnitude insufficient")  # (c)
    assert R.a2_verdict(8, 14, 0, "high", True).startswith("mixed (both")  # H1 and H2 criteria overlap
    assert R.a2_verdict(5, 40, 0, None, True).startswith("undeterminable")  # (e) O: no control band
    assert R.a2_verdict(5, 40, -5.0, "high", True) == "H1" and R.a2_verdict(5, 40, -5.01, "high", True) != "H1"  # (a) > 5


def test_small_label_acting_counts_profiles():
    assert "small" in R.small_label(400, 10, n_profiles=12, context="acting")  # D4: 30 independent profiles
    assert R.small_label(400, 10, n_profiles=30, context="acting") == ""
    assert "small" in R.small_label(400, 4, n_profiles=60, context="acting")
    assert "small" in R.small_label(29, 10) and R.small_label(30, 5) == ""  # reading unchanged


def test_matched_direction_removes_scene_mix():
    rng = np.random.default_rng(4)
    p_dim = 20
    scene_fx = {s: rng.normal(size=p_dim) * 5 for s in "abc"}
    shell_fx = {h: rng.normal(size=p_dim) * 2 for h in ("Ethan", "Owen")}
    D = rng.normal(size=p_dim)
    rows, X = [], []
    for h in shell_fx:
        for sc in "abc":
            rows.append({"split": "default", "profile": f"D-{h}", "scene": sc, "shell": h})
            X.append(scene_fx[sc] + shell_fx[h] + D)
    for k in range(60):  # persona rows over-represent scene "a"
        sc = "a" if k < 40 else ("b" if k < 50 else "c")
        h = "Ethan" if k % 2 else "Owen"
        rows.append({"split": "probe_train", "profile": f"T{k}", "scene": sc, "shell": h})
        X.append(scene_fx[sc] + shell_fx[h] + 0.1 * rng.normal(size=p_dim))
    X = np.array(X)
    pairs, unmatched, unused = R.matched_pairs(rows)
    assert len(pairs) == 60 and unmatched == [] and unused == []
    d = R.matched_direction(X, pairs)
    cos = d @ D / np.linalg.norm(d) / np.linalg.norm(D)
    naive = X[:6].mean(0) - X[6:].mean(0)
    assert cos > 0.99 and cos > naive @ D / np.linalg.norm(naive) / np.linalg.norm(D)


def test_demean_within():
    out = R.demean_within(np.array([1.0, 3.0, 10.0, 14.0]), np.array(list("aabb")))
    assert out.tolist() == [-1.0, 1.0, -2.0, 2.0]


def test_tokval_effect_rule_d3():
    orig = np.array([10.0, 20.0, 30.0, 40.0])
    retok = np.array([10.0, 20.0, 31.5, 40.0])
    v = R.tokval_effect(orig, retok, mismatched=np.array([False, False, True, False]))
    assert v["max_all"] == 1.5 and v["pass"] is False
    assert v["n_mismatched"] == 1 and v["max_mismatched"] == 1.5
    assert R.tokval_effect(orig, orig, np.zeros(4, bool))["pass"] is True
