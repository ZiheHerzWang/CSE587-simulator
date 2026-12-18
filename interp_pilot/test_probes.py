import numpy as np

import probes


def signal(n=600, p=40, seed=0, noise=0.1):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    w = rng.normal(size=p)
    return X, X @ w + noise * rng.normal(size=n)


def test_ridge_recovers_linear_signal():
    X, y = signal()
    pred = probes.fit_predict(X[:500], y[:500], X[500:], [1e-2])[0]
    assert np.corrcoef(pred, y[500:])[0, 1] > 0.95


def test_groups_never_split():
    groups = np.repeat(np.arange(23), 7)
    f = probes.folds(groups, 5, seed=0)
    for g in np.unique(groups):
        assert len(set(f[groups == g])) == 1
    assert set(f) == set(range(5))
    assert np.array_equal(f, probes.folds(groups, 5, seed=0))


def test_standardization_uses_train_fold_only():
    X, y = signal(n=200, p=5)
    Xte = X[150:] + 1000.0  # a shifted test block must not move the training statistics
    a = probes.fit_predict(X[:150], y[:150], Xte, [1.0])[0]
    mu, sd = X[:150].mean(0), X[:150].std(0)
    Z, Zte = (X[:150] - mu) / sd, (Xte - mu) / sd
    w = np.linalg.solve(Z.T @ Z + 1.0 * np.eye(5), Z.T @ (y[:150] - y[:150].mean()))
    assert np.allclose(a, Zte @ w + y[:150].mean(), rtol=1e-4, atol=1e-3)


def test_control_constant_within_cell():
    cells = ["a", "a", "b", "c", "c", "c", "d"]
    level = {"a": 10.0, "b": 20.0, "c": 30.0, "d": 40.0}
    y = probes.control_labels(cells, level, seed=3)
    assert y[0] == y[1] and y[3] == y[4] == y[5]
    assert sorted({y[0], y[2], y[3], y[6]}) == [10.0, 20.0, 30.0, 40.0]


def test_nested_cv_ignores_rows_outside_training():
    X, y = signal(n=300, p=20)
    groups = np.repeat(np.arange(30), 10)
    a = probes.nested_cv(X, y, groups, seed=0)
    b = probes.nested_cv(X.copy(), y.copy(), groups, seed=0)
    assert np.array_equal(a["pred"], b["pred"]) and a["lams"] == b["lams"]
    assert len(a["lams"]) == 5


def test_final_fit_ignores_other_splits():
    X, y = signal(n=300, p=20)
    groups = np.repeat(np.arange(30), 10)
    train = np.arange(300) < 200
    f1 = probes.final_fit(X, y, groups, train)
    X2 = X.copy()
    X2[~train] = 99.0  # changing non-training rows changes their predictions only
    f2 = probes.final_fit(X2, y, groups, train)
    assert f1["lam"] == f2["lam"] and np.allclose(f1["w_raw"], f2["w_raw"])


def test_direction_in_raw_space():
    X, y = signal(n=300, p=20)
    f = probes.final_fit(X, y, np.repeat(np.arange(30), 10), np.ones(300, bool))
    assert np.allclose(X @ f["w_raw"] + f["b_raw"], f["pred"], rtol=1e-3, atol=1e-2)


def synthetic_unit(seed=0):
    rng = np.random.default_rng(seed)
    cells = np.repeat([f"c{i}" for i in range(12)], 10)
    level = {f"c{i}": float(5 + 8 * i) for i in range(12)}
    prof = np.array([f"p{i // 2}" for i in range(120)])
    direction = rng.normal(size=30)
    y = np.array([level[c] for c in cells])
    X = np.outer(y - y.mean(), direction) / 40 + rng.normal(size=(120, 30))
    train = np.arange(120) < 100
    return X, y, cells, prof, train


def test_run_unit_shapes_and_isolation():
    X, y, cells, prof, train = synthetic_unit()
    a = probes.run_unit(X, y, cells, prof, train, controls=3)
    assert a["E1"].shape == (100, 4) and a["E2"].shape == (100, 4) and a["final_pred"].shape == (120,)
    X2 = X.copy()
    X2[~train] += 50.0  # probe-val / test rows: must not change anything fitted or chosen
    b = probes.run_unit(X2, y, cells, prof, train, controls=3)
    for k in ("E1", "E2", "w_raw"):
        assert np.allclose(a[k], b[k])
    assert a["E1_lams"] == b["E1_lams"] and a["E2_lams"] == b["E2_lams"] and a["final_lam"] == b["final_lam"]


def test_run_unit_skips_rows_without_label_only_by_design():
    X, y, cells, prof, train = synthetic_unit()
    y = y.copy()
    y[:10] = np.nan  # e.g. omitted domains: these rows have no target and are not training rows
    a = probes.run_unit(X, y, cells, prof, train, controls=0)
    assert a["rows"].tolist() == list(range(10, 100))


def test_tfidf_unit_deterministic():
    texts = [f"you {w} the plan and keep it {w}" for w in ("always", "never", "often", "rarely")] * 30
    y = np.array([90.0, 10.0, 70.0, 30.0] * 30)
    cells = np.array([f"c{i % 4}_{i // 40}" for i in range(120)])
    prof = np.array([f"p{i}" for i in range(120)])
    train = np.arange(120) < 100
    a, b = (probes.tfidf_unit(texts, y, cells, prof, train) for _ in range(2))
    assert np.array_equal(a["E2"], b["E2"]) and a["final_pred"].shape == (120,)


def test_unit_list():
    units = probes.unit_list(33, 17)
    assert len(units) == 33 * 5 + 17 * 3 + 4 == 220  # P_end, word-end and S1B families (user, 2026-11-28)
    assert len({u["name"] for u in units}) == len(units)


def test_domain_vectors():
    table = [{"profile": "X", "split": "probe_train", "t": {"C": 20.0}, "a": {"C": 33.0}, "cell": {"C": ("L2", "A")}},
             {"profile": "Y", "split": "probe_val", "t": {"C": None}, "a": {}, "cell": {"C": None}}]
    v = probes.domain_vectors(table, "C", "t")
    assert v["y"][0] == 20.0 and np.isnan(v["y"][1])
    assert v["cell"].tolist() == ["C:L2A", "C:none"] and v["train"].tolist() == [True, False]
    assert probes.domain_vectors(table, "C", "a")["y"][0] == 33.0


def test_alignment_stops_on_mismatch():
    import pytest
    probes.check_alignment([{"id": "a"}, {"id": "b"}], [{"id": "a"}, {"id": "b"}], "id")
    with pytest.raises(SystemExit):
        probes.check_alignment([{"id": "a"}, {"id": "b"}], [{"id": "b"}, {"id": "a"}], "id")


def test_primal_and_dual_agree():
    rng = np.random.default_rng(5)
    X, y = rng.normal(size=(60, 50)), rng.normal(size=60)
    Xte = rng.normal(size=(10, 50))
    assert not probes.Ridge(X[:40], y[:40]).primal and probes.Ridge(X, y).primal  # dual when n < p
    a = probes.Ridge(X[:45], y[:45])  # n 45 < p 50: dual form
    for lam in (1.0, 100.0):
        Z = (X[:45] - X[:45].mean(0)) / X[:45].std(0)
        w = np.linalg.solve(Z.T @ Z + lam * np.eye(50), Z.T @ (y[:45] - y[:45].mean()))
        want = ((Xte - X[:45].mean(0)) / X[:45].std(0)) @ w + y[:45].mean()
        assert np.allclose(a.predict(Xte, lam)[:, 0], want, rtol=1e-3, atol=1e-3)
    p = probes.Ridge(X, y)
    Z = (X - X.mean(0)) / X.std(0)
    w = np.linalg.solve(Z.T @ Z + 10.0 * np.eye(50), Z.T @ (y - y.mean()))
    assert np.allclose(p.predict(Xte, 10.0)[:, 0], ((Xte - X.mean(0)) / X.std(0)) @ w + y.mean(), rtol=1e-3, atol=1e-3)


def pend_data(n=40, seed=0):
    """A minimal data dict for the P_end families: 40 profiles, half of them merged for every domain."""
    rng = np.random.default_rng(seed)
    cells = [("L4", "A"), ("L2", "A"), ("M", "A"), ("H2", "A"), ("H4", "A")]
    reading = [{"profile": f"T{i:04d}", "split": "probe_train" if i < 30 else "probe_val",
                "t": {d: float(10 + 20 * (i % 5)) for d in "OCEAN"}, "cell": {d: cells[i % 5] for d in "OCEAN"}}
               for i in range(n)]
    arrays = {k: rng.normal(size=(n, 5, 2, 6)).astype(np.float16)
              for k in ("reading_pend", "acting_pend", "reading_pend_word", "acting_pend_word")}
    seqs = [{"kind": "reading", "prow": i, "pend_merged": {d: i % 2 == 0 for d in "OCEAN"}} for i in range(n)]
    return {"reading": reading, "arrays": arrays, "reading_seqs": seqs, "acting": [], "tokval": {}}


def test_s1b_trains_only_on_unmerged_rows():
    data = pend_data()
    out = probes.compute({"probe": "reading_pend_s1b", "layer": 0}, data, {})
    for d in "OCEAN":
        rows = out[f"{d}_rows"].tolist()
        assert rows and all(i % 2 == 1 and i < 30 for i in rows)  # non-merged probe-train rows only
    full = probes.compute({"probe": "reading_pend", "layer": 0}, data, {})
    assert full["O_rows"].tolist() == list(range(30))  # the primary probe trains on every training row


def test_word_end_family_reads_word_end_arrays():
    data = pend_data()
    a = probes.compute({"probe": "reading_pend_word", "layer": 1}, data, {})
    data["arrays"]["reading_pend_word"] = data["arrays"]["reading_pend_word"] * 0 + 1  # constant: no signal left
    b = probes.compute({"probe": "reading_pend_word", "layer": 1}, data, {})
    assert not np.allclose(a["O_final_pred"], b["O_final_pred"])
    assert a["O_transfer_pred"].shape == (40,)


def test_unit_saves_control_labels():
    X, y, cells, prof, train = synthetic_unit()
    a = probes.run_unit(X, y, cells, prof, train, controls=3)
    assert a["Ylab"].shape == (100, 4) and np.array_equal(a["Ylab"][:, 0], a["y"])


def test_control_labels_are_derangements():
    cells = [f"c{i}" for i in range(11) for _ in range(3)]
    level = {f"c{i}": float(i) for i in range(11)}
    for seed in range(20):
        y = probes.control_labels(cells, level, seed)
        assert all(y[k] != level[c] for k, c in enumerate(cells))  # "another cell's level" (approved wording)


def test_embedding_features_loaded_once(monkeypatch):
    data = pend_data()
    data["reading_seqs"] = [s | {"span_tokens": {d: [0, 0] for d in "OCEAN"}, "ids": [1]} for s in data["reading_seqs"]]
    data["paragraphs"] = None
    calls = []
    monkeypatch.setattr(probes, "embedding_features",
                        lambda data: calls.append(1) or {d: np.random.default_rng(0).normal(size=(40, 6)) for d in "OCEAN"})
    probes.compute({"probe": "embed", "layer": None}, data, {})
    assert len(calls) == 1


def test_config_hashes_label_and_text_inputs():
    names = {p.name for p in probes.config_inputs()}
    for f in ("targets.json", "profiles_pull.json", "profiles_train.json", "scenes.json", "scenes_train.json",
              "prompts.py", "calib.py", "audit.py", "reply_qwen.jsonl", "a0_story_olmo.jsonl", "tokens.jsonl"):
        assert f in names, f


def test_ridge_is_float64():
    import torch
    X, y = signal(n=50, p=5)
    assert probes.Ridge(X, y).Z.dtype == torch.float64  # D6


def test_shared_e1_matches_per_domain():
    """D5: sharing E1 decompositions across domains must not change any output."""
    rng = np.random.default_rng(7)
    X, _ = signal(n=150, p=12)
    prof = np.array([f"p{i // 3}" for i in range(150)])
    train = np.arange(150) < 120
    ys, cells = {}, {}
    for d in "OCEAN":
        cell = np.array([f"{d}{rng.integers(0, 10)}" for _ in range(150)])
        level = {c: float(rng.uniform(5, 95)) for c in set(cell.tolist())}
        ys[d] = np.array([level[c] for c in cell]) + rng.normal(size=150)
        cells[d] = cell
    shared = probes.run_units_shared(X, ys, cells, prof, train, controls=3)
    for d in "OCEAN":
        solo = probes.run_unit(X, ys[d], cells[d], prof, train, controls=3)
        for k in ("E1", "E2", "final_pred", "w_raw", "Ylab", "y", "rows"):
            assert np.allclose(shared[d][k], solo[k], rtol=1e-8, atol=1e-8), (d, k)
        for k in ("E1_lams", "E2_lams", "final_lam"):
            assert shared[d][k] == solo[k], (d, k)
        assert abs(shared[d]["b_raw"] - solo["b_raw"]) < 1e-8


def test_nonfinite_units(tmp_path):
    (tmp_path / "units").mkdir()
    np.savez(tmp_path / "units" / "u0.npz", a=np.ones(3), names=np.array(["x"]))
    np.savez(tmp_path / "units" / "u1.npz", a=np.array([1.0, np.nan]))
    assert probes.nonfinite_units(tmp_path, [{"name": "u0"}, {"name": "u1"}]) == ["u1"]


def test_run_config_records_code_inputs_and_device(tmp_path, monkeypatch):
    f = tmp_path / "input.json"
    f.write_text("{}")
    monkeypatch.setattr(probes, "config_inputs", lambda run: [f])
    cfg = probes.run_config(tmp_path / "run_a", "NVIDIA A100")
    assert cfg["acts_run"] == "run_a" and cfg["device"] == "NVIDIA A100" and cfg["controls"] == probes.CONTROLS
    assert set(cfg["code"]) >= {"probes.py", "acts.py"} and list(cfg["inputs"]) == [str(f)]
