"""Ridge probes, controls and baselines (PLAN2 Task 6, amendments 3, 4; user decisions 2026-11-28).

Core (this part has no knowledge of the data):
- Ridge in dual form on features standardized with the training rows' mean and SD only (constant features keep SD
  1); one eigendecomposition of the training Gram matrix serves every lambda and every label column.
- folds(): group k-fold; a group never spans two folds; seeded.
- nested_cv(): outer group folds give the reported predictions; in each outer training part, lambda is chosen by an
  inner group k-fold (mean Pearson r, ties to the larger lambda). Several label columns (the real one and the
  control tasks) share the decompositions, and each column gets its own lambda (a control is given its best fit,
  which makes selectivity conservative).
- final_fit(): lambda by group k-fold over the training rows, one fit on all of them, predictions for every row
  and the direction in raw residual-stream space (w_raw, b_raw) for plan 3.
- control_labels(): the group-level control task of Hewitt & Liang (2019): every cell gets another cell's level,
  the same for all its rows.
"""
import numpy as np
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"
LAMS = [10.0 ** k for k in range(0, 7)]


def _t(x):
    # float64 for every ridge operation (user decision D6, 2026-11-28): the stored states stay fp16, the fits do not
    return torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float64, device=DEV)


class Ridge:
    """Exact ridge in whichever form is smaller: primal (eigendecomposition of Z'Z, p x p) when there are fewer
    features than rows, dual (ZZ', n x n) otherwise. Both give the same coefficients."""

    def __init__(self, X, Y):
        X = _t(X)
        self.mu = X.mean(0)
        sd = X.std(0, unbiased=False)
        self.sd = torch.where(sd > 0, sd, torch.ones_like(sd))
        self.Z = (X - self.mu) / self.sd
        Y = _t(Y)
        self.Y = Y[:, None] if Y.ndim == 1 else Y  # [n, m]
        self.ym = self.Y.mean(0)
        self.primal = self.Z.shape[1] < self.Z.shape[0]
        s, self.E = torch.linalg.eigh(self.Z.T @ self.Z if self.primal else self.Z @ self.Z.T)
        self.s = s.clamp_min(0)
        Yc = self.Y - self.ym
        self.EtY = self.E.T @ (self.Z.T @ Yc if self.primal else Yc)

    def coef(self, lam):
        """Coefficients in standardized space, [p, m]; lam is a scalar or one value per column."""
        a = self.E @ (self.EtY / (self.s[:, None] + _t(lam)))
        return a if self.primal else self.Z.T @ a

    def predict(self, X, lam):
        return (((_t(X) - self.mu) / self.sd) @ self.coef(lam) + self.ym).cpu().numpy()  # [n_te, m]

    def raw(self, lam):
        w_raw = self.coef(lam) / self.sd[:, None]
        return w_raw.cpu().numpy(), (self.ym - self.mu @ w_raw).cpu().numpy()


def fit_predict(Xtr, ytr, Xte, lams):
    r = Ridge(Xtr, ytr)
    return np.stack([r.predict(Xte, lam)[:, 0] for lam in lams])


def folds(groups, k, seed=0):
    uniq = sorted(set(np.asarray(groups).tolist()))
    order = np.random.default_rng(seed).permutation(len(uniq))
    fold_of = {uniq[j]: i % k for i, j in enumerate(order)}
    return np.array([fold_of[g] for g in np.asarray(groups).tolist()])


def _r(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return -1.0  # a constant prediction carries no ranking; never the best choice
    return float(np.corrcoef(a, b)[0, 1])


def select_lambda(X, Y, groups, k, seed, lams=LAMS):
    """One lambda per label column of Y, by mean Pearson r over k group folds."""
    Y = np.asarray(Y, dtype=float)
    Y = Y[:, None] if Y.ndim == 1 else Y
    f = folds(groups, k, seed)
    score = np.zeros((len(lams), Y.shape[1]))
    for i in range(k):
        tr, te = f != i, f == i
        r = Ridge(X[tr], Y[tr])
        for li, lam in enumerate(lams):
            p = r.predict(X[te], lam)
            score[li] += [_r(p[:, c], Y[te, c]) for c in range(Y.shape[1])]
    best = [len(lams) - 1 - int(np.argmax(score[::-1, c])) for c in range(Y.shape[1])]  # ties go to larger lambda
    return [lams[b] for b in best]


def nested_cv(X, Y, groups, outer=5, inner=4, lams=LAMS, seed=0):
    """Outer group-fold predictions for every training row; lambda chosen inside each outer training part."""
    Y = np.asarray(Y, dtype=float)
    one = Y.ndim == 1
    Y = Y[:, None] if one else Y
    f = folds(groups, outer, seed)
    pred = np.zeros_like(Y)
    chosen = []
    for o in range(outer):
        tr, te = f != o, f == o
        lam = select_lambda(X[tr], Y[tr], np.asarray(groups)[tr], inner, seed + 1 + o, lams)
        pred[te] = Ridge(X[tr], Y[tr]).predict(X[te], np.array(lam))
        chosen.append(lam[0] if one else lam)
    return {"pred": pred[:, 0] if one else pred, "lams": chosen}


def final_fit(X, y, groups, train, k=5, lams=LAMS, seed=0):
    """Lambda by group k-fold on the training rows only; one fit on them; predictions and raw direction."""
    train = np.asarray(train, bool)
    lam = select_lambda(X[train], y[train], np.asarray(groups)[train], k, seed, lams)[0]
    r = Ridge(X[train], np.asarray(y, dtype=float)[train])
    w_raw, b_raw = r.raw(lam)
    return {"lam": lam, "pred": r.predict(X, lam)[:, 0], "w_raw": w_raw[:, 0], "b_raw": float(b_raw[0]),
            "mu": r.mu.cpu().numpy(), "sd": r.sd.cpu().numpy()}


def control_labels(cells, level, seed):
    """Every cell gets another cell's level (the approved wording), so no cell keeps its own: a seeded permutation
    redrawn until no cell maps to its own level."""
    import sys
    uniq = sorted(set(cells))
    rng = np.random.default_rng(seed)
    for _ in range(10000):
        perm = rng.permutation(len(uniq))
        if all(level[uniq[perm[i]]] != level[uniq[i]] for i in range(len(uniq))):
            break
    else:
        sys.exit("no control permutation without fixed points (too few distinct levels)")
    mapping = {uniq[i]: level[uniq[perm[i]]] for i in range(len(uniq))}
    return np.array([mapping[c] for c in cells], dtype=float)


# ---------- units: one probe (or baseline) at one layer, all five domains

PROBES = ("reading_dp", "acting_dp_read", "acting_r_read", "acting_dp_act", "acting_r_act")
BASELINES = ("mean", "length", "tfidf", "embed")
CONTROLS = 20
ALPHAS = [10.0 ** k for k in range(-3, 4)]  # sklearn Ridge on TF-IDF features (another feature scale)


def unit_list(n_states, n_pend):
    units = [{"name": f"{p}_L{l:02d}", "probe": p, "layer": l} for p in PROBES for l in range(n_states)]
    # P_end (primary), word-end (second sensitivity) and S1B (P_end refit on non-merged training rows) families,
    # all with the same protocol (user, 2026-11-28)
    units += [{"name": f"{p}_P{i:02d}", "probe": p, "layer": i}
              for p in ("reading_pend", "reading_pend_word", "reading_pend_s1b") for i in range(n_pend)]
    return units + [{"name": f"baseline_{b}", "probe": b, "layer": None} for b in BASELINES]


def run_unit(X, y, cell, prof, train, controls=CONTROLS, seed=0):
    """Training rows = train and labelled. E1: profile-grouped nested CV (seen text, new profile); E2: cell-grouped
    nested CV (unseen cell); columns = real task, then the control tasks. final: fit on all training rows."""
    y = np.asarray(y, dtype=float)
    cell, prof = np.asarray(cell), np.asarray(prof)
    has = ~np.isnan(y)
    tr = np.asarray(train, bool) & has
    rows = np.where(tr)[0]
    Xtr, ytr, ctr = np.asarray(X[rows], dtype=np.float64), y[rows], cell[rows]
    level = {c: float(ytr[ctr == c].mean()) for c in set(ctr.tolist())}
    Y = np.column_stack([ytr] + [control_labels(ctr.tolist(), level, s) for s in range(controls)])
    e1, e2 = nested_cv(Xtr, Y, prof[rows], seed=seed), nested_cv(Xtr, Y, ctr, seed=seed)
    fin = final_fit(np.asarray(X, dtype=np.float64), np.where(has, y, 0.0), cell, tr, seed=seed)
    return {"rows": rows, "y": ytr, "Ylab": Y, "E1": e1["pred"], "E1_lams": e1["lams"], "E2": e2["pred"], "E2_lams": e2["lams"],
            "final_lam": fin["lam"], "final_pred": fin["pred"], "w_raw": fin["w_raw"], "b_raw": fin["b_raw"]}


SHARED = ("reading_dp", "acting_dp_read", "acting_r_read")  # D5: one feature matrix, identical rows for all domains


def run_units_shared(X, ys, cells, prof, train, controls=CONTROLS, seed=0):
    """run_unit for the five domains at once where the feature matrix, rows, preprocessing and CV folds are
    identical (user decision D5): the E1 (profile-grouped) nested CV and the final full fit share one set of
    decompositions; E2 folds and the final lambda search are cell-grouped and stay per domain. Outputs equal
    run_unit's (test_shared_e1_matches_per_domain)."""
    import sys
    prof = np.asarray(prof)
    trs = {d: np.asarray(train, bool) & ~np.isnan(np.asarray(ys[d], dtype=float)) for d in ys}
    first = next(iter(trs.values()))
    if any(not np.array_equal(first, t) for t in trs.values()):
        sys.exit("shared decompositions need identical training rows for every domain; they differ here")
    rows = np.where(first)[0]
    Xtr = np.asarray(X[rows], dtype=np.float64)
    cols, Y = {}, []
    for d in ys:
        y = np.asarray(ys[d], dtype=float)[rows]
        c = np.asarray(cells[d])[rows]
        level = {k: float(y[c == k].mean()) for k in set(c.tolist())}
        block = [y] + [control_labels(c.tolist(), level, s_) for s_ in range(controls)]
        cols[d] = slice(len(Y), len(Y) + len(block))
        Y += block
    Y = np.column_stack(Y)
    e1 = nested_cv(Xtr, Y, prof[rows], seed=seed)
    lam_final = {d: select_lambda(Xtr, np.asarray(ys[d], dtype=float)[rows], np.asarray(cells[d])[rows], 5, seed)[0]
                 for d in ys}
    full = Ridge(Xtr, np.column_stack([np.asarray(ys[d], dtype=float)[rows] for d in ys]))
    lam_vec = np.array([lam_final[d] for d in ys])
    w_all, b_all = full.raw(lam_vec)
    pred_all = full.predict(np.asarray(X, dtype=np.float64), lam_vec)
    out = {}
    for j, d in enumerate(ys):
        sl = cols[d]
        e2 = nested_cv(Xtr, Y[:, sl], np.asarray(cells[d])[rows], seed=seed)
        out[d] = {"rows": rows, "y": Y[:, sl.start], "Ylab": Y[:, sl], "E1": e1["pred"][:, sl],
                  "E1_lams": [fold[sl] for fold in e1["lams"]], "E2": e2["pred"], "E2_lams": e2["lams"],
                  "final_lam": lam_final[d], "final_pred": pred_all[:, j], "w_raw": w_all[:, j], "b_raw": float(b_all[j])}
    return out


def _tfidf_pred(tr_texts, ytr, te_texts, alpha):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge as SkRidge
    vec = TfidfVectorizer(ngram_range=(1, 2)).fit(tr_texts)  # vocabulary and idf from the training part only
    return SkRidge(alpha=alpha).fit(vec.transform(tr_texts), ytr).predict(vec.transform(te_texts))


def _tfidf_select(texts, y, groups, k, seed):
    f = folds(groups, k, seed)
    score = np.zeros(len(ALPHAS))
    for i in range(k):
        tr, te = f != i, f == i
        for ai, a in enumerate(ALPHAS):
            score[ai] += _r(_tfidf_pred(texts[tr], y[tr], texts[te], a), y[te])
    return ALPHAS[len(ALPHAS) - 1 - int(np.argmax(score[::-1]))]


def tfidf_unit(texts, y, cell, prof, train, seed=0, outer=5, inner=4):
    texts, y, cell, prof = np.asarray(texts, dtype=object), np.asarray(y, dtype=float), np.asarray(cell), np.asarray(prof)
    tr = np.asarray(train, bool) & ~np.isnan(y)
    rows = np.where(tr)[0]
    out = {"rows": rows, "y": y[rows]}
    for name, groups in (("E1", prof[rows]), ("E2", cell[rows])):
        f = folds(groups, outer, seed)
        pred, lams = np.zeros(len(rows)), []
        for o in range(outer):
            a, b = f != o, f == o
            alpha = _tfidf_select(texts[rows][a], y[rows][a], groups[a], inner, seed + 1 + o)
            pred[b] = _tfidf_pred(texts[rows][a], y[rows][a], texts[rows][b], alpha)
            lams.append(alpha)
        out[name], out[f"{name}_lams"] = pred[:, None], lams
    alpha = _tfidf_select(texts[rows], y[rows], cell[rows], outer, seed)
    out["final_lam"], out["final_pred"] = alpha, _tfidf_pred(texts[rows], y[rows], texts, alpha)
    return out


def mean_unit(y, cell, prof, train, seed=0, outer=5):
    y, cell, prof = np.asarray(y, dtype=float), np.asarray(cell), np.asarray(prof)
    tr = np.asarray(train, bool) & ~np.isnan(y)
    rows = np.where(tr)[0]
    out = {"rows": rows, "y": y[rows], "final_pred": np.full(len(y), y[rows].mean())}
    for name, groups in (("E1", prof[rows]), ("E2", cell[rows])):
        f = folds(groups, outer, seed)
        out[name] = np.array([y[rows][f != f[i]].mean() for i in range(len(rows))])[:, None]
    return out


# ---------- data assembly and the job

def domain_vectors(table, d, target):
    """Label, cell group, profile group and training mask for domain d; target "t" (story reading) or "a"
    (behaviour, aimed rows only). Rows without a label get NaN and are never fitted or scored for d."""
    y = np.array([np.nan if (target == "t" and r["t"][d] is None) or (target == "a" and d not in r["a"])
                  else (r["t"][d] if target == "t" else r["a"][d]) for r in table], dtype=float)
    cell = np.array([f"{d}:{''.join(r['cell'][d])}" if r["cell"][d] else f"{d}:none" for r in table])
    return {"y": y, "cell": cell, "prof": np.array([r["profile"] for r in table]),
            "train": np.array([r["split"] == "probe_train" for r in table])}


def check_alignment(index, table, key):
    a, b = [r[key] for r in index], [r[key] for r in table]
    if a != b:
        first = next(i for i, (x, z) in enumerate(zip(a, b)) if x != z) if len(a) == len(b) else min(len(a), len(b))
        import sys
        sys.exit(f"activation index and label table disagree at row {first} ({len(a)} vs {len(b)} rows); stop")


def complete_run(root):
    """The single COMPLETE run under root, after re-checking every file hash its manifest records."""
    import sys
    import provenance
    runs = [p for p in sorted(root.glob("run_*")) if provenance.is_complete(p)]
    if len(runs) != 1:
        sys.exit(f"expected exactly one COMPLETE run under {root}, found {[p.name for p in runs]}")
    provenance.verify_manifest(runs[0])
    return runs[0]


def config_inputs(acts_run=None):
    """Every file the labels, texts and states of the probes come from (hashed into the run config)."""
    import config
    import prompts as P
    acts_run = acts_run or config.RESULTS / "acts" / "run_unknown"
    return ([config.RESULTS / f for f in ("reply_qwen.jsonl", "a0_story_olmo.jsonl", "tokval/states.npz", "tokval/report.txt")]
            + [acts_run / f for f in ("manifest.json", "tokens.jsonl", "index_acting.jsonl", "index_profiles.jsonl")]
            + [P.HERE / f for f in ("train/targets.json", "profiles_pull.json", "train/profiles_train.json", "scenes.json",
                                    "scenes_train.json", "prompts.py", "calib.py")]
            + sorted(P.PARAGRAPH_DIR.glob("[OCEAN].json")) + sorted(P.PARAGRAPH_V2.glob("[OCEAN].json"))
            + [config.HERE / "audit.py"])


def load_data():
    import json
    import sys
    import config
    import labels
    import prompts as P
    run = complete_run(config.RESULTS / "acts")
    acting, reading = labels.load_acting(), labels.load_reading()
    check_alignment([json.loads(l) for l in (run / "index_acting.jsonl").open()], acting, "id")
    check_alignment([json.loads(l) for l in (run / "index_profiles.jsonl").open()], reading, "profile")
    report = config.RESULTS / "tokval" / "report.txt"
    if not report.read_text().startswith("Token-reconstruction check (PLAN2 Task 1). Gate: PASS"):
        sys.exit("tokval did not pass; probes wait for the user's decision")
    seqs = [json.loads(l) for l in (run / "tokens.jsonl").open()]
    reading_seqs = sorted((s for s in seqs if s["kind"] == "reading"), key=lambda s: s["prow"])
    arrays = {n: np.load(run / f"{n}.npy", mmap_mode="r")
              for n in ("acting_dp", "acting_r", "acting_pend", "reading_dp", "reading_pend", "acting_pend_word",
                        "reading_pend_word")}
    return {"run": run, "acting": acting, "reading": reading, "reading_seqs": reading_seqs, "arrays": arrays,
            "tokval": dict(np.load(config.RESULTS / "tokval" / "states.npz")), "paragraphs": P.load_paragraphs()}


def embedding_features(data):
    """Mean layer-0 (input) embedding over each domain's paragraph tokens: context-free lexical semantics."""
    import json
    import config
    import prompts as P
    from safetensors import safe_open
    index = json.loads((config.OLMO / "model.safetensors.index.json").read_text())
    with safe_open(str(config.OLMO / index["weight_map"]["model.embed_tokens.weight"]), framework="pt") as f:
        emb = f.get_tensor("model.embed_tokens.weight").float()
    out = {}
    for di, d in enumerate(P.DOMAINS):
        feats = np.zeros((len(data["reading_seqs"]), emb.shape[1]), dtype=np.float32)
        for i, s in enumerate(data["reading_seqs"]):
            if d in s["span_tokens"]:
                a, b = s["span_tokens"][d]
                feats[i] = emb[s["ids"][a: b + 1]].mean(0).numpy()
        out[d] = feats
    return out


def compute(unit, data, cache):
    import prompts as P
    A, out = data["arrays"], {}
    tv = data["tokval"]
    for di, d in enumerate(P.DOMAINS):
        p, l = unit["probe"], unit["layer"]
        if p in ("mean", "length", "tfidf", "embed"):
            v = domain_vectors(data["reading"], d, "t")
            if p == "mean":
                res = mean_unit(v["y"], v["cell"], v["prof"], v["train"])
            elif p == "tfidf":
                texts = [P.trait_text(d, r["cell"][d], data["paragraphs"]) if r["cell"][d] else "" for r in data["reading"]]
                res = tfidf_unit(texts, v["y"], v["cell"], v["prof"], v["train"])
            else:
                if p == "length":
                    X = np.array([[s["span_tokens"][e][1] - s["span_tokens"][e][0] + 1 if e in s["span_tokens"] else 0
                                   for e in P.DOMAINS] for s in data["reading_seqs"]], dtype=np.float32)
                else:
                    if "embed" not in cache:  # load the 0.8 GB embedding matrix once, not once per domain
                        cache["embed"] = embedding_features(data)
                    X = cache["embed"][d]
                res = run_unit(X, v["y"], v["cell"], v["prof"], v["train"], controls=0)
        elif p in SHARED:
            if "shared" not in cache or cache["shared"][0] != (p, l):
                table = data["reading"] if p == "reading_dp" else data["acting"]
                vs = {e: domain_vectors(table, e, "t") for e in P.DOMAINS}
                X = A["reading_dp" if p == "reading_dp" else ("acting_dp" if "_dp_" in p else "acting_r")][:, l]
                cache["shared"] = ((p, l), run_units_shared(X, {e: vs[e]["y"] for e in P.DOMAINS},
                                                            {e: vs[e]["cell"] for e in P.DOMAINS},
                                                            vs[P.DOMAINS[0]]["prof"], vs[P.DOMAINS[0]]["train"]))
            res = dict(cache["shared"][1][d])
            if p == "reading_dp":  # A2 transfer: the reading probe applied, frozen, to the acting-context states
                res["transfer_pred"] = np.asarray(A["acting_dp"][:, l], dtype=np.float64) @ res["w_raw"] + res["b_raw"]
            src = "dp" if "_dp" in p else "r"
            res["tok_orig"] = tv[f"{src}_orig"][:, l].astype(np.float64) @ res["w_raw"] + res["b_raw"]
            res["tok_retok"] = tv[f"{src}_retok"][:, l].astype(np.float64) @ res["w_raw"] + res["b_raw"]
        else:
            table = data["reading"] if p.startswith("reading") else data["acting"]
            v = domain_vectors(table, d, "a" if p.endswith("_act") else "t")
            train = v["train"]
            if p.startswith("reading_pend"):
                src = "_word" if p == "reading_pend_word" else ""
                X, T = A[f"reading_pend{src}"][:, di, l], A[f"acting_pend{src}"][:, di, l]
                if p == "reading_pend_s1b":  # S1B: train on rows whose P_end token is not boundary-merged
                    train = train & ~np.array([s["pend_merged"].get(d, False) for s in data["reading_seqs"]])
            else:  # acting_dp_act, acting_r_act
                X, T = A["acting_dp" if "_dp_" in p else "acting_r"][:, l], None
            res = run_unit(X, v["y"], v["cell"], v["prof"], train)
            if T is not None:  # transfer: the reading probe applied, frozen, to the acting-context states
                res["transfer_pred"] = np.asarray(T, dtype=np.float64) @ res["w_raw"] + res["b_raw"]
            src = {"acting_dp_act": "dp", "acting_r_act": "r"}.get(p)
            if src:  # Task 6b: the same probe on tokval's original-id and re-tokenized states
                res["tok_orig"] = tv[f"{src}_orig"][:, l].astype(np.float64) @ res["w_raw"] + res["b_raw"]
                res["tok_retok"] = tv[f"{src}_retok"][:, l].astype(np.float64) @ res["w_raw"] + res["b_raw"]
        for k, val in res.items():
            out[f"{d}_{k}"] = np.asarray(val)
    return out


def write_outputs(run_dir, units):
    """fits.json (every chosen lambda, so grid-edge choices are visible) and the raw-space reading_dp directions for
    plan 3: w_raw [33, 5, 4096], b_raw [33, 5]."""
    import json
    import prompts as P
    fits = {}
    for u in units:
        z = np.load(run_dir / "units" / f"{u['name']}.npz")
        fits[u["name"]] = {d: {k: np.asarray(z[f"{d}_{k}"]).tolist() for k in ("final_lam", "E1_lams", "E2_lams")
                               if f"{d}_{k}" in z} for d in P.DOMAINS}
    (run_dir / "fits.json").write_text(json.dumps(fits, indent=1) + "\n")
    dp = [u for u in units if u["probe"] == "reading_dp"]
    w = np.stack([[np.load(run_dir / "units" / f"{u['name']}.npz")[f"{d}_w_raw"] for d in P.DOMAINS] for u in dp])
    b = np.array([[float(np.load(run_dir / "units" / f"{u['name']}.npz")[f"{d}_b_raw"]) for d in P.DOMAINS] for u in dp])
    np.savez(run_dir / "directions_reading_dp.npz", w_raw=w, b_raw=b)


def run_config(acts_run, device):
    """The probes run configuration (hashed into the run folder name; a resume must match it exactly)."""
    import config
    import provenance
    code = ("probes.py", "labels.py", "acts.py", "positions.py", "splits.py", "config.py", "provenance.py")
    return {"acts_run": acts_run.name,
            "code": {f: provenance.sha256_file(config.HERE / f) for f in code},
            "inputs": {str(p): provenance.sha256_file(p) for p in config_inputs(acts_run)},
            "lams": LAMS, "alphas": ALPHAS, "controls": CONTROLS, "outer": 5, "inner": 4, "seed": 0,
            "device": device,
            "packages": provenance.package_versions(("torch", "numpy", "scikit-learn", "scipy", "transformers"))}


def nonfinite_units(run_dir, units):
    """Units with a non-finite value in any saved numeric array, not only the predictions."""
    return [u["name"] for u in units
            if not all(np.all(np.isfinite(v)) for v in np.load(run_dir / "units" / f"{u['name']}.npz").values()
                       if np.issubdtype(v.dtype, np.number))]


def main():
    import argparse
    import os
    import sys
    import time
    import config
    import provenance
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deadline", type=float, help="epoch seconds: start no unit after deadline - 300")
    args = ap.parse_args()
    import run as runner
    import audit
    runner.set_cache_env()
    audit.audit()  # stops on held-out wording leakage before any fit
    data = load_data()
    cfg = run_config(data["run"], torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu")
    run_dir = config.RESULTS / "probes" / f"run_{provenance.config_hash(cfg)[:12]}"
    provenance.begin(run_dir, cfg)
    units = unit_list(data["arrays"]["reading_dp"].shape[1], data["arrays"]["reading_pend"].shape[2])
    (run_dir / "units").mkdir(exist_ok=True)
    cache, longest = {}, 0.0
    for u in units:
        path = run_dir / "units" / f"{u['name']}.npz"
        if path.exists():
            continue
        # start a unit only if it can finish: 5 minutes of margin, or 1.5x the longest unit seen in this job
        if args.deadline and time.time() > args.deadline - max(300.0, 1.5 * longest):
            break
        t0 = time.time()
        res = compute(u, data, cache)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **res)
        os.replace(tmp, path)  # a unit file exists only when complete
        longest = max(longest, time.time() - t0)
        print(f"[unit] {u['name']} {time.time() - t0:.0f} s", flush=True)
    done = [u for u in units if (run_dir / "units" / f"{u['name']}.npz").exists()]
    if len(done) < len(units):
        print(f"[status] probes: {len(done)}/{len(units)} units INCOMPLETE", flush=True)
        return
    bad = nonfinite_units(run_dir, units)
    if bad:
        print(f"[status] probes: FAILED (non-finite values in {bad[:5]})", flush=True)
        sys.exit(1)
    write_outputs(run_dir, units)
    files = [f"units/{u['name']}.npz" for u in units] + ["fits.json", "directions_reading_dp.npz"]
    provenance.finish(run_dir, {"status": "COMPLETE", "config_hash": provenance.config_hash(cfg),
                                "files": {f: provenance.sha256_file(run_dir / f) for f in files}})
    print(f"[status] probes: {len(units)}/{len(units)} units COMPLETE ({run_dir.name})", flush=True)


if __name__ == "__main__":
    main()
