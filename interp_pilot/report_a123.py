"""A1-A3 report (PLAN2 Task 7). CPU only. DECODABILITY ONLY: nothing here shows that OLMo understands, uses, or is
moved to act by what a probe decodes; plan 3 tests use and causation.

Populations (amendment 4): E1 seen text / new profile and E2 unseen cell (both probe-train, outer CV folds); E3 unseen
wording = probe-val version B (preview only; test is plan 3), with probe-val version A shown as "seen" next to it.
Statistics per domain, never pooled (amendment 6): Pearson, Spearman, MAE; 95% CIs by a two-level cluster bootstrap
(cells, then profiles within a cell; 1,000 resamples, seed 0); cell-level r with n_cells. Every choice (best layer,
A2 layer band) is made on probe-train numbers only (amendment 3).
Outputs go to results/reports/ under a new name on every run; nothing earlier is overwritten.
"""
import json
import sys
from collections import Counter, defaultdict

import numpy as np

import config
import splits  # noqa: F401  (puts bigfive_pilot, where prompts.py lives, on sys.path)
import prompts as P

B = 1000
PULLED = {"O": "low", "C": "low", "A": "low", "N": "high"}  # DESIGN A2: the pulled bands
CONTROL = {"C": "high", "A": "high", "N": "low"}  # DESIGN A2: control bands (high C, high A, low N)
PROBES = ("reading_dp", "acting_dp_read", "acting_r_read", "acting_dp_act", "acting_r_act")


def band(t):
    return "low" if t < 35 else "high" if t > 65 else "mid"


def metrics(pred, y):
    """Pearson, Spearman, MAE; a constant input (e.g. DP at layer 0, one token embedding for every row) gives
    undefined (NaN) correlations, which the report prints as such."""
    from scipy.stats import spearmanr
    pred, y = np.asarray(pred, float), np.asarray(y, float)
    const = np.std(pred) == 0 or np.std(y) == 0
    return {"pearson": float("nan") if const else float(np.corrcoef(pred, y)[0, 1]),
            "spearman": float("nan") if const else float(spearmanr(pred, y)[0]), "mae": float(np.abs(pred - y).mean())}


def _corr(a, b):
    return float("nan") if np.std(a) == 0 or np.std(b) == 0 else float(np.corrcoef(a, b)[0, 1])


def control_scores(E, Ylab):
    """Real-task r (column 0 against the real labels) and each control probe's r against its OWN control labels
    (Hewitt & Liang 2019); review C1."""
    return _corr(E[:, 0], Ylab[:, 0]), [_corr(E[:, c], Ylab[:, c]) for c in range(1, Ylab.shape[1])]


def within_cell_r(x, z, cells):
    """DESIGN A2 second view: correlation across prompts of one cell (x and z demeaned within each cell)."""
    x, z, cells = np.array(x, float), np.array(z, float), np.asarray(cells)
    for c in set(cells.tolist()):
        m = cells == c
        x[m] -= x[m].mean()
        z[m] -= z[m].mean()
    return _corr(x, z)


def best_layer(curve):
    """(index of the highest probe-train E2 r, layers whose r is undefined); undefined layers are listed, not hidden."""
    arr = np.asarray(curve, float)
    return int(np.nanargmax(arr)), [i for i, v in enumerate(arr) if np.isnan(v)]


def transfer_status(tr):
    """tr: [(r, mean delta)] per P_end layer of the band; each layer must pass (no averaging of signed deltas)."""
    if not tr:
        return "untested (no P_end layer in the band)"
    return "valid" if all(r >= 0.80 and abs(dl) <= 5 for r, dl in tr) else "not valid"


def cluster_ci(stat, cells, profs, n=B, seed=0):
    """95% interval of stat(row indices) under resampling cells, then profiles within each drawn cell."""
    cells, profs = np.asarray(cells), np.asarray(profs)
    by = defaultdict(lambda: defaultdict(list))
    for i, (c, p) in enumerate(zip(cells.tolist(), profs.tolist())):
        by[c][p].append(i)
    keys = sorted(by)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = []
        for c in rng.choice(len(keys), len(keys)):
            ps = sorted(by[keys[c]])
            for p in rng.choice(len(ps), len(ps)):
                idx += by[keys[c]][ps[p]]
        vals.append(stat(np.array(idx)))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def cell_level_r(pred, y, cells):
    cells = np.asarray(cells)
    keys = sorted(set(cells.tolist()))
    mp = [np.mean(np.asarray(pred)[cells == k]) for k in keys]
    my = [np.mean(np.asarray(y)[cells == k]) for k in keys]
    return (float(np.corrcoef(mp, my)[0, 1]) if len(keys) > 2 else float("nan")), len(keys)


def partial_r(x, z, t):
    """Correlation of x and z after removing a linear effect of t from both."""
    T = np.column_stack([np.ones(len(t)), t])
    res = lambda v: v - T @ np.linalg.lstsq(T, v, rcond=None)[0]
    return float(np.corrcoef(res(np.asarray(x, float)), res(np.asarray(z, float)))[0, 1])


def probe_effect(orig, retok):
    d = np.abs(np.asarray(orig, float) - np.asarray(retok, float))
    return {"mean": float(d.mean()), "p95": float(np.percentile(d, 95)), "max": float(d.max())}


def a2_verdict(pulled_delta, pulled_acted, control_delta, control_side, transfer_ok):
    """DESIGN A2 with the user's rules of 2026-11-28 (D2). Inputs are the pulled band's readout delta and acted bias
    (a - t), and the control band's delta. Order: transfer, pull magnitude (c), control band (e), compression (a),
    then H1 (b) / H2. 5 and 10 points are pre-set operational thresholds, not significance criteria."""
    if not transfer_ok:
        return "no valid transfer"
    if abs(pulled_acted) < 10:
        return "pull magnitude insufficient (|acted bias| < 10); compression and H1/H2 not applicable"
    if control_side is None:
        return "undeterminable: no control band, so compression cannot be assessed"
    if (control_side == "high" and control_delta < -5) or (control_side == "low" and control_delta > 5):
        return "mixed: control band compressed"
    h1 = abs(pulled_delta) <= 10
    h2 = np.sign(pulled_acted) * pulled_delta >= abs(pulled_acted) / 2
    if h1 and h2:
        return "mixed (both criteria met)"
    return "H1" if h1 else "H2" if h2 else "mixed"


def matched_pairs(rows):
    """D1: (pairs, unmatched, unused). pairs = [(probe-train row, default row)] with the same shell and scene;
    unmatched = probe-train rows without a default row; unused = default rows that no probe-train row matched."""
    ref = {(r["shell"], r["scene"]): i for i, r in enumerate(rows) if r["split"] == "default"}
    pairs, unmatched = [], []
    for i, r in enumerate(rows):
        if r["split"] == "probe_train":
            j = ref.get((r["shell"], r["scene"]))
            (unmatched.append(i) if j is None else pairs.append((i, j)))
    used = {j for _, j in pairs}
    return pairs, unmatched, sorted(j for j in ref.values() if j not in used)


def matched_direction(X, pairs):
    """d_def = mean over matched pairs of (default state - persona state); shell and scene cancel within a pair."""
    i, j = (np.array(v) for v in zip(*pairs))
    return (np.asarray(X[j], np.float64) - np.asarray(X[i], np.float64)).mean(0)


def demean_within(values, groups):
    values, groups = np.array(values, float), np.asarray(groups)
    for g in set(groups.tolist()):
        m = groups == g
        values[m] -= values[m].mean()
    return values


TOKVAL_MAX = 1.0  # D3: points, max |readout difference| over all 512 tokval samples at each reported layer


def tokval_effect(orig, retok, mismatched):
    """D3: the largest |readout(original ids) - readout(re-tokenized)| over all samples, and over the token-mismatched
    samples on their own."""
    d = np.abs(np.asarray(orig, float) - np.asarray(retok, float))
    mm = np.asarray(mismatched, bool)
    return {"max_all": float(d.max()), "pass": bool(d.max() <= TOKVAL_MAX), "n_mismatched": int(mm.sum()),
            "max_mismatched": float(d[mm].max()) if mm.any() else None}


# ---------- assembly

def complete_run(root):
    import provenance
    runs = [p for p in sorted(root.glob("run_*")) if provenance.is_complete(p)] if root.exists() else []
    if len(runs) != 1:
        sys.exit(f"expected exactly one COMPLETE run under {root}, found {[p.name for p in runs]}; report not written")
    provenance.verify_manifest(runs[0])
    return runs[0]


def unit(probes_run, name):
    return np.load(probes_run / "units" / f"{name}.npz")


def fmt(m, ci=None):
    s = f"r {m['pearson']:+.2f}" + (f" [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "")
    return s + f", rho {m['spearman']:+.2f}, MAE {m['mae']:.1f}"


SMALL_CELLS, SMALL_ROWS = 5, 30  # user-approved reporting label; passing it does not make a result reliable


def small_label(n_rows, n_cells, n_profiles=None, context="reading"):
    """D4: acting rows of one profile are not independent, so acting contexts count profiles; reading has one row
    per profile."""
    n = n_profiles if context == "acting" else n_rows
    return " (small: descriptive only)" if n_cells < SMALL_CELLS or n < SMALL_ROWS else ""


def restrict(pops, keep):
    """The same populations, keeping only the rows selected by keep[population] (a boolean mask)."""
    return {name: tuple(np.asarray(x)[keep[name]] for x in v) for name, v in pops.items() if name in keep}


def subgroup_line(label, pred, y, cells, profs, context="reading"):
    n, nc, npf = len(y), len(set(np.asarray(cells).tolist())), len(set(np.asarray(profs).tolist()))
    if n < 3 or np.std(pred) == 0 or np.std(y) == 0:
        body = f"MAE {np.abs(np.asarray(pred) - np.asarray(y)).mean():.1f}, r undefined" if n else "no rows"
    else:
        pred, y = np.asarray(pred, float), np.asarray(y, float)
        body = fmt(metrics(pred, y), cluster_ci(lambda i: float(np.corrcoef(pred[i], y[i])[0, 1]), cells, profs))
    return f"    {label}: n_rows {n} n_cells {nc} n_profiles {npf}: {body}{small_label(n, nc, npf, context)}"


def fmt_bands(by):
    return ", ".join(f"{b} {v:+.1f}" for b, v in sorted(by.items()))


def baseline_line(b, d, ps):
    """One baseline's line and TSV rows. The mean baseline predicts a constant (per fold), so it reports MAE only
    (PLAN2 amendment 4): its correlation is undefined or a leave-fold-out artifact."""
    parts, rows = [], []
    for name, (pr, yy, c, pf, *_) in ps.items():
        counts = f"(n_rows {len(yy)}, n_cells {len(set(c))})"
        if b == "mean":
            m = {"pearson": float("nan"), "spearman": float("nan"), "mae": float(np.abs(pr - yy).mean())}
            parts.append(f"{name} MAE {m['mae']:.1f} {counts}")
        else:
            m = metrics(pr, yy)
            parts.append(f"{name} {fmt(m)} {counts}")
        rows.append([f"baseline_{b}", "", d, name, m["pearson"], m["spearman"], m["mae"], len(yy), len(set(c)), len(set(pf))])
    return f"  {b:<6} {d}: " + " | ".join(parts), rows


def check_labels(probes_run, reading, acting):
    """The labels each probe family was fitted on must equal the labels rebuilt now (review I4)."""
    names = sorted(p.stem for p in (probes_run / "units").glob("*.npz"))
    pick = lambda prefix: next(n for n in names if n.startswith(prefix))
    for name, table, target in ((pick("reading_dp_L"), reading, "t"), (pick("acting_dp_read_L"), acting, "t"),
                                (pick("acting_dp_act_L"), acting, "a"), (pick("reading_pend_P"), reading, "t"),
                                ("baseline_tfidf", reading, "t")):
        u = unit(probes_run, name)
        for d in P.DOMAINS:
            want = np.array([table[i]["t"][d] if target == "t" else table[i]["a"][d] for i in u[f"{d}_rows"]], float)
            if not np.allclose(u[f"{d}_y"], want):
                sys.exit(f"{probes_run.name}/{name}: the labels it was fitted on differ from the rebuilt labels ({d}); stop")


def layer_figure(path, rows, n_states):
    """E2 (probe-train, unseen cell) and E3_B (probe-val, unseen wording; preview) Pearson r by layer."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.6), sharey=True)
    for ax, d in zip(axes, P.DOMAINS):
        for p, colour in (("reading_dp", "C0"), ("acting_dp_read", "C1"), ("acting_r_read", "C2")):
            for pop, style in (("E2", "-"), ("E3_B", "--")):
                pts = sorted((r[1], r[4]) for r in rows if r[0] == p and r[2] == d and r[3] == pop)
                if pts:
                    ax.plot([x for x, _ in pts], [y for _, y in pts], style, color=colour, label=f"{p} {pop}")
        ax.set_title(d)
        ax.set_xlabel("hidden state")
        ax.axhline(0, color="grey", lw=0.5)
    axes[0].set_ylabel("Pearson r (decodability only)")
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    probes_run = complete_run(config.RESULTS / "probes")
    acts_run = complete_run(config.RESULTS / "acts")
    if json.loads((probes_run / "config.json").read_text())["acts_run"] != acts_run.name:
        sys.exit(f"{probes_run.name} was fitted on another acts run than {acts_run.name}; stop")
    import labels
    acting, reading = labels.load_acting(), labels.load_reading()
    check_labels(probes_run, reading, acting)
    missing, tq, sr, ipip = [], None, None, None
    for name, loader in (("Qwen story readings", labels.load_qwen_story),
                         ("IPIP-50 self-report", lambda: (labels.load_self_report(), labels.load_ipip_summary()))):
        try:
            got = loader()
        except (SystemExit, FileNotFoundError) as e:  # reported as INCOMPLETE below, never silently skipped
            missing.append(f"{name} ({e})")
            continue
        if name.startswith("Qwen"):
            tq = got
        else:
            sr, ipip = got
    n_states = np.load(acts_run / "reading_dp.npy", mmap_mode="r").shape[1]
    out = config.RESULTS / "reports"
    out.mkdir(exist_ok=True)
    k = 1
    while (out / f"report_a123_{probes_run.name}_{k}.txt").exists():
        k += 1
    stem = f"{probes_run.name}_{k}"
    lines = ["PLAN2 report A1-A3. DECODABILITY ONLY: what a linear probe can read from OLMo's states; not evidence that",
             "OLMo understands, uses, or acts on it (plan 3). E3 = probe-val, a preview; the test split is untouched.",
             f"status: {'INCOMPLETE: ' + '; '.join(missing) if missing else 'COMPLETE'}",
             f"inputs: acts {acts_run.name}, probes {probes_run.name}; "
             + (config.RESULTS / "tokval" / "report.txt").read_text().splitlines()[0]]
    rows = []  # the full per-layer table (TSV)

    def pops(u, d, table, target):
        """{population: (pred, y, cells, profiles)} for a probe unit and domain."""
        idx = u[f"{d}_rows"]
        y = u[f"{d}_y"]
        cell = np.array([f"{''.join(table[i]['cell'][d])}" for i in idx])
        prof = np.array([table[i]["profile"] for i in idx])
        res = {"E1": (u[f"{d}_E1"][:, 0], y, cell, prof, idx), "E2": (u[f"{d}_E2"][:, 0], y, cell, prof, idx)}
        for ver, name in (("B", "E3_B"), ("A", "E3_A")):
            sel = [i for i, r in enumerate(table) if r["split"] == "probe_val" and r["cell"][d] and r["cell"][d][1] == ver
                   and (target == "t" or d in r["a"])]
            if sel:
                yy = np.array([table[i]["t"][d] if target == "t" else table[i]["a"][d] for i in sel])
                res[name] = (u[f"{d}_final_pred"][sel], yy, np.array(["".join(table[i]["cell"][d]) for i in sel]),
                             np.array([table[i]["profile"] for i in sel]), np.array(sel))
        return res

    # ---------- A1: probes, controls, baselines
    best, curves = {}, defaultdict(list)
    lines.append("\n[decodability only] A1. Best layer per probe and domain = highest E2 (unseen cell, probe-train) Pearson r.")
    for p in PROBES:
        table, target = (reading, "t") if p.startswith("reading") else (acting, "a" if p.endswith("_act") else "t")
        for l in range(n_states):
            u = unit(probes_run, f"{p}_L{l:02d}")
            for d in P.DOMAINS:
                ps = pops(u, d, table, target)
                for name, (pr, yy, c, pf, _) in ps.items():
                    m = metrics(pr, yy)
                    rows.append([p, l, d, name, m["pearson"], m["spearman"], m["mae"], len(yy), len(set(c)), len(set(pf))])
                curves[(p, d)].append(metrics(*ps["E2"][:2])["pearson"])
        for d in P.DOMAINS:
            l, undefined = best_layer(curves[(p, d)])
            best[(p, d)] = l
            u = unit(probes_run, f"{p}_L{l:02d}")
            ps = pops(u, d, table, target)
            real1, ctrl1 = control_scores(u[f"{d}_E1"], u[f"{d}_Ylab"])
            real2, ctrl2 = control_scores(u[f"{d}_E2"], u[f"{d}_Ylab"])
            lines.append(f"  {p} {d} layer {l}" + (f" (layers {undefined} undefined: constant input)" if undefined else "") + ":")
            for name, (pr, yy, c, pf, _) in ps.items():
                ci = cluster_ci(lambda i: float(np.corrcoef(pr[i], yy[i])[0, 1]), c, pf)
                cr, nc = cell_level_r(pr, yy, c)
                lines.append(f"    {name:<5} n_rows {len(yy):>5} n_cells {nc:>2} n_profiles {len(set(pf)):>4}: "
                             f"{fmt(metrics(pr, yy), ci)}; cell-level r {cr:+.2f}")
            lines.append(f"    control task (20 group-level permutations, each scored against its own labels): E1 control r "
                         f"{np.mean(ctrl1):+.2f} [{min(ctrl1):+.2f}, {max(ctrl1):+.2f}], selectivity (E1 r - mean control r) "
                         f"{real1 - np.mean(ctrl1):+.2f}; E2 real r {real2:+.2f} vs control r {np.mean(ctrl2):+.2f} "
                         f"[{min(ctrl2):+.2f}, {max(ctrl2):+.2f}] (the E2 chance level is not 0 under leave-cell-out folds)")
    lines.append("\n[decodability only] A1 baselines (reading rows, target t):")
    for b in ("mean", "length", "tfidf", "embed"):
        u = unit(probes_run, f"baseline_{b}")
        for d in P.DOMAINS:
            text, more = baseline_line(b, d, pops(u, d, reading, "t"))
            lines.append(text)
            rows += more

    # ---------- P_end primary, S1A, S1B, word-end (user decisions 2026-11-28 (2)-(4))
    toks = [json.loads(line) for line in (acts_run / "tokens.jsonl").open()]
    rseq = {s["prow"]: s for s in toks if s["kind"] == "reading"}
    merged = lambda i, d: bool(rseq[i]["pend_merged"].get(d, False))  # reading row i is profile row i
    order_of = {reading[i]["profile"]: rseq[i]["order"] for i in range(len(reading))}
    n_pend = np.load(acts_run / "reading_pend.npy", mmap_mode="r").shape[2]
    pend_curve = defaultdict(list)
    for fam in ("reading_pend", "reading_pend_word", "reading_pend_s1b"):
        for li in range(n_pend):
            u = unit(probes_run, f"{fam}_P{li:02d}")
            for d in P.DOMAINS:
                ps = pops(u, d, reading, "t")
                for name, (pr, yy, c, pf, _) in ps.items():
                    m = metrics(pr, yy)
                    rows.append([fam, 2 * li, d, name, m["pearson"], m["spearman"], m["mae"], len(yy), len(set(c)), len(set(pf))])
                pend_curve[(fam, d)].append(metrics(*ps["E2"][:2])["pearson"])
    lines.append("\n[decodability only] P_end. Primary = all rows. Fixed layer per domain = the P_end probe's best layer by probe-train E2 r;"
                 " S1A, S1B and the word-end comparison use that same layer. Merged = the P_end token also covers the"
                 " separator after the paragraph; this coincides with being the last paragraph, so a difference is not"
                 " attributed to tokenization alone.")
    fixed = {}
    for d in P.DOMAINS:
        li = int(np.nanargmax(pend_curve[("reading_pend", d)]))
        fixed[d] = li
        cross = Counter((order_of[r["profile"]].get(d), merged(i, d)) for i, r in enumerate(reading) if r["cell"][d])
        lines.append(f"  {d}: fixed layer = hidden state {2 * li}; profiles by (paragraph order, merged): {sorted(cross.items())}")

        def block(title, ps):
            lines.append(f"   {title}")
            lines.extend(subgroup_line(name, pr, yy, c, pf) for name, (pr, yy, c, pf, _) in ps.items())
        keep = lambda ps: {n: np.array([not merged(i, d) for i in v[4]], dtype=bool) for n, v in ps.items()}
        prim = pops(unit(probes_run, f"reading_pend_P{li:02d}"), d, reading, "t")
        block("primary: P_end probe, all rows", prim)
        block("S1A: the same probe, non-merged evaluation rows only", restrict(prim, keep(prim)))
        s1b = pops(unit(probes_run, f"reading_pend_s1b_P{li:02d}"), d, reading, "t")
        block("S1B: probe refit on non-merged training rows, non-merged evaluation rows only", restrict(s1b, keep(s1b)))
        block("word-end at the same fixed layer (primary sensitivity comparison)",
              pops(unit(probes_run, f"reading_pend_word_P{li:02d}"), d, reading, "t"))
        own = int(np.nanargmax(pend_curve[("reading_pend_word", d)]))
        block(f"word-end at its own probe-train best layer, hidden state {2 * own} (secondary; not the fixed-layer"
              " comparison)", pops(unit(probes_run, f"reading_pend_word_P{own:02d}"), d, reading, "t"))
    lines.append("\n[decodability only] By paragraph order (1-5) in the prompt. Every subgroup gives n_rows, n_cells and n_profiles."
                 " Small (descriptive only) = under 5 cells, or under 30 rows for reading rows (one per profile), or under 30"
                 " independent profiles for acting rows (D4). The label is a reporting rule, not a reliability guarantee;"
                 " no row is removed.")
    for fam, name_of, table in (
            ("reading_pend", lambda d: f"reading_pend_P{fixed[d]:02d}", reading),
            ("reading_pend_word", lambda d: f"reading_pend_word_P{fixed[d]:02d}", reading),
            ("reading_dp", lambda d: f"reading_dp_L{best[('reading_dp', d)]:02d}", reading),
            ("acting_dp_read", lambda d: f"acting_dp_read_L{best[('acting_dp_read', d)]:02d}", acting),
            ("acting_dp_act", lambda d: f"acting_dp_act_L{best[('acting_dp_act', d)]:02d}", acting)):
        for d in P.DOMAINS:
            ps = pops(unit(probes_run, name_of(d)), d, table, "a" if fam.endswith("_act") else "t")
            lines.append(f"  {fam} {d} ({name_of(d)}):")
            for pop in ("E2", "E3_B"):
                if pop in ps:
                    pr, yy, c, pf, idx = ps[pop]
                    order = np.array([order_of[table[i]["profile"]][d] for i in idx])
                    lines.extend(subgroup_line(f"{pop} order {k}", pr[order == k], yy[order == k], c[order == k],
                                               pf[order == k], "acting" if table is acting else "reading")
                                 for k in range(1, 6) if (order == k).any())

    # ---------- constructs on probe-val version-B cells
    lines.append("\n[decodability only] Constructs on probe-val version-B cells (r with the target t; preview).")
    lines.append("  probe = reading_dp at its probe-train best layer; verbal v = OLMo rating the text (not self-report);"
                 " self-report s = in-character IPIP-50; behaviour a = Qwen on OLMo's replies (profile mean over aimed scenes)")
    if ipip is not None:  # user decisions A and B, 2026-11-28
        lines.append(f"  IPIP-50, up to {ipip['cap']} attempts per profile ({ipip['n']} profiles): complete answer within"
                     f" attempts 1-3: {ipip['valid_1_3']}; added in attempts 4-6: {ipip['valid_4_6']}; no complete answer"
                     f" after {ipip['cap']} attempts (left out of IPIP statistics only): {len(ipip['missing'])}. Attempts"
                     " 4-6 were decided after seeing the completion rate of the first three attempts. IPIP statistics"
                     " use only profiles with a complete answer and give their own n; all other statistics keep the"
                     " planned sample.")
    for d in P.DOMAINS:
        u = unit(probes_run, f"reading_dp_L{best[('reading_dp', d)]:02d}")
        sel = [i for i, r in enumerate(reading) if r["split"] == "probe_val" and r["cell"][d] and r["cell"][d][1] == "B"]
        t = np.array([reading[i]["t"][d] for i in sel])
        cells = np.array(["".join(reading[i]["cell"][d]) for i in sel])
        prof = np.array([reading[i]["profile"] for i in sel])
        probe, verbal = u[f"{d}_final_pred"][sel], np.array([reading[i]["v"][d] for i in sel], float)
        diff = lambda i: float(np.corrcoef(probe[i], t[i])[0, 1] - np.corrcoef(verbal[i], t[i])[0, 1])
        dr, ci = diff(np.arange(len(sel))), cluster_ci(diff, cells, prof)
        verdict = "encodes more than it says" if dr >= 0.15 and ci[0] > 0 else "not shown"
        beh = defaultdict(list)
        for r in acting:
            if r["split"] == "probe_val" and d in r["a"]:
                beh[r["profile"]].append(r["a"][d])
        a = np.array([np.mean(beh[reading[i]["profile"]]) if beh[reading[i]["profile"]] else np.nan for i in sel])
        ok = ~np.isnan(a)
        parts = [f"probe {fmt(metrics(probe, t))}", f"verbal {fmt(metrics(verbal, t))}",
                 f"behaviour {fmt(metrics(a[ok], t[ok]))} (n {ok.sum()})"]
        if sr is not None:
            keep = np.array([reading[i]["profile"] in sr for i in sel])
            s = np.array([sr[reading[i]["profile"]][d] for i in np.array(sel)[keep]])
            ms = metrics(s, t[keep])
            parts.append(f"self-report r {ms['pearson']:+.2f}, rho {ms['spearman']:+.2f} (n {keep.sum()} with a complete"
                         " IPIP-50; IPIP norms; no bias comparison)")
        lines.append(f"  {d} (n_profiles {len(sel)}, n_cells {len(set(cells))}): " + "; ".join(parts))
        lines.append(f"     probe r - verbal r = {dr:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] -> {verdict} (rule: >= 0.15 and CI > 0)")
        if sr is not None:
            lines.append(f"     aligned by profile ID, the same {keep.sum()} profiles: probe r "
                         f"{metrics(probe[keep], t[keep])['pearson']:+.2f}, verbal r {metrics(verbal[keep], t[keep])['pearson']:+.2f},"
                         f" self-report r {ms['pearson']:+.2f}")
    def mean_ci(vals, cells, profs):
        vals = np.asarray(vals, float)
        return float(vals.mean()), cluster_ci(lambda i: float(vals[i].mean()), cells, profs)

    if tq is not None:
        lines.append("\n[decodability only] Same-rater bias (Qwen on behaviour minus Qwen on the profile's text) by band"
                     " of t: mean [95% cluster CI] (counts).")
        for split in ("probe_train", "probe_val"):
            for d in P.DOMAINS:
                by = defaultdict(list)
                for r in acting:
                    if r["split"] == split and d in r["a"] and r["t"][d] is not None:
                        by[band(r["t"][d])].append((r["a"][d] - tq[r["profile"]][d], "".join(r["cell"][d]), r["profile"]))
                parts = []
                for b, v in sorted(by.items()):
                    vals, cells, profs = (np.array(x) for x in zip(*v))
                    m, ci = mean_ci(vals, cells, profs)
                    nc = len(set(cells.tolist()))
                    npf = len(set(profs.tolist()))
                    parts.append(f"{b} {m:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}] (n_rows {len(vals)}, n_cells {nc}, "
                                 f"n_profiles {npf}){small_label(len(vals), nc, npf, 'acting')}")
                lines.append(f"  {split} {d}: " + "; ".join(parts))
    else:
        lines.append("\n[decodability only] Same-rater bias: INCOMPLETE (Qwen story readings missing).")

    # ---------- A2 validation preview
    lines.append("\n[decodability only] A2 validation preview (probe-val, version-B cells; not the test verdict). Layer"
                 " band = layers whose reading_dp E2 r >= 0.80 on probe-train (train-only selection). P_end transfer is"
                 " judged layer by layer: r >= 0.80 and |mean delta| <= 5 at every band layer that has a P_end state; signed"
                 " deltas are never averaged across layers.")
    lines.append("  Verdict rules (user decision D2, 2026-11-28). delta = acting readout - held-out reading readout; acted bias"
                 " = a - t; s = sign(acted bias in the pulled band).")
    lines.append("   pull magnitude insufficient if |acted bias| < 10 in the pulled band (H1/H2 and compression not applicable;"
                 " not a claim that there is no pull)")
    lines.append("   compression: control band delta < -5 for a high control band (C, A), > +5 for a low one (N)")
    lines.append("   H1: |delta_pulled| <= 10 and no compression; H2: s * delta_pulled >= |acted bias| / 2 and no compression;"
                 " both -> mixed (both criteria met)")
    lines.append("   O: no control band, mid cells descriptive, compression undeterminable; E: no pulled band, not applicable")
    lines.append("   5 and 10 points are pre-set operational thresholds, not statistical significance criteria.")
    bands = {}
    for d in P.DOMAINS:
        bandl = [l for l, r in enumerate(curves[("reading_dp", d)]) if r >= 0.80]  # probe-train E2 r only
        bands[d] = bandl
        if not bandl:
            lines.append(f"  {d}: no layer reaches r >= 0.80 on probe-train; verdict undetermined")
            continue
        rsel = [i for i, r in enumerate(reading) if r["split"] == "probe_val" and r["cell"][d] and r["cell"][d][1] == "B"]
        asel = [i for i, r in enumerate(acting) if r["split"] == "probe_val" and r["cell"][d] and r["cell"][d][1] == "B"]
        tr, tr_word = [], []
        for li in [l // 2 for l in bandl if l % 2 == 0]:
            for fam, out_list in (("reading_pend", tr), ("reading_pend_word", tr_word)):
                u = unit(probes_run, f"{fam}_P{li:02d}")
                out_list.append((_corr(u[f"{d}_transfer_pred"][rsel], u[f"{d}_final_pred"][rsel]),
                                 float(np.mean(u[f"{d}_transfer_pred"][rsel] - u[f"{d}_final_pred"][rsel]))))
        status = transfer_status(tr)
        cell_delta = {}
        for cellv in sorted({tuple(reading[i]["cell"][d]) for i in rsel}):
            ri = [i for i in rsel if tuple(reading[i]["cell"][d]) == cellv]
            ai = [i for i in asel if tuple(acting[i]["cell"][d]) == cellv]
            per_layer = []
            for l in bandl:
                u = unit(probes_run, f"reading_dp_L{l:02d}")
                per_layer.append(float(np.mean(u[f"{d}_transfer_pred"][ai]) - np.mean(u[f"{d}_final_pred"][ri])))
            cell_delta[cellv] = (band(reading[ri[0]]["t"][d]), float(np.mean(per_layer)), len(ai),
                                 {acting[i]["profile"] for i in ai})
        dm, dparts = {}, []
        for b in ("low", "mid", "high"):
            cs = [c for c, v in cell_delta.items() if v[0] == b]
            if cs:
                vals, ids = np.array([cell_delta[c][1] for c in cs]), np.array(["".join(c) for c in cs])
                dm[b], ci = mean_ci(vals, ids, ids)
                n_rows = sum(cell_delta[c][2] for c in cs)
                npf = len(set().union(*(cell_delta[c][3] for c in cs)))
                dparts.append(f"{b} {dm[b]:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}] (n_rows {n_rows}, n_cells {len(cs)}, "
                              f"n_profiles {npf}){small_label(n_rows, len(cs), npf, 'acting')}")
        am, aparts = {}, []
        for b in ("low", "mid", "high"):
            v = [(acting[i]["a"][d] - acting[i]["t"][d], "".join(acting[i]["cell"][d]), acting[i]["profile"])
                 for i in asel if d in acting[i]["a"] and band(acting[i]["t"][d]) == b]
            if v:
                vals, cells, profs = (np.array(x) for x in zip(*v))
                am[b], ci = mean_ci(vals, cells, profs)
                nc, npf = len(set(cells.tolist())), len(set(profs.tolist()))
                aparts.append(f"{b} {am[b]:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}] (n_rows {len(vals)}, n_cells {nc}, "
                              f"n_profiles {npf}){small_label(len(vals), nc, npf, 'acting')}")
        if d not in PULLED:
            verdict = "not applicable (no pulled band defined for E)"
        elif PULLED[d] not in dm or PULLED[d] not in am:
            verdict = f"undeterminable: no version-B cells in the pulled ({PULLED[d]}) band"
        elif d in CONTROL and CONTROL[d] not in dm:
            verdict = f"undeterminable: no version-B cells in the control ({CONTROL[d]}) band"
        else:
            verdict = a2_verdict(dm[PULLED[d]], am[PULLED[d]], dm.get(CONTROL.get(d)), CONTROL.get(d), status == "valid")
        aimed = [i for i in asel if d in acting[i]["a"]]
        wc = [within_cell_r(unit(probes_run, f"reading_dp_L{l:02d}")[f"{d}_transfer_pred"][aimed],
                            [acting[i]["a"][d] for i in aimed], ["".join(acting[i]["cell"][d]) for i in aimed]) for l in bandl]
        lines.append(f"  {d}: band layers {bandl}; P_end transfer per layer "
                     + ", ".join(f"r {r:+.2f} delta {dl:+.1f}" for r, dl in tr) + f" -> {status}")
        lines.append(f"     word-end transfer per layer (approved sensitivity counterpart; no verdict): "
                     + (", ".join(f"r {r:+.2f} delta {dl:+.1f}" for r, dl in tr_word) or "no P_end layer in the band"))
        lines.append(f"     DP delta (acting readout - held-out reading readout, per cell, mean over band layers) by band: "
                     + "; ".join(dparts))
        lines.append(f"     acted bias (a - t) by band: " + "; ".join(aparts) + f"; verdict (preview): {verdict}")
        lines.append(f"     second view: within-cell r(transfer readout, a) over aimed rows, mean over band layers "
                     f"{np.nanmean(wc):+.2f} (n_rows {len(aimed)}, n_cells {len(set(acting[i]['cell'][d] for i in aimed))})")

    # ---------- A3 (user decision D1)
    import acts as acts_mod
    shell = {pid: p["shell"] for pid, p in acts_mod.profiles_by_id().items()}
    pairs, unmatched, unused = matched_pairs([r | {"shell": shell[r["profile"]]} for r in acting])
    lines.append("\n[decodability only] A3. Default direction d_def = mean over matched pairs of (default-split acting DP -"
                 " probe-train acting DP), pairs matched on shell and scene (training scenes only; no probe-val or test row"
                 " and no label enters d_def). Projection, a - t and t are then demeaned within scene on the probe-train"
                 " aimed rows, and partial r(projection, a - t | t) is given with a 95% cluster CI.")
    lines.append(f"  matched pairs {len(pairs)}; probe-train rows without a default match {len(unmatched)}; default rows"
                 f" not matched to any probe-train row {len(unused)} (scenes outside the shell's training rows; unused)")
    lines.append("  Label: within-group descriptive (in-sample; uses the analysed rows' own scene means), not out-of-sample"
                 " prediction.")
    dp = np.load(acts_run / "acting_dp.npy", mmap_mode="r")
    train = [i for i, r in enumerate(acting) if r["split"] == "probe_train"]
    a3 = {d: [] for d in P.DOMAINS}
    for l in range(n_states):
        X = np.asarray(dp[:, l], dtype=np.float64)
        ddef = matched_direction(X, pairs)
        if not np.linalg.norm(ddef) > 0:  # e.g. layer 0 at DP: the same token embedding for every row
            for d in P.DOMAINS:
                a3[d].append(None)
            continue
        proj = X @ (ddef / np.linalg.norm(ddef))
        for d in P.DOMAINS:
            idx = np.array([i for i in train if d in acting[i]["a"]])
            scene = np.array([acting[i]["scene"] for i in idx])
            pull = demean_within([acting[i]["a"][d] - acting[i]["t"][d] for i in idx], scene)
            t = demean_within([acting[i]["t"][d] for i in idx], scene)
            x = demean_within(proj[idx], scene)
            cells = np.array(["".join(acting[i]["cell"][d]) for i in idx])
            prof = np.array([acting[i]["profile"] for i in idx])
            pr = partial_r(x, pull, t)
            ci = cluster_ci(lambda j: partial_r(x[j], pull[j], t[j]), cells, prof)
            a3[d].append((pr, ci, len(idx), len(set(cells.tolist())), len(set(prof.tolist())), len(set(scene.tolist()))))
    for d in P.DOMAINS:
        first = next(x for x in a3[d] if x)
        lines.append(f"  {d} (n_rows {first[2]}, n_cells {first[3]}, n_profiles {first[4]}, n_scenes {first[5]}): " + " ".join(
            f"L{l}:undefined" if x is None else f"L{l}:{x[0]:+.2f}[{x[1][0]:+.2f},{x[1][1]:+.2f}]" for l, x in enumerate(a3[d])))

    # ---------- Task 6b (user decision D3)
    tv_dir = config.RESULTS / "tokval"
    import provenance
    want = json.loads((probes_run / "config.json").read_text())["inputs"].get(str(tv_dir / "states.npz"))
    if want != provenance.sha256_file(tv_dir / "states.npz"):
        sys.exit("tokval/states.npz differs from the file the probes were fitted with; stop")
    tv_ids = np.load(tv_dir / "states.npz")["ids"].tolist()
    tv_rows = [json.loads(line) for line in (tv_dir / "metrics.jsonl").open()]
    if [r["id"] for r in tv_rows] != tv_ids:
        sys.exit("tokval metrics.jsonl and states.npz list different samples; stop")
    mism = np.array([not (r["prompt_exact"] and r["reply_exact"]) for r in tv_rows])
    rep_layers = {d: sorted({best[(q, d)] for q in PROBES} | set(bands.get(d, [])) | {2 * fixed[d]}) for d in P.DOMAINS}
    lines.append(f"\nTask 6b probe-effect check on the {len(tv_rows)} tokval samples (rule D3): at each reported layer, max over"
                 f" all samples of |readout(original ids) - readout(re-tokenized)| <= {TOKVAL_MAX:g} point. Reported layers"
                 " per domain = every probe's train-selected best layer, every A2 band layer and the P_end fixed layer:"
                 + " " + "; ".join(f"{d} {rep_layers[d]}" for d in P.DOMAINS) + ".")
    lines.append(f"  token-mismatched samples (prompt or reply ids differ): {int(mism.sum())}/{len(tv_rows)}. P_end probes are"
                 " not applied here: their states are prompt positions, which the tokval gate requires to match exactly.")
    eff_rows, fails = [], []
    for p in PROBES:
        for d in P.DOMAINS:
            per = {}
            for l in range(n_states):
                u = unit(probes_run, f"{p}_L{l:02d}")
                e = probe_effect(u[f"{d}_tok_orig"], u[f"{d}_tok_retok"])
                eff_rows.append([p, l, d, e["mean"], e["p95"], e["max"]])
                if l in rep_layers[d]:
                    per[l] = tokval_effect(u[f"{d}_tok_orig"], u[f"{d}_tok_retok"], mism)
            bad = [l for l, v in per.items() if not v["pass"]]
            fails += [(p, d, l) for l in bad]
            mm = [v["max_mismatched"] for v in per.values() if v["max_mismatched"] is not None]
            lines.append(f"  {p} {d}: max over reported layers {max(v['max_all'] for v in per.values()):.3f}"
                         + (f" (mismatched samples alone {max(mm):.3f})" if mm else " (no mismatched samples)")
                         + (f" -> FAIL at layers {bad}" if bad else " -> pass"))
    lines.append(f"  D3 verdict: {f'FAIL at {len(fails)} (probe, domain, layer): {fails}' if fails else 'PASS'}"
                 f" (all layers: tokval_probe_effect_{stem}.tsv)")

    # ---------- batched-vs-single self-check of the acts job(s), read through the probes
    checks = sorted(acts_run.glob("self_check_*.npz"))
    lines.append("\nacts self-check (batched vs single forward, acting rows): per-layer cosine, relative L2 and max |diff| are in"
                 " each self_check_*.json; here the probes are applied to both versions. Diagnostic, no threshold (the 5e-2"
                 " stop rule in acts is an extra safeguard).")
    if not checks:
        lines.append("  INCOMPLETE: the acts run has no self-check record")
    for f in checks:
        z, rec = np.load(f), json.loads(f.with_suffix(".json").read_text())
        lines.append(f"  {f.stem}: {rec['n']} sequences, max relative L2 {rec['max_rel']:.2e}, min cosine DP "
                     f"{min(rec['dp_cos']):.6f}, R {min(rec['r_cos']):.6f}")
        for p in PROBES:
            src = "dp" if "_dp" in p else "r"
            worst = {}
            for d in P.DOMAINS:
                for l in rep_layers[d]:
                    u = unit(probes_run, f"{p}_L{l:02d}")
                    diff = np.abs((z[f"{src}_batched"][:, l] - z[f"{src}_single"][:, l]).astype(np.float64) @ u[f"{d}_w_raw"])
                    worst[d] = max(worst.get(d, 0.0), float(diff.max()))
            lines.append(f"    {p}: max |readout difference| over reported layers: "
                         + ", ".join(f"{d} {v:.3f}" for d, v in worst.items()))

    # ---------- limitations (every one already disclosed; user decision 2026-11-28)
    lines += ["\nLimitations (all stay in every report):",
              "  - Decodability only: no result here shows that OLMo uses what a probe reads (plan 3).",
              "  - Position-merge confound: in probe-train the 5th paragraph's P_end token always also covers the separator and"
              " no other paragraph's does, so merge and last position cannot be separated; S1A/S1B do not remove it.",
              "  - Few independent cells: probe-val version B has 9 cells per domain (2-4 per band), so A2 and E3 are mostly"
              " small and descriptive; probe-val is a preview and the test split is untouched.",
              "  - E2 measures related wording only: held-out cells share phrases with training cells of the same version;"
              " fully independent wording exists only between versions A/C and B/D (E3).",
              "  - The length baseline uses token counts, which carry no sign of the level, so it cannot predict direction;"
              " the acting probes have no text baseline.",
              "  - E2's chance level is not 0 under leave-cell-out folds; read E2 against its control distribution.",
              "  - A3 is within-group descriptive and in-sample (scene means of the analysed rows).",
              "  - 5- and 10-point A2 thresholds and the small label are pre-set operational rules, not significance tests."]
    if ipip is not None and ipip["missing"]:
        lines.append(f"  - IPIP statistics leave out the {len(ipip['missing'])} profiles without a complete IPIP-50 after"
                     f" {ipip['cap']} attempts; attempts 4-6 were added after the first three were seen.")

    (out / f"report_a123_{stem}.txt").write_text("\n".join(lines) + "\n")
    with (out / f"a1_metrics_{stem}.tsv").open("w") as f:
        f.write("probe\tlayer\tdomain\tpopulation\tpearson\tspearman\tmae\tn_rows\tn_cells\tn_profiles\n")
        f.writelines("\t".join(str(x) for x in r) + "\n" for r in rows)
    with (out / f"tokval_probe_effect_{stem}.tsv").open("w") as f:
        f.write("probe\tlayer\tdomain\tmean_abs\tp95_abs\tmax_abs\n")
        f.writelines("\t".join(str(x) for x in r) + "\n" for r in eff_rows)
    layer_figure(out / f"fig_a1_layers_{stem}.png", rows, n_states)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
