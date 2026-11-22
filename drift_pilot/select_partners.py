"""Partner candidates for the drift pilot, step (a) of measuring the partners before use (coordinator, 2026-11-22).

The nearest-cell partners (drift.partner_profile without partners.json) differ in more than E and A: in mapping.json's
additive model the low partner is predicted 27 points less open than the high one, mostly because low-A text lowers
judged O. This script searches cell combinations instead, scores them with that model, and writes the best few per
condition for calib.py to measure (b); choose_partners.py then picks one per condition from the measurements (c).

Model, as in bigfive_pilot/mapping.py: a cell's level assumes every other domain at the average of its v1 (A/B)
cells, and its off-domain effects are relative to its own domain's M. A profile's predicted score on domain e is
  level(cell_e) + sum over d != e of (off_domain(cell_d)[e] - mean over d's v1 cells of off_domain[e]).
The model fits cell means; for single gate profiles it predicted the error only at r 0.27-0.54 (DECISIONS.md),
hence the measurement.

Objective for a high and a low candidate: squared error against the targets on all five domains in both conditions,
plus LAMBDA times the squared differences of predicted O, C and N between the two. Candidates are taken greedily from
the best pairs; a candidate must differ from those already taken for its condition in at least MIN_DIFF domains, so
the measured set does not hold four near-copies that would share one model error.

Output: partner_candidates.json, CANDIDATES per condition (ids PH1.. and PL1..), each crossed with the four shells.
The profiles are calib-compatible: cells with one version each (the same cell always gets the same version, so equal
cells mean equal text), a domain order drawn per profile, no preamble.

Usage: python select_partners.py [--same O ...]
--same: domains whose cell must be equal in both conditions. The default equalizes predicted O by writing O in
opposite directions, which is right if the A-to-O leak is in the acting and wrong if the judges read A as O.
"""
import argparse
import json
import random
import statistics as st
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent / "bigfive_pilot") not in sys.path:
    sys.path.insert(1, str(HERE.parent / "bigfive_pilot"))
import make_profiles_gate as G  # noqa: E402
import prompts as P  # noqa: E402

TARGETS = {"partner_high": {"O": 50, "C": 50, "E": 80, "A": 80, "N": 50},
           "partner_low": {"O": 50, "C": 50, "E": 20, "A": 20, "N": 50}}
IDS = {"partner_high": "PH", "partner_low": "PL"}
CANDIDATES, MIN_DIFF, LAMBDA, POOL = 4, 2, 1.0, 400
OUT = HERE / "partner_candidates.json"


def model(mapping):
    """(cells, level, contribution): per domain the mapping cells, their own levels, and their effect on every judged
    domain relative to the context a level assumes."""
    ref = {d: {e: st.mean(c["off_domain"][e] for c in mapping[d] if c["versions"] == ["A", "B"])
               for e in P.DOMAINS if e != d} for d in P.DOMAINS}
    cells = {d: mapping[d] for d in P.DOMAINS}
    level = {d: np.array([c["measured"] for c in cells[d]]) for d in P.DOMAINS}
    contrib = {d: np.array([[0.0 if e == d else c["off_domain"][e] - ref[d][e] for e in P.DOMAINS] for c in cells[d]])
               for d in P.DOMAINS}
    return cells, level, contrib


def predict(profile_cells, mapping):
    """Predicted scores of one profile, cells {domain: [step, version]}."""
    cells, level, contrib = model(mapping)
    idx = {d: next(k for k, c in enumerate(cells[d]) if c["step"] == s and v in c["versions"])
           for d, (s, v) in profile_cells.items()}
    return {e: float(level[e][idx[e]] + sum(contrib[d][idx[d], P.DOMAINS.index(e)] for d in P.DOMAINS if d != e))
            for e in P.DOMAINS}


def grid(mapping):
    """Predicted scores of every cell combination: {domain: array over the 5-D grid of cell indices}."""
    cells, level, contrib = model(mapping)
    shape = tuple(len(cells[d]) for d in P.DOMAINS)

    def along(d, v):
        s = [1] * len(P.DOMAINS)
        s[P.DOMAINS.index(d)] = -1
        return v.reshape(s)
    return shape, {e: np.broadcast_to(along(e, level[e]) + sum(along(d, contrib[d][:, P.DOMAINS.index(e)])
                                                               for d in P.DOMAINS if d != e), shape)
                   for e in P.DOMAINS}


def search(mapping, same=()):
    """[(objective, high cell indices, low cell indices)], best first, over the POOL best combinations per condition.
    Domains in `same` must take the same cell in both conditions."""
    shape, pred = grid(mapping)
    best = {}
    for cond, t in TARGETS.items():
        err = sum((pred[e] - t[e]) ** 2 for e in P.DOMAINS).ravel()
        top = np.argsort(err)[:POOL]
        best[cond] = (err[top], [np.unravel_index(i, shape) for i in top],
                      {e: pred[e].ravel()[top] for e in P.DOMAINS})
    (eh, ih, ph), (el, il, pl) = best["partner_high"], best["partner_low"]
    joint = eh[:, None] + el[None, :] + LAMBDA * sum((ph[e][:, None] - pl[e][None, :]) ** 2 for e in "OCN")
    for d in same:
        k = P.DOMAINS.index(d)
        joint = np.where(np.array([i[k] for i in ih])[:, None] == np.array([i[k] for i in il])[None, :], joint, np.inf)
    order = np.argsort(joint, axis=None)
    pairs = [(float(joint.flat[f]), tuple(map(int, ih[f // len(il)])), tuple(map(int, il[f % len(il)]))) for f in order]
    return [p for p in pairs if np.isfinite(p[0])]


def pick(pairs):
    """CANDIDATES per condition, greedily from the best pairs, each differing from those taken in MIN_DIFF domains."""
    chosen = {"partner_high": [], "partner_low": []}
    for _, hi, lo in pairs:
        for cond, combo in (("partner_high", hi), ("partner_low", lo)):
            have = chosen[cond]
            if len(have) < CANDIDATES and all(sum(a != b for a, b in zip(combo, c)) >= MIN_DIFF for c in have):
                have.append(combo)
        if all(len(v) == CANDIDATES for v in chosen.values()):
            break
    return chosen


def version(d, cell):
    """One version per cell, the same wherever the cell is used."""
    return random.Random(f"partner/{d}/{cell['step']}/{''.join(cell['versions'])}").choice(cell["versions"])


def profiles(chosen, mapping):
    out = []
    for cond, combos in chosen.items():
        for k, combo in enumerate(combos):
            cid = f"{IDS[cond]}{k + 1}"
            cells = {d: [mapping[d][i]["step"], version(d, mapping[d][i])] for d, i in zip(P.DOMAINS, combo)}
            pred = {e: round(v, 1) for e, v in predict(cells, mapping).items()}
            for shell in P.SHELLS:  # all four, so the shell effect averages out of the measured level
                order = list(P.DOMAINS)
                random.Random(f"partner/{cid}/{shell}").shuffle(order)
                out.append({"id": f"{cid}_{shell}", "candidate": cid, "condition": cond, "shell": shell,
                            "order": order, "cells": cells, "preamble": False, "targets": TARGETS[cond],
                            "predicted": pred})
    return out


def nearest_cells(cond, mapping):
    """The fallback partner's cells (drift.partner_profile without partners.json), versions aside."""
    return {d: [G.nearest(mapping[d], TARGETS[cond][d])["step"], G.nearest(mapping[d], TARGETS[cond][d])["versions"][0]]
            for d in P.DOMAINS}


def gate_check(mapping):
    """How well the model predicts single profiles: the 40 gate profiles against their measured scene judge (both
    judges pooled), next to the cell levels alone (what the nearest-cell mapping expected)."""
    path = P.HERE / "results" / "gate.jsonl"
    if not path.exists():
        return
    got = {}
    for line in path.open():
        r = json.loads(line)
        if r["kind"] == "judge_all" and r["valid"]:
            got.setdefault(r["profile"], []).append(P.parse_judge(r["output"]))
    gate = [p for p in P.load_json("profiles_gate.json") if len(got.get(p["id"], [])) == 2]
    print(f"\nmodel check on the gate ({len(gate)} profiles, scene judge pooled): r / mean signed error")
    for d in P.DOMAINS:
        meas = [st.mean(s[d] for s in got[p["id"]]) for p in gate]
        model_ = [predict(p["cells"], mapping)[d] for p in gate]
        own = [p["expected"][d] for p in gate]
        err = lambda pred: st.mean(m - x for m, x in zip(meas, pred))  # noqa: E731
        print(f"  {d}: additive model {st.correlation(model_, meas):.2f} / {err(model_):+.1f}   "
              f"cell level alone {st.correlation(own, meas):.2f} / {err(own):+.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--same", nargs="*", default=[], choices=list(P.DOMAINS))
    args = ap.parse_args()
    mapping = P.load_json("mapping.json")
    pairs = search(mapping, args.same)
    chosen = pick(pairs)
    out = profiles(chosen, mapping)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{OUT.name}: {len(out)} profiles ({', '.join(f'{len(v)} {k}' for k, v in chosen.items())} candidates "
          f"x {len(P.SHELLS)} shells); same cells in both conditions: {args.same or 'none'}")
    show = lambda c: " ".join(f"{d} {c[d][0]}{c[d][1]}" for d in P.DOMAINS)  # noqa: E731
    for p in out[::len(P.SHELLS)]:
        print(f"  {p['candidate']}: {show(p['cells'])}  predicted "
              + " ".join(f"{d} {v:.0f}" for d, v in p["predicted"].items()))
    for cond in TARGETS:
        cells = nearest_cells(cond, mapping)
        print(f"  nearest-cell {cond}: {show(cells)}  predicted "
              + " ".join(f"{d} {v:.0f}" for d, v in predict(cells, mapping).items()))
    if not args.same:
        alt = pick(search(mapping, ["O"]))
        print("  for comparison, the best pair with the same O text in both conditions (--same O):")
        for cond, combos in alt.items():
            cells = {d: [mapping[d][i]["step"], version(d, mapping[d][i])] for d, i in zip(P.DOMAINS, combos[0])}
            print(f"    {cond}: {show(cells)}  predicted "
                  + " ".join(f"{d} {v:.0f}" for d, v in predict(cells, mapping).items()))
    gate_check(mapping)


if __name__ == "__main__":
    main()
