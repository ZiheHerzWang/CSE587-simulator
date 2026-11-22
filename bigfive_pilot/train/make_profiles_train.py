"""Write train/profiles_train.json and train/targets.json: the personas for the persona-fidelity fine-tuning
(DECISIONS.md, 2026-11-21) and the level at which each cell's text reads.

Usage: python3 train/make_profiles_train.py [--n 1000] [--seed 5877] [--holdout B D]

Targets
- A domain's target is the story judge's reading of that domain's cell (step, version): the mean over both judges
  (Qwen, Gemma) and over every stage 2 and stage 3 profile whose text has the cell, of the story judge's percentile for
  the domain. Sources: results/calib.jsonl with profiles.json and results/calib_s3.jsonl with profiles_s3.json, read
  with analyze.measures.
- The story judge reads the trait text with no acting step, so this is the level the text reads at (DESIGN.md; in
  stage 2 every domain read on a graded 5-95 curve).
- Stage 2's preamble twins show the story judge the same text (the preamble is not part of it) and count as two
  profiles, as in analyze.py.
- targets.json keeps every cell's mean, SD and number of readings, held out or not.

Held-out text (--holdout; the default B D is the first run's split)
- Version B of every v1 step (L4..L1, M, H1..H4) and of the lean paragraphs M- and M+, and version D of the stage 3
  pole versions, never appear in a training profile. Training uses version A, and C where stage 3 wrote one. Every
  step keeps at least one training version.
- So an evaluation can set the acting gap on text the model trained on against text it never saw (eval_split.py),
  e.g. on profiles_pull.json, which uses v1 A and B.
- The split is recorded in targets.json: each cell carries "split" ("train" or "heldout"), and "holdout" holds the
  spec and the held-out versions per domain and step. profiles_train.json stays a plain list of profiles, the format
  calib.py and bon.py read; bon.py gen refuses profiles that use held-out text.
- Other specs: "none" holds out nothing, "d:V" holds out version V in one domain, "d:step:V" one cell.

Sampling (N profiles, default 1,000)
- Every domain is written, as in deployment, and there is no preamble (dropped after stage 2).
- Per domain, independently, the eleven steps of prompts.SCALE (L4..L1, M-, M, M+, H1..H4) get equal shares of the
  profiles (N/11, +-1). Within a step, its training versions get equal shares (with the default: A alone, or A and C).
  - So every training cell appears, and the levels cover the scale evenly.
  - Balancing over steps rather than cells keeps a pole with more versions from taking a larger share.
- O version D, which the mapping excluded because acting it leaks into C, is treated like any other cell. The default
  holds it out with every version D; under another split it trains toward the level its text reads, which the story
  judge reads without the leak.
- The cells are dealt by a seeded shuffle per domain, so the domains vary independently.
- Shells are balanced (N/4 each), and the domain order is shuffled per profile, as in profiles.json.
- Every profile has its own five-cell combination, and none repeats that of a gate profile (profiles_gate.json) or
  of a stage 2 or stage 3 profile (profiles.json, which holds the pull-check set profiles_pull.json, and
  profiles_s3.json), so an evaluation on any of them measures new combinations. A colliding profile swaps one domain's
  cell with another profile, which keeps the balance.
- Ids are T0001, T0002, ...; seed 5877 (stage 2 used 5873, stage 3 5874, the gate 5875, the methods arms 5876).
"""
import argparse
import json
import random
import statistics as st
from collections import Counter, defaultdict

import common
import analyze
import prompts as P

SOURCES = (("results/calib.jsonl", "profiles.json"), ("results/calib_s3.jsonl", "profiles_s3.json"))
AVOID = ("profiles_gate.json", "profiles.json", "profiles_s3.json")  # five-cell combinations training must not repeat
HOLDOUT = ("B", "D")  # v1 and lean version B, stage 3 pole version D: never trained on (the first run's split)
OUT, TARGETS = common.HERE / "profiles_train.json", common.TARGETS


def versions(doc, step):
    """The text versions written for a step of one domain's paragraphs (prompts.trait_text)."""
    if step == "M":
        return sorted(doc["mid"])
    if step in P.LEAN:
        return sorted(doc["lean"][P.LEAN[step]])
    return sorted(doc["high" if step[0] == "H" else "low"])


def readings(sources=SOURCES):
    """{(domain, step, version): [story percentile, ...]} over judges and profiles."""
    insts = {name: P.load_instrument(name) for name in ("bfi2", "ipip50")}
    out = defaultdict(list)
    for res, prof in sources:
        meas = analyze.measures([r for r in analyze.load(common.path(res)) if r["kind"] == "story"], insts)
        for p in P.load_json(prof):
            for judge in common.JUDGES:
                vals = meas.get(p["id"], {}).get(f"story_{judge}")
                for d in P.DOMAINS if vals else ():
                    if p["cells"][d]:
                        out[(d, *p["cells"][d])].append(vals[d])
    return out


def cell_targets(paragraphs, reads):
    """{domain: {step: {version: {"target", "sd", "n"}}}} for every cell the paragraphs hold."""
    table = {}
    for d in P.DOMAINS:
        table[d] = {}
        for step in P.SCALE:
            table[d][step] = {}
            for v in versions(paragraphs[d], step):
                xs = reads.get((d, step, v))
                if not xs:
                    raise SystemExit(f"no story-judge reading for {d} {step} {v}")
                table[d][step][v] = {"target": round(st.mean(xs), 2), "sd": round(st.pstdev(xs), 2), "n": len(xs)}
    return table


def holdout_cells(spec, table):
    """{(domain, step, version)} held out by a spec: "V" (version V in every domain and step), "d:V" (in domain d),
    "d:step:V" (one cell), "none" (nothing). Every step must keep at least one training version."""
    held = set()
    for item in spec:
        if item.lower() == "none":
            continue
        parts = item.split(":")
        if len(parts) > 3 or not all(parts):
            raise SystemExit(f"--holdout {item!r}: expected V, d:V or d:step:V")
        domains = parts[0] if len(parts) > 1 else P.DOMAINS
        steps = [parts[1]] if len(parts) == 3 else P.SCALE
        if set(domains) - set(P.DOMAINS) or set(steps) - set(P.SCALE):
            raise SystemExit(f"--holdout {item!r}: unknown domain or step")
        found = {(d, s, parts[-1]) for d in domains for s in steps if parts[-1] in table[d][s]}
        if not found:
            raise SystemExit(f"--holdout {item!r} names no written cell")
        held |= found
    for d in P.DOMAINS:
        for s in P.SCALE:
            if all((d, s, v) in held for v in table[d][s]):
                raise SystemExit(f"--holdout leaves {d} {s} without a training version")
    return held


def mark(table, held):
    """Sets each cell's split: "heldout" (never in a training profile) or "train"."""
    for d, steps in table.items():
        for s, vs in steps.items():
            for v, c in vs.items():
                c["split"] = "heldout" if (d, s, v) in held else "train"
    return table


def trained(table_d, step):
    """The versions of a step that training profiles use (all of them in a table without splits)."""
    return sorted(v for v, c in table_d[step].items() if c.get("split") != "heldout")


def deal(table_d, n, rng):
    """n cells for one domain: equal shares per step, then per training version within the step, shuffled."""
    base, extra = divmod(n, len(P.SCALE))
    bonus = set(rng.sample(P.SCALE, extra))
    cells = []
    for step in P.SCALE:
        vs = trained(table_d, step)
        start = rng.randrange(len(vs))
        cells += [[step, vs[(start + i) % len(vs)]] for i in range(base + (step in bonus))]
    rng.shuffle(cells)
    return cells


def combo(profile):
    return tuple(tuple(profile["cells"][d]) for d in P.DOMAINS)


def build(n, seed, table, avoid):
    """n profiles from the table's training cells, with n different five-cell combinations, none of them the
    combination of a profile in avoid. A colliding profile swaps one domain's cell with a later profile (the last one
    with an earlier profile, kept only if that one stays new), so the per-domain counts never change."""
    rng = random.Random(seed)
    cells = {d: deal(table[d], n, rng) for d in P.DOMAINS}
    key = lambda k: tuple(tuple(cells[d][k]) for d in P.DOMAINS)
    taken = {combo(g) for g in avoid if all(g["cells"][d] for d in P.DOMAINS)}
    for k in range(n):
        while key(k) in taken:
            d = rng.choice(P.DOMAINS)
            j = rng.randrange(k + 1, n) if k + 1 < n else rng.randrange(k)
            old = key(j)
            cells[d][k], cells[d][j] = cells[d][j], cells[d][k]
            if j < k:  # an earlier profile must keep a combination of its own
                if key(j) in taken:
                    cells[d][k], cells[d][j] = cells[d][j], cells[d][k]
                else:
                    taken.discard(old)
                    taken.add(key(j))
        taken.add(key(k))
    shells = (list(P.SHELLS) * (n // len(P.SHELLS) + 1))[:n]
    rng.shuffle(shells)
    profiles = []
    for k in range(n):
        order = list(P.DOMAINS)
        rng.shuffle(order)
        c = {d: cells[d][k] for d in P.DOMAINS}
        profiles.append({"id": f"T{k + 1:04d}", "shell": shells[k], "order": order, "cells": c, "preamble": False,
                         "targets": {d: table[d][c[d][0]][c[d][1]]["target"] for d in P.DOMAINS}})
    return profiles


def holdout_record(spec, table):
    held = {d: {s: [v for v, c in vs.items() if c["split"] == "heldout"] for s, vs in steps.items()}
            for d, steps in table.items()}
    return {"spec": list(spec), "rule": "a held-out cell (split heldout) never appears in profiles_train.json",
            "heldout": {d: {s: vs for s, vs in steps.items() if vs} for d, steps in held.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=5877)
    ap.add_argument("--holdout", nargs="+", default=list(HOLDOUT), help="V, d:V, d:step:V or none (default: B D)")
    args = ap.parse_args()
    paragraphs = P.load_paragraphs()
    table = cell_targets(paragraphs, readings())
    mark(table, holdout_cells(args.holdout, table))
    profiles = build(args.n, args.seed, table, [p for f in AVOID for p in P.load_json(f)])
    common.write_json(TARGETS, {"sources": [list(s) for s in SOURCES], "judges": list(common.JUDGES),
                                "rule": "mean story-judge percentile over judges and profiles with the cell",
                                "holdout": holdout_record(args.holdout, table), "cells": table})
    OUT.write_text(json.dumps(profiles, indent=1) + "\n")
    n_held = sum(c["split"] == "heldout" for d in table.values() for vs in d.values() for c in vs.values())
    print(f"{len(profiles)} profiles -> {OUT.relative_to(common.PILOT)}; "
          f"{sum(len(v) for d in table.values() for v in d.values())} cells ({n_held} held out: {' '.join(args.holdout)})"
          f" -> {TARGETS.relative_to(common.PILOT)}")
    print("profiles per step and version (held-out versions in brackets, with their story reading):")
    for d in P.DOMAINS:
        count = Counter(tuple(p["cells"][d]) for p in profiles)
        parts = []
        for s in P.SCALE:
            seen = "/".join(f"{v}{count[(s, v)]}" for v in trained(table[d], s))
            held = ",".join(f"{v} {c['target']:.0f}" for v, c in table[d][s].items() if c["split"] == "heldout")
            parts.append(f"{s} {seen}" + (f" [{held}]" if held else ""))
        print(f"  {d}: " + "  ".join(parts))


if __name__ == "__main__":
    main()
