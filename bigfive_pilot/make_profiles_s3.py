"""Write profiles_s3.json for stage 3 of the calibration pilot (DESIGN.md, Stages; writing_brief_v2.md).

The new cells come from paragraphs_v2/: the lean steps M- and M+ in versions A and B, and steps 1-4 of each new pole
version pair (C, D). Each new cell gets 16 profiles, split 8/8 between its two versions. The domain with the most new
cells sets the number of profiles. In the other domains, the remaining profiles get v1 cells spread evenly over the
nine steps and versions A/B, so the new text is measured among the same kinds of neighbours as in stage 2, and part
of stage 2 is replicated. No preamble (DECISIONS.md, stage 2 results) and no omit cells.
"""
import json
import random

from prompts import DOMAINS, HERE, LEAN, PARAGRAPH_V2, SHELLS, STEPS

PER_CELL = 16


def new_cells(doc):
    """[(step, (version, version)), ...] for one domain's stage 3 file."""
    cells = [(step, tuple(sorted(doc["lean"][pole]))) for step, pole in LEAN.items() if pole in doc.get("lean", {})]
    for pole, letter in (("low", "L"), ("high", "H")):
        versions = tuple(sorted(doc.get(pole, {})))
        if versions:
            cells += [(f"{letter}{k}", versions) for k in range(1, 5)]
    return cells


def main():
    rng = random.Random(5874)
    docs = {d: json.loads((PARAGRAPH_V2 / f"{d}.json").read_text()) for d in DOMAINS}
    new = {d: new_cells(docs[d]) for d in DOMAINS}
    n = PER_CELL * max(len(c) for c in new.values())
    cells = {}
    for d in DOMAINS:
        c = [[step, v] for step, versions in new[d] for v in versions for _ in range(PER_CELL // len(versions))]
        c += ([[step, v] for v in "AB" for step in STEPS] * n)[:n - len(c)]
        rng.shuffle(c)
        cells[d] = c
    shells = (list(SHELLS) * n)[:n]
    rng.shuffle(shells)
    profiles = []
    for k in range(n):
        order = list(DOMAINS)
        rng.shuffle(order)
        profiles.append({"id": f"S{k + 1:03d}", "shell": shells[k], "order": order,
                         "cells": {d: cells[d][k] for d in DOMAINS}, "preamble": False})
    (HERE / "profiles_s3.json").write_text(json.dumps(profiles, indent=1) + "\n")
    print(len(profiles), "profiles; new cells:", {d: [s for s, _ in c] for d, c in new.items()})


if __name__ == "__main__":
    main()
