"""Write profiles_gate.json for the validation gate (DESIGN.md, Gate; SPEC 12: 40 profiles sampled with SPEC 6.1).

SPEC 6.1, per draw:
- Draw a similar pair (distance 10-20) and a dissimilar pair (distance 90-120) around a midpoint uniform on [25, 75]
  per domain, along a random unit direction.
- Redraw the direction while any score falls outside [5, 95], and redraw the midpoint after 100 failed directions.
- Redraw the pair unless the 6.2 levels (low < 35 <= middle <= 65 < high) agree in at least 4 of 5 domains (similar)
  or differ in at least 4 of 5 (dissimilar).

Ten draws give 40 people. Each target goes to the nearest cell of mapping.json, and each person draws one version
of that cell's text. Shells are balanced, the domain order is shuffled, and there is no preamble.
"""
import json
import math
import random

from prompts import DOMAINS, HERE, SHELLS

DRAWS = 10
PAIRS = {"sim": (10, 20, "share"), "dis": (90, 120, "differ")}


def level(x):
    return "low" if x < 35 else "high" if x > 65 else "middle"


def sample_pair(rng, lo, hi, rule):
    while True:
        m = [rng.uniform(25, 75) for _ in DOMAINS]
        dist = rng.uniform(lo, hi)
        for _ in range(100):
            u = [rng.gauss(0, 1) for _ in DOMAINS]
            norm = math.sqrt(sum(x * x for x in u))
            a = [mi + dist / 2 * ui / norm for mi, ui in zip(m, u)]
            b = [mi - dist / 2 * ui / norm for mi, ui in zip(m, u)]
            if all(5 <= x <= 95 for x in a + b):
                break
        else:
            continue
        same = sum(level(x) == level(y) for x, y in zip(a, b))
        if (same >= 4) if rule == "share" else (len(DOMAINS) - same >= 4):
            return {"m": m, "dist": dist, "people": [dict(zip(DOMAINS, a)), dict(zip(DOMAINS, b))]}


def nearest(cells, target):
    return min(cells, key=lambda c: abs(c["measured"] - target))


def main():
    rng = random.Random(5875)
    mapping = json.loads((HERE / "mapping.json").read_text())
    people = []
    for k in range(DRAWS):
        for kind, (lo, hi, rule) in PAIRS.items():
            pair = sample_pair(rng, lo, hi, rule)
            for side, targets in zip("ab", pair["people"]):
                people.append({"pair": f"d{k + 1:02d}-{kind}", "side": side, "pair_distance": round(pair["dist"], 1),
                               "targets": {d: round(v, 1) for d, v in targets.items()}})
    shells = (list(SHELLS) * len(people))[:len(people)]
    rng.shuffle(shells)
    profiles = []
    for k, person in enumerate(people):
        order = list(DOMAINS)
        rng.shuffle(order)
        cells, expected = {}, {}
        for d in DOMAINS:
            c = nearest(mapping[d], person["targets"][d])
            cells[d] = [c["step"], rng.choice(c["versions"])]
            expected[d] = c["measured"]
        profiles.append({"id": f"G{k + 1:03d}", "shell": shells[k], "order": order, "cells": cells, "preamble": False,
                         **person, "expected": expected})
    (HERE / "profiles_gate.json").write_text(json.dumps(profiles, indent=1) + "\n")
    print(len(profiles), "profiles")


if __name__ == "__main__":
    main()
