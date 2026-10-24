"""Write profiles.json for the calibration pilot (DESIGN.md, Design).

Per domain, independently: 16 profiles leave it unwritten ("omit", shows the model's default) and 16 get each of the
nine steps L4..H4, split 8/8 between text versions A and B; 160 profiles, shells 40 each, domain order shuffled per
profile. Each profile runs twice, without and with the shared preamble (ids ...n / ...p), so the preamble effect is
measured within profile. Plus 32 shell-only baselines: 4 per shell and preamble condition.
"""
import json
import random

from prompts import DOMAINS, HERE, SHELLS, STEPS

N = 160

rng = random.Random(5873)
cells = {}
for d in DOMAINS:
    c = [None] * 16 + [[step, version] for step in STEPS for version in "AB" for _ in range(8)]
    rng.shuffle(c)
    cells[d] = c
shells = list(SHELLS) * (N // len(SHELLS))
rng.shuffle(shells)
profiles = []
for k in range(N):
    order = list(DOMAINS)
    rng.shuffle(order)
    for pre in (False, True):
        profiles.append({"id": f"P{k + 1:03d}{'p' if pre else 'n'}", "shell": shells[k], "order": order,
                         "cells": {d: cells[d][k] for d in DOMAINS}, "preamble": pre})
for shell in SHELLS:
    for pre in (False, True):
        for r in range(4):
            profiles.append({"id": f"B_{shell}{'p' if pre else 'n'}{r}", "shell": shell, "order": list(DOMAINS),
                             "cells": {d: None for d in DOMAINS}, "preamble": pre})

(HERE / "profiles.json").write_text(json.dumps(profiles, indent=1) + "\n")
print(len(profiles), "profiles")
