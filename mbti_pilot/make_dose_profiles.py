"""Write dose_profiles.json: 160 personas for the writing-strength pilot.

Per dimension, independently: 32 personas leave it out (level 0, shows the model's default) and 16 get each
pole x level 1-4, split evenly between text versions A and B. Shells: 40 each. Paragraph order is shuffled
per persona so no dimension always comes first.

Length control: 32 more personas (ids L001-L032, "pad": true) with every dimension at level 2 followed by a
neutral filler paragraph, so their text is about as long as level 4 but carries only level-2 content.
"""
import json
import random

SHELLS = ["Ethan", "Owen", "Megan", "Claire"]
POLES = {"E": "EI", "N": "NS", "T": "TF", "J": "JP"}
N = 160

rng = random.Random(5871)
cells = {}
for d, poles in POLES.items():
    c = [None] * 32 + [[pole, level, ver] for pole in poles for level in (1, 2, 3, 4) for ver in "AB" for _ in range(8)]
    rng.shuffle(c)
    cells[d] = c
shells = SHELLS * (N // len(SHELLS))
rng.shuffle(shells)
profiles = []
for k in range(N):
    order = list(POLES)
    rng.shuffle(order)
    profiles.append({"id": f"D{k + 1:03d}", "shell": shells[k], "order": order, "dims": {d: cells[d][k] for d in POLES}})

# Separate generator, so adding the control left the 160 dose personas unchanged.
rng = random.Random(5872)
cells = {}
for d, poles in POLES.items():
    c = [[pole, 2, ver] for pole in poles for ver in "AB" for _ in range(8)]
    rng.shuffle(c)
    cells[d] = c
shells = SHELLS * 8
rng.shuffle(shells)
for k in range(32):
    order = list(POLES)
    rng.shuffle(order)
    profiles.append({"id": f"L{k + 1:03d}", "shell": shells[k], "order": order,
                     "dims": {d: cells[d][k] for d in POLES}, "pad": True})

with open("dose_profiles.json", "w") as f:
    json.dump(profiles, f, indent=1)
