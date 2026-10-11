"""Write targets.json: 16 types x 2, continuous lean per dimension, shells balanced on every letter."""
import json
import random

SHELLS = ["Ethan", "Owen", "Megan", "Claire"]
DIMS = ["E", "N", "T", "J"]  # value = share of the first letter; 1 - value is I, S, F, P

rng = random.Random(587)
profiles = []
for rep in range(2):
    for t in range(16):
        b = [(t >> k) & 1 for k in range(4)]  # 1 = first letter (E, N, T, J)
        # XOR of two bits per shell index: each shell gets each letter in 2 of its 4 types per rep
        shell = 2 * (b[0] ^ b[2]) + (b[1] ^ b[3]) if rep == 0 else 2 * (b[0] ^ b[3]) + (b[1] ^ b[2])
        strength = [round(rng.uniform(0.55, 0.95), 2) for _ in DIMS]
        target = {d: s if bit else round(1 - s, 2) for d, s, bit in zip(DIMS, strength, b)}
        code = "".join(("ENTJ"[k] if b[k] else "ISFP"[k]) for k in range(4))
        profiles.append({"id": f"P{len(profiles) + 1:02d}", "shell": SHELLS[shell], "type": code, "target": target})

with open("targets.json", "w") as f:
    json.dump(profiles, f, indent=1)
