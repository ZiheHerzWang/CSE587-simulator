"""Text identity and leakage audit (PLAN2 Task 4, amendment 5). CPU only; reads text and profile files, no states.

- Held-out wording: every version-B/D paragraph against every version-A/C paragraph (word 8-gram overlap and 5-gram
  Jaccard). Any shared 8-gram stops: "unseen wording" would not be unseen.
- Scenes: an exact repeat across or within the three scene files stops; the largest cross-file 8-gram overlap is
  reported.
- Counts per split, version group and domain: distinct paragraph texts (cells), profiles, prompts (rows) and
  replies, so every result can state how many independent texts it rests on.
- Text families: paragraphs of one version linked by shared 8-grams (nested parts and shared phrasing); inside
  probe-train, grouped CV over cells therefore measures "new step, related wording", not independent wording.
Writes results/audit.txt (write-once: a rerun must reproduce it exactly).
"""
import re
import sys
from collections import defaultdict

import config
import splits
import prompts as P

WORD = re.compile(r"[a-z']+")


def grams(text, n):
    w = WORD.findall(text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def check_heldout_overlap(d, train, held):
    """[(held cell, closest train cell, shared 8-grams, max 5-gram Jaccard)]; exits on any shared 8-gram."""
    rows = []
    for hk, ht in sorted(held.items()):
        g8, g5 = grams(ht, 8), grams(ht, 5)
        best = max(((len(g8 & grams(tt, 8)), tk) for tk, tt in train.items()), default=(0, None))
        j5 = max((jaccard(g5, grams(tt, 5)) for tt in train.values()), default=0.0)
        rows.append((hk, best[1], best[0], j5))
        if best[0]:
            sys.exit(f"{d} {hk}: shares {best[0]} word 8-grams with training text {best[1]}; held-out wording leaks")
    return rows


def families(texts):
    keys = sorted(texts)
    parent = {k: k for k in keys}

    def root(k):
        while parent[k] != k:
            k = parent[k]
        return k
    g8 = {k: grams(texts[k], 8) for k in keys}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if g8[a] & g8[b]:
                parent[root(a)] = root(b)
    groups = defaultdict(list)
    for k in keys:
        groups[root(k)].append(f"{k[0]}{k[1]}")
    return sorted(sorted(g) for g in groups.values())


def check_scenes(files):
    """Exits on an exact scene-text repeat; returns the largest cross-file word-8-gram overlap and its pair."""
    seen = {}
    for name, scenes in files.items():
        for s in scenes:
            key = " ".join(WORD.findall(s["text"].lower()))
            if key in seen:
                sys.exit(f"scene text repeats: {seen[key]} and {name}:{s['id']}")
            seen[key] = f"{name}:{s['id']}"
    best = (0, None)
    names = list(files)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for sa in files[a]:
                ga = grams(sa["text"], 8)
                for sb in files[b]:
                    n = len(ga & grams(sb["text"], 8))
                    if n > best[0]:
                        best = (n, (f"{a}:{sa['id']}", f"{b}:{sb['id']}"))
    return best


def version_group(v, heldout):
    return "held-out" if v in heldout else "seen"


def counts(paragraphs, cells):
    """{split: {group: {domain: {cells, profiles, rows, replies}}}} and distinct full trait texts per split."""
    gate = P.load_json("profiles_gate.json")
    plan = {"probe_train": (splits.probe_train_profiles(), 8, 4), "probe_val": (splits.probe_val_profiles(), 16, 1),
            "test": (gate, len(P.load_json("scenes_heldout.json")), 3)}
    out, traits = {}, {}
    for split, (profiles, n_scenes, n_samples) in plan.items():
        groups = defaultdict(lambda: defaultdict(lambda: {"cells": set(), "profiles": 0}))
        for p in profiles:
            for d, c in p["cells"].items():
                if c:
                    g = groups[c[1] if split == "probe_val" else version_group(c[1], {"B", "D"})][d]
                    g["cells"].add(tuple(c))
                    g["profiles"] += 1
        out[split] = {grp: {d: {"cells": len(v["cells"]), "profiles": v["profiles"], "rows": v["profiles"] * n_scenes,
                                "replies": v["profiles"] * n_scenes * n_samples} for d, v in sorted(by.items())}
                      for grp, by in sorted(groups.items())}
        traits[split] = len({P.traits(p, paragraphs) for p in profiles if P.traits(p, paragraphs)})
    return out, traits


def audit(write=True):
    paragraphs = P.load_paragraphs()
    cells = P.load_json("train/targets.json")["cells"]
    result = {"train_texts": {}, "overlap": {}, "families": {}, "max_shared_8grams_heldout_vs_train": 0}
    max_j5 = 0.0
    for d in P.DOMAINS:
        by = {s: {(st, v): P.trait_text(d, (st, v), paragraphs) for st in cells[d] for v in cells[d][st]
                  if cells[d][st][v]["split"] == s} for s in ("train", "heldout")}
        used = {tuple(p["cells"][d]) for p in splits.probe_train_profiles()}
        if used != set(by["train"]):
            sys.exit(f"{d}: probe-train uses {len(used)} cells, targets.json lists {len(by['train'])} training cells")
        result["train_texts"][d] = len(set(by["train"].values()))
        rows = check_heldout_overlap(d, by["train"], by["heldout"])
        result["overlap"][d] = rows
        result["max_shared_8grams_heldout_vs_train"] = max([result["max_shared_8grams_heldout_vs_train"]] + [r[2] for r in rows])
        max_j5 = max([max_j5] + [r[3] for r in rows])
        result["families"][d] = {s: families(t) for s, t in by.items()}
    scene_files = {f: P.load_json(f) for f in ("scenes_train.json", "scenes.json", "scenes_heldout.json")}
    result["scenes_max_shared_8grams"] = check_scenes(scene_files)
    result["counts"], result["trait_texts"] = counts(paragraphs, cells)
    result["max_j5_heldout_vs_train"] = max_j5
    lines = ["Text identity and leakage audit (PLAN2 Task 4)",
             f"held-out (B/D) vs training (A/C) paragraphs: max shared word 8-grams "
             f"{result['max_shared_8grams_heldout_vs_train']}, max 5-gram Jaccard {max_j5:.3f}",
             f"scene files: no exact repeats; largest cross-file 8-gram overlap {result['scenes_max_shared_8grams']}",
             f"distinct training paragraph texts per domain: {result['train_texts']}",
             f"distinct full trait texts per split: {result['trait_texts']}",
             "text families (linked by shared 8-grams):"]
    lines += [f"  {d} {s}: {len(f)} families: {f}" for d in P.DOMAINS for s, f in result["families"][d].items()]
    lines.append("counts (cells = distinct paragraph texts; rows = prompts; replies = samples):")
    lines += [f"  {split:<11} {grp:<8} {d}: {v}" for split, by in result["counts"].items() for grp, doms in by.items()
              for d, v in doms.items()]
    text = "\n".join(lines) + "\n"
    if write:
        path = config.RESULTS / "audit.txt"
        if path.exists() and path.read_text() != text:
            sys.exit(f"{path} exists with other content; audit outputs are write-once")
        path.write_text(text)
        print(text, end="")
    return result


if __name__ == "__main__":
    audit()
