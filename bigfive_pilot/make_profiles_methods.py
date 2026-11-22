"""Write profiles_methods.json: every gate profile (profiles_gate.json) under every method of methods.py, so the
baselines and the behavior-calibrated text are compared on the same 40 people (methods.md).

Each entry keeps the gate person (targets, shell, pair) and carries its method's trait text, precomputed, in
"trait_text". With the patch to prompts.traits proposed in methods.md, calib.py uses that text in place of cells.
- calibrated: the gate's own cells and versions, i.e. exactly the text the gate ran (checked here against
  prompts.traits). The entry also keeps cells and expected, so it runs the same without the patch.
- num, adj, personallm: the domain order their source fixes (methods.ORDER); items and none keep the gate's order.
- items: BFI-2 slots, filled from data/bfi2.json only at run time (methods.render); this file holds no item text.
- none: empty trait text, the shell alone (the model's default, per person).
"levels" records what the text encodes per domain. Seeds are per person (SEED/<gate id>); they decide which BFI-2 items
take the higher of two adjacent scores (methods.item_ranking) and nothing else here.
"""
import json

import methods as M
import prompts as P

SEED = 5876  # make_profiles_gate.py used 5875


def build():
    paragraphs = P.load_paragraphs()
    out = []
    for g in P.load_json("profiles_gate.json"):
        seed = f"{SEED}/{g['id']}"
        for method, fn in M.METHODS.items():
            order = list(M.ORDER.get(method, g["order"]))
            if method == "calibrated":
                text = fn(g["targets"], seed, order, versions={d: g["cells"][d][1] for d in P.DOMAINS})
                if text != P.traits(g, paragraphs):
                    raise SystemExit(f"{g['id']}: mapping.json or the paragraphs no longer give the gate's text")
                extra = {"levels": g["cells"], "cells": g["cells"], "expected": g["expected"]}
            else:
                extra = {"levels": M.levels(method, g["targets"], seed)}
                text = fn(g["targets"], seed, order)
            out.append({"id": f"{g['id']}_{method}", "method": method, "gate": g["id"], "shell": g["shell"],
                        "order": order, "preamble": False, "targets": g["targets"], "pair": g["pair"],
                        "side": g["side"], "pair_distance": g["pair_distance"], "seed": seed, **extra,
                        "trait_text": text})
    return out


def main():
    profiles = build()
    (P.HERE / "profiles_methods.json").write_text(json.dumps(profiles, indent=1) + "\n")
    print(len(profiles), "profiles:", len(profiles) // len(M.METHODS), "gate people x", len(M.METHODS), "methods")


if __name__ == "__main__":
    main()
