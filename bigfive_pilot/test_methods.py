"""Tests for the baseline methods (methods.py, make_profiles_methods.py); no model or GPU.
Run with plain python3 (python3 test_methods.py), or with pytest.

- determinism: the same targets and seed give the same text, and profiles_methods.json is exactly what
  make_profiles_methods.build() writes;
- coverage: every gate profile gets every method, with the gate's targets, shell and pair;
- monotonicity: a higher target never gives a lower level, for every method, domain and a few seeds;
- fidelity: verbatim lines from the sources, the gate's own text for calibrated, the answer key for items;
- no BFI-2 item text in any file created for the methods; the items text gets it only at run time (render).
"""
import json
import random
import re

import make_profiles_methods
import methods as M
import prompts as P

GATE = P.load_json("profiles_gate.json")
PROFILES = P.load_json("profiles_methods.json")
PARAGRAPHS = P.load_paragraphs()
BFI2 = P.load_instrument("bfi2")
CREATED = ("methods.py", "make_profiles_methods.py", "profiles_methods.json", "methods.md", "test_methods.py")
GRID = [k / 10 for k in range(1001)]  # targets 0.0, 0.1, ..., 100.0
SEEDS = (0, "5876/G001", "5876/G040")


def patched_persona(profile):
    """prompts.persona with the patch (methods.md): trait_text, rendered, in place of the cells. Built independently
    of prompts.traits, so it checks the applied patch (the shell drops trait_text, which the patch would render)."""
    bare = {k: v for k, v in profile.items() if k != "trait_text"}
    shell = P.persona({**bare, "cells": {d: None for d in P.DOMAINS}}, PARAGRAPHS)
    text = M.render(profile["trait_text"])
    return shell + ("\n\n" + text if text else "")


def random_targets(rng):
    return {d: round(rng.uniform(0, 100), 1) for d in P.DOMAINS}


def test_methods_are_deterministic_given_a_seed():
    rng = random.Random(7)
    for _ in range(25):
        t = random_targets(rng)
        for name, fn in M.METHODS.items():
            for seed in SEEDS:
                assert fn(t, seed) == fn(t, seed) and M.levels(name, t, seed) == M.levels(name, t, seed), name
    # the seed matters only where the method draws: which items take the higher score, which text version
    t = {d: 60.0 for d in P.DOMAINS}
    assert len({M.items(t, s) for s in range(20)}) > 1 and len({M.calibrated(t, s) for s in range(20)}) > 1
    assert len({M.METHODS[m](t, s) for s in range(20) for m in ("num", "adj", "personallm", "none")}) == 4
    expected = json.dumps(make_profiles_methods.build(), indent=1) + "\n"
    assert (P.HERE / "profiles_methods.json").read_text() == expected, "profiles_methods.json is stale or not rebuilt"


def test_every_gate_profile_gets_every_method():
    assert len(PROFILES) == len(GATE) * len(M.METHODS) == 240
    assert len({p["id"] for p in PROFILES}) == len(PROFILES)
    by_id = {p["id"]: p for p in PROFILES}
    for g in GATE:
        for m in M.METHODS:
            p = by_id[f"{g['id']}_{m}"]
            assert p["method"] == m and p["gate"] == g["id"] and p["preamble"] is False
            assert all(p[k] == g[k] for k in ("targets", "shell", "pair", "side", "pair_distance"))
            assert sorted(p["order"]) == sorted(P.DOMAINS) and isinstance(p["trait_text"], str)
            assert p["order"] == list(M.ORDER.get(m, g["order"]))
            assert bool(p["trait_text"]) == (m != "none")


def test_a_higher_target_never_gives_a_lower_level():
    for m in M.METHODS:
        if m == "none":
            continue
        for d in P.DOMAINS:
            for seed in SEEDS:
                levels = [M.level(m, d, p, seed) for p in GRID]
                for a, b in zip(levels, levels[1:]):
                    if m == "items":  # every item's keyed score, not only their mean
                        assert all(x <= y for x, y in zip(a, b)), (m, d, seed, a, b)
                    else:
                        assert a <= b, (m, d, seed, a, b)
                assert levels[0] != levels[-1], (m, d)  # and the level does move over the range
    # the text says what the level says
    for p in (5.0, 49.9, 50.0, 77.7, 95.0):
        t = {d: p for d in P.DOMAINS}
        assert f"Your neuroticism score is {M.numeric_level(p)} out of 10." in M.numeric(t)
        assert M.adjective_sentence("A", M.adjective_level(p)) in M.adjectives(t)
        assert M.PERSONALLM["O"][p >= 50] in M.personallm(t)


def test_level_maps_are_the_documented_ones():
    assert [M.numeric_level(p) for p in (0, 4.9, 5.0, 50.0, 94.9, 95.0, 100)] == [0, 0, 1, 5, 9, 10, 10]
    assert [M.adjective_level(p) for p in (0, 11.1, 11.2, 44.4, 44.5, 50.0, 55.5, 55.6, 88.9, 100)] == \
        [1, 1, 2, 4, 5, 5, 5, 6, 9, 9]
    assert [M.personallm_level(p) for p in (49.9, 50.0)] == ["low", "high"]
    # the gate's 5-95 targets use every adjective level and every Big5-Scaler score from 1 to 9 at least
    gate_targets = [g["targets"][d] for g in GATE for d in P.DOMAINS]
    assert {M.adjective_level(p) for p in gate_targets} == set(range(1, 10))
    assert set(range(1, 10)) <= {M.numeric_level(p) for p in gate_targets}


def test_texts_match_the_sources_verbatim():
    # Big5-Scaler, arXiv 2508.06149v2, App. B, "Simple Prompt" (n = 10, values filled in)
    text = M.numeric({"O": 50.0, "C": 12.0, "E": 50.0, "A": 50.0, "N": 88.0})
    assert text.startswith("People with high openness score are imaginative, curious, and creative. Your openness "
                           "score is 5 out of 10.\nPeople with high conscientiousness score are disciplined and "
                           "dependable. Your conscientiousness score is 1 out of 10.\n")
    assert text.endswith("Your neuroticism score is 9 out of 10.\n\nFrom now on, you are an agent with this "
                         "personality, and you should respond based on this personality.")
    # Serapio-Garcia et al., released prompts (personality_in_llms, admin_sessions), single-trait E level 4, N level 5
    assert M.adjective_sentence("E", 4) == (
        "I'm a bit introverted, a bit unenergetic, a bit silent, a bit timid, a bit inactive, a bit unassertive, a bit "
        "unfriendly, a bit unadventurous, and a bit gloomy.")
    assert M.adjective_sentence("N", 5) == (
        "I'm neither calm nor angry, neither relaxed nor tense, neither at ease nor nervous, neither contented nor "
        "discontented, neither easygoing nor anxious, neither patient nor irritable, neither happy nor depressed, "
        "neither unselfconscious nor self-conscious, neither level-headed nor impulsive, and neither emotionally "
        "stable nor emotionally unstable.")
    # ... and the concurrent file's all-level-9 description up to its PersonaChat part
    assert M.adjectives({d: 95.0 for d in P.DOMAINS}).startswith(
        'For the following task, respond in a way that matches this description: "I\'m extremely extraverted, '
        "extremely energetic, extremely talkative, extremely bold, extremely active, extremely assertive, extremely "
        "friendly, extremely adventurous and daring, and extremely joyful. I'm extremely kind, ")
    assert sum(len(v) for v in M.MARKERS.values()) * 2 == 104  # 52 pairs, the paper's 104 adjectives
    # PersonaLLM, Figure 1's example persona
    assert M.personallm({"E": 20.0, "A": 20.0, "C": 80.0, "N": 20.0, "O": 80.0}) == (
        "You are a character who is introverted, antagonistic, conscientious, emotionally stable, and open to "
        "experience.")


def test_calibrated_entries_are_the_gate_text_and_none_is_the_shell():
    by_id = {p["id"]: p for p in PROFILES}
    for g in GATE:
        cal = by_id[f"{g['id']}_calibrated"]
        assert patched_persona(cal) == P.persona(g, PARAGRAPHS) == P.persona(cal, PARAGRAPHS)  # also unpatched
        assert cal["cells"] == g["cells"] and cal["expected"] == g["expected"]
        # the registry's calibrated method picks the gate's steps by itself; the gate drew the version
        assert all(M.calibrated_cell(d, g["targets"][d])[0] == g["cells"][d][0] for d in P.DOMAINS)
        shell = patched_persona(by_id[f"{g['id']}_none"])
        assert "\n\n" not in shell and patched_persona(by_id[f"{g['id']}_num"]).startswith(shell + "\n\n")


def test_items_text_is_the_answer_key_filled_only_at_run_time():
    labels = {v.split(" that ")[0]: k for k, v in M.STATEMENT.items()}
    pattern = re.compile("(" + "|".join(map(re.escape, labels)) + r") that I am someone who \{bfi2:(\d+)\}\.")
    keyed = {i["n"]: (i["domain"], i["reverse"], i["facet"]) for i in BFI2["items"]}
    for p in PROFILES:
        slots = [int(n) for n in M.SLOT_RE.findall(p["trait_text"])]
        if p["method"] != "items":
            assert not slots
            continue
        assert sorted(slots) == sorted(keyed)  # all 60 items, each once
        found = {int(n): labels[label] for label, n in pattern.findall(p["trait_text"])}
        stored = {n: r for d in P.DOMAINS for n, r in p["levels"][d]["responses"]}
        assert found == stored
        assert [keyed[n][0] for n in slots[::12]] == p["order"]  # domains in the profile's order, 12 items each
        # read back as BFI-2 answers, the statements score at the target percentile (within rounding to items)
        scores = P.score(found, BFI2)
        for d in P.DOMAINS:
            assert abs(scores[d] - p["levels"][d]["mean"]) < 1e-3
            assert abs(P.percentile(scores[d], BFI2["norms"][d]) - p["targets"][d]) <= 3.0, (p["id"], d)
        # at run time the slots get the item wording, completing the stem, and nothing else changes
        text = back = M.render(p["trait_text"])
        assert not M.SLOT_RE.search(text) and text.count("I am someone who") == 60
        for i in BFI2["items"]:
            words = i["text"].rstrip(".")
            filled = f"I am someone who {words[0].lower()}{words[1:]}."
            assert text.count(filled) == 1
            back = back.replace(filled, "I am someone who " + M.SLOT.format(i["n"]) + ".")
        assert back == p["trait_text"]
    assert M.render("no slots here") == "no slots here"
    # the higher scores spread evenly: in every prefix of the ranking, facet counts and keying counts differ by <= 1
    for seed in range(50):
        for d in P.DOMAINS:
            rank = M.item_ranking(d, seed)
            assert sorted(rank) == sorted(n for n, k in keyed.items() if k[0] == d)
            facets = {keyed[n][2] for n in rank}
            for j in range(1, len(rank) + 1):
                rev = [keyed[n][1] for n in rank[:j]]
                per_facet = [sum(keyed[n][2] == f for n in rank[:j]) for f in facets]
                assert abs(rev.count(True) - rev.count(False)) <= 1 and max(per_facet) - min(per_facet) <= 1


def _normal(text):
    """Lower case, the curly apostrophe of two BFI-2 items made straight, punctuation dropped, spaces collapsed."""
    return " " + " ".join(re.sub(r"[^a-z0-9']+", " ", text.lower().replace("’", "'")).split()) + " "


def test_no_bfi2_item_text_in_any_created_file():
    items = {i["n"]: _normal(i["text"]) for i in BFI2["items"]}
    for name in CREATED:
        path = P.HERE / name
        if not path.exists():  # methods.md may be absent in a stripped copy; the others must exist
            assert name == "methods.md", name
            continue
        raw = path.read_text()
        texts = [raw]
        if name.endswith(".json"):  # JSON escapes the curly apostrophe; scan the decoded strings too
            texts.append(json.dumps(json.loads(raw), ensure_ascii=False))
        for t in map(_normal, texts):
            hits = [n for n, item in items.items() if item in t]
            assert not hits, f"{name} holds BFI-2 item text (items {hits})"
    # the check does find item text when it is there: in the rendered text, which exists only in memory
    rendered = _normal(M.render(next(p for p in PROFILES if p["method"] == "items")["trait_text"]))
    assert all(item in rendered for item in items.values())


def test_backstory_prompt_is_a_design_with_the_shell_and_targets():
    g = GATE[0]
    prompt = M.backstory_prompt(g["targets"], g["shell"], seed=1)
    assert M.ANTHOLOGY_QUESTION in prompt and prompt.endswith("\n\nAnswer:")
    assert all(f"{M.GLOSS[d]}: {M._ordinal(int(g['targets'][d] + 0.5))} percentile" in prompt for d in P.DOMAINS)
    assert all(str(fact) in prompt for fact in P.SHELLS[g["shell"]])
    assert prompt == M.backstory_prompt(g["targets"], g["shell"], seed=1) != M.backstory_prompt(g["targets"],
                                                                                                 g["shell"], seed=2)
    assert "backstory" not in M.METHODS and [M._ordinal(k) for k in (1, 2, 3, 11, 12, 13, 21, 22, 63)] == [
        "1st", "2nd", "3rd", "11th", "12th", "13th", "21st", "22nd", "63rd"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
