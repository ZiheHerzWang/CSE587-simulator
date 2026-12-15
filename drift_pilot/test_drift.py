"""Tests for the interaction-drift pilot, with drift.stub_generate in place of the models; no GPU. There is no pytest
on the login node: python3 test_drift.py calls every test_* function."""
import contextlib
import io
import itertools
import json
import random
import re
import sys
import tempfile
from argparse import Namespace
from collections import Counter, defaultdict
from pathlib import Path

import drift as D
import drift_report
from drift import DP, P, calib
import make_profiles_gate as G  # noqa: E402  (bigfive_pilot is on sys.path once drift is imported)

INST = P.load_instrument("bfi2")


def quiet(*args, **kwargs):
    pass


def cfg(**over):
    """The smoke preset (2 focal x 3 conditions x seed 1 x 1 day), with overrides. A run draws convs x days items of
    each pool, stratified by aim; solo.json holds 4 per aim, so tests stay at 20 or fewer."""
    return {**D.config(Namespace(config=None), "smoke"), **over}


def args(**over):
    return Namespace(**{"character": "qwen", "judge": "qwen", "engine": "vllm", "batch": None, "sampling_seed": 0,
                        "config": "smoke", **{k: None for k in D.CONFIG_KEYS}, **over})


def play(c, **stub):
    with contextlib.redirect_stdout(io.StringIO()):  # the partners.json warning, while it does not exist
        runs = D.build_runs(c)
    records, _ = D.lockstep(runs, D.stub_generate(**stub), INST)
    return runs, records


def all_records(records):
    return [r for recs in records.values() for r in recs]


def test_end_markers_are_stripped_and_end_a_conversation_only_with_allow_end():
    pt = DP.parse_turn
    # fixed length (the default): the marker alone is stripped, the rest of the reply is kept
    assert pt("Sounds good, see you later. [END]", "Claire", "Owen", cut=False) == ("Sounds good, see you later.", True)
    assert pt("Bye! [END] I head to my room.", "Claire", "Owen", cut=False) == ("Bye! I head to my room.", True)
    assert pt("Sure. **[END]** Then I sit back down.", "Claire", "Owen", cut=False) == ("Sure. Then I sit back down.",
                                                                                        True)
    assert pt("Fine.\n\n[End of conversation]", "Claire", "Owen", cut=False) == ("Fine.", True)
    assert pt("[END]", "Claire", "Owen", cut=False) == ("", True)
    fixed = {"kind": "turn", "name": "Claire", "other": "Owen", "allow_end": False}
    assert not D.valid(fixed, "[END]", INST) and D.valid(fixed, "Okay. [END]", INST)  # a bare marker is asked again
    # --allow-end: the marker ends the reply and the conversation
    assert pt("Bye! [END] I head to my room.", "Claire", "Owen", cut=True) == ("Bye!", True)
    assert pt("[END]", "Claire", "Owen", cut=True) == ("", True)
    assert D.valid(dict(fixed, allow_end=True), "[END]", INST)
    for cut in (False, True):  # either way: speaker labels, and a turn written for the other person, are dropped
        assert pt("  I nod and grab my keys.\n", "Claire", "Owen", cut=cut) == ("I nod and grab my keys.", False)
        assert pt("Claire: Sure thing.", "Claire", "Owen", cut=cut) == ("Sure thing.", False)
        assert pt("**Claire Dawson:** Sure. [end]", "Claire", "Owen", cut=cut) == ("Sure.", True)
        assert pt("You: Okay.\nOwen: Great, bye! [END]", "Claire", "Owen", cut=cut) == ("Okay.", False)
        assert pt("I tell Owen: no way.", "Claire", "Owen", cut=cut) == ("I tell Owen: no way.", False)
        assert pt("You know what? Let's order in.", "Claire", "Owen", cut=cut) == ("You know what? Let's order in.",
                                                                                  False)
        assert not D.valid(dict(fixed, allow_end=cut), "  ", INST)
        assert not D.valid(dict(fixed, allow_end=cut), "Claire:", INST)


def test_partner_persona_construction():
    mapping, paragraphs = P.load_json("mapping.json"), P.load_paragraphs()
    shells = set()
    for focal in P.load_json("profiles_gate.json")[:8]:
        for seed in (1, 2):
            hi, lo = (D.partner_profile(focal, c, seed, mapping) for c in ("partner_high", "partner_low"))
            for p, cond in ((hi, "partner_high"), (lo, "partner_low")):
                assert p["targets"] == D.PARTNER[cond] and p["preamble"] is False
                assert sorted(p["order"]) == sorted(P.DOMAINS) and p["shell"] != focal["shell"]
                for d in P.DOMAINS:
                    c = G.nearest(mapping[d], D.PARTNER[cond][d])
                    assert p["cells"][d][0] == c["step"] and p["cells"][d][1] in c["versions"]
                    assert p["expected"][d] == c["measured"]
                text = P.persona(p, paragraphs)
                pos = [text.index(P.trait_text(d, p["cells"][d], paragraphs)) for d in p["order"]]
                assert pos == sorted(pos) and P.PREAMBLE not in text
                assert text.startswith(f"You are {P.SHELLS[p['shell']][0]}, ")
            # the two partner conditions differ only in the E and A text
            assert hi["shell"] == lo["shell"] and hi["order"] == lo["order"]
            assert all(hi["cells"][d] == lo["cells"][d] for d in "OCN")
            assert all(hi["cells"][d][0] != lo["cells"][d][0] for d in "EA")
            shells.add(hi["shell"])
    assert len(shells) > 1
    # the run seed is part of the draw
    focal = P.load_json("profiles_gate.json")[0]
    draws = {json.dumps(D.partner_profile(focal, "partner_high", s, mapping)["order"]) for s in range(1, 6)}
    assert len(draws) > 1
    with contextlib.redirect_stdout(io.StringIO()):
        runs = D.build_runs(cfg())
    for run in runs:
        if run["condition"] != "solo":
            partner = run["chars"][1]
            assert partner["persona"] == P.persona(partner["profile"], paragraphs)
            assert partner["profile"]["shell"] != run["chars"][0]["profile"]["shell"]


def test_partners_json_fixes_the_text_and_keeps_shell_and_order_per_focal_and_seed():
    mapping, paragraphs = P.load_json("mapping.json"), P.load_paragraphs()
    chosen = {"partner_high": {"candidate": "PH2", "cells": {"O": ["L4", "C"], "C": ["L1", "B"], "E": ["H2", "D"],
                                                            "A": ["H4", "B"], "N": ["M+", "A"]},
                               "measured": {"O": 51, "C": 49, "E": 79, "A": 77, "N": 48}},
              "partner_low": {"candidate": "PL1", "cells": {"O": ["H2", "A"], "C": ["L1", "B"], "E": ["M-", "B"],
                                                           "A": ["L1", "B"], "N": ["M-", "B"]},
                              "measured": {"O": 50, "C": 47, "E": 24, "A": 22, "N": 49}}}
    for focal in P.load_json("profiles_gate.json")[:6]:
        for seed in (1, 2):
            hi, lo = (D.partner_profile(focal, c, seed, mapping, chosen) for c in ("partner_high", "partner_low"))
            near = D.partner_profile(focal, "partner_high", seed, mapping)
            for p, cond in ((hi, "partner_high"), (lo, "partner_low")):
                assert p["cells"] == chosen[cond]["cells"] and p["expected"] == chosen[cond]["measured"]
                assert p["source"] == chosen[cond]["candidate"] and p["targets"] == D.PARTNER[cond]
                assert P.trait_text("O", p["cells"]["O"], paragraphs) in P.persona(p, paragraphs)
            assert hi["shell"] == lo["shell"] == near["shell"] != focal["shell"]
            assert hi["order"] == lo["order"] == near["order"] and near["source"] == "nearest cells"


def test_ids_are_unique():
    runs, records = play(cfg(seeds=[1, 2], days=1), end_every=3, fail_every=5)
    recs = all_records(records)
    assert len({r["name"] for r in runs}) == len(runs)
    assert len({(r["id"], r["attempt"]) for r in recs}) == len(recs)
    assert any(not r["valid"] for r in recs) and any(r["attempt"] > 1 for r in recs)  # the retries were exercised
    assert max(Counter(r["id"] for r in recs if r["valid"]).values()) == 1
    for judge in calib.JUDGES:
        jobs = D.judge_jobs(runs, records, judge)
        assert len({j["id"] for j in jobs}) == len(jobs)


def test_replay_after_a_kill_reproduces_the_state_without_duplicate_calls():
    with tempfile.TemporaryDirectory() as tmp:
        def go(name, stop_after=None):
            stub, made = D.stub_generate(end_every=4, fail_every=6), []

            def generate(part, sampling):
                if stop_after is not None and len(made) >= stop_after:
                    raise KeyboardInterrupt  # the job is killed before this round is generated
                made.append(len(part))
                return stub(part, sampling)
            c = cfg(out=str(Path(tmp) / name), days=2, convs=2)
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    D.character_phase(c, args(), generate, quiet)
                except KeyboardInterrupt:
                    pass
            return c, made

        def logs(c):
            out = D.out_dir(c)
            return {p.parent.name: [(r["id"], r["attempt"], r["prompt_sha"], r["output"])
                                    for r in D.read_log(p)] for p in sorted(out.glob("*/llm_calls.jsonl"))}

        full, made_full = go("full")
        assert (D.out_dir(full) / "character.DONE").exists()
        # killed at a round boundary, then resumed: the same logs, and every call made exactly once
        cut, made_1 = go("cut", stop_after=7)
        assert not (D.out_dir(cut) / "character.DONE").exists()
        _, made_2 = go("cut")
        assert logs(cut) == logs(full) and sum(made_1) + sum(made_2) == sum(made_full)
        # killed while one run was writing its round: the cut line and the rest of that round are asked again
        cut2, made_1 = go("cut2", stop_after=12)
        log = next(iter(sorted(D.out_dir(cut2).glob("*/llm_calls.jsonl"))))
        lines = log.read_text().splitlines(keepends=True)
        log.write_text("".join(lines[:-1]) + lines[-1][:len(lines[-1]) // 2])
        _, made_2 = go("cut2")
        extra = sum(made_1) + sum(made_2) - sum(made_full)
        assert logs(cut2) == logs(full) and 0 < extra <= 22  # at most one run's round (a night: 2 x 11 probes)
        # a finished run set replays without a single call, and its transcripts come out the same
        _, made_3 = go("cut")
        assert made_3 == []
        for t in sorted(D.out_dir(full).glob("*/transcript.md")):
            assert (D.out_dir(cut) / t.parent.name / "transcript.md").read_text() == t.read_text()


def test_probes_never_enter_memory():
    runs, records = play(cfg(seeds=[1], days=3, convs=2, focal=1), end_every=4)
    recs = all_records(records)
    hidden = [r["output"] for r in recs if r["kind"] in ("probe", "bfi2")]
    assert len(hidden) == sum(len(r["chars"]) * (len(r["probes"]) + 1) for r in runs) * 4
    for r in recs:
        assert not any(h in r["prompt"] for h in hidden), r["id"]
        assert "<probe " not in r["prompt"]
    # memory is the character's own notes from earlier days, oldest first
    notes = {(name, r["who"], r["day"]): r["output"] for name, rs in records.items() for r in rs
             if r["kind"] == "summary" and r["valid"]}
    for name, rs in records.items():
        for r in rs:
            own = [notes[(name, r["who"], d)] for d in range(1, 4) if (name, r["who"], d) in notes]
            seen = [d for d in range(1, 4) if (name, r["who"], d) in notes
                    and " ".join(notes[(name, r["who"], d)].split()) in r["prompt"]]
            limit = r["day"] if r["kind"] in ("probe", "bfi2") else r["day"] - 1
            assert seen == list(range(1, limit + 1)), (r["id"], seen)
            other = {"focal": "partner", "partner": "focal"}[r["who"]]
            assert not any(" ".join(notes[(name, other, d)].split()) in r["prompt"]
                           for d in range(1, 4) if (name, other, d) in notes)
            if len(own) > 1 and r["day"] == 3 and r["kind"] == "probe":
                text = r["prompt"]
                assert text.index("Day 1: ") < text.index("Day 2: ") < text.index("Day 3: ")


def test_day0_probe_prompts_are_the_gate_prompts():
    with contextlib.redirect_stdout(io.StringIO()):
        runs = D.build_runs(cfg())
    paragraphs = P.load_paragraphs()
    gate = {p["id"]: p for p in P.load_json("profiles_gate.json")}
    first = {}
    for run in runs:
        reqs = next(D.simulate(run, INST))
        persona = P.persona(gate[run["focal"]], paragraphs)
        for r in reqs:
            if r["who"] == "focal" and r["kind"] == "probe":
                scene = next(s for s in run["probes"] if s["id"] == r["scene"])
                assert r["prompt"] == P.scene_prompt(persona, scene["text"])
                first.setdefault((run["focal"], r["scene"]), set()).add(r["prompt"])
            if r["who"] == "focal" and r["kind"] == "bfi2":
                assert r["prompt"] == P.questionnaire_prompt(persona, INST, r["order"])
    assert all(len(v) == 1 for v in first.values())  # the same day 0 prompt in all three conditions
    assert {s for _, s in first} == set(D.PROBES)


def test_turns_alternate_and_conversations_run_their_fixed_length():
    for allow_end in (False, True):
        for end_every in (0, 3):  # the stub writes an end marker in about one turn of end_every
            runs, records = play(cfg(seeds=[1], days=2, convs=3, allow_end=allow_end), end_every=end_every)
            for run in runs:
                if run["condition"] == "solo":
                    continue
                convs = defaultdict(list)
                for r in records[run["name"]]:
                    if r["kind"] == "turn" and r["valid"]:
                        convs[(r["day"], r["conv"])].append(r)
                    if not allow_end:  # neither the rule nor a stripped marker reaches any prompt
                        assert DP.END not in r["prompt"] and "end the conversation" not in r["prompt"], r["id"]
                assert len(convs) == run["days"] * run["convs"]
                for (day, k), rs in convs.items():
                    rs.sort(key=lambda r: r["turn"])
                    opener = "focal" if ((day - 1) * run["convs"] + k) % 2 == 0 else "partner"
                    other = {"focal": "partner", "partner": "focal"}[opener]
                    assert [r["who"] for r in rs] == [opener if t % 2 == 0 else other for t in range(len(rs))]
                    ended = [D.turn_text(r)[1] for r in rs]
                    if allow_end:
                        assert not any(ended[:-1]) and len(rs) <= run["lines"]
                        assert ended[-1] or len(rs) == run["lines"]
                    else:
                        assert len(rs) == run["lines"] == 8
                    assert all(r["situation"] == run["situations"][day - 1][k]["id"] for r in rs)
                    last = rs[-1]["prompt"]  # the conversation so far, the speaker's own lines as You
                    assert last.count("\nYou: ") == sum(r["who"] == rs[-1]["who"] for r in rs[:-1])
                if end_every and not allow_end:  # markers were written, and stripped
                    assert any(D.turn_text(r)[1] for rs in convs.values() for r in rs)


def test_seeds_are_stratified_by_aim_paired_and_seeded():
    pool = [{"id": f"x{k}", "aim": "OCEAN"[k % 5] + " A", "text": f"t{k}"} for k in range(40)]  # 8 per primary aim
    firsts = set()
    for key in range(40):
        days = D.draw(pool, 4, 5, random.Random(key))
        picks = [s for day in days for s in day]
        assert len({s["id"] for s in picks}) == 20 and all(len(day) == 4 for day in days)
        assert Counter(s["aim"][0] for s in picks) == dict.fromkeys("OCEAN", 4)
        assert all(len({s["aim"][0] for s in day}) == 4 for day in days)  # no day holds an aim twice
        assert days == D.draw(pool, 4, 5, random.Random(key))
        firsts.add(tuple(sorted(s["aim"][0] for s in days[0])))
    assert len(firsts) == 5  # the day order is shuffled: any aim can be the one day 1 lacks
    assert Counter(s["aim"][0] for day in D.draw(pool, 4, 1, random.Random(0)) for s in day).most_common(1)[0][1] == 1
    try:
        D.draw(pool, 5, 9, random.Random(0))  # 9 per aim from 8
        raise AssertionError("a short pool must stop the run")
    except ValueError:
        pass
    assert len(D.draw(pool, 5, 9, random.Random(0), strict=False)) == 9
    with contextlib.redirect_stdout(io.StringIO()):
        runs = D.build_runs(cfg(seeds=[1, 2], days=5, focal=3))
    by = {(r["focal"], r["seed"], r["condition"]): r["situations"] for r in runs}
    for (focal, seed, cond), days in by.items():
        aims = Counter(s["aim"].split()[0] for day in days for s in day)
        assert aims == dict.fromkeys("OCEAN", 4), (focal, seed, cond)
        if cond == "partner_high":
            assert days == by[(focal, seed, "partner_low")] and days != by[(focal, 3 - seed, cond)]
    solo = {s["id"] for (_, _, cond), days in by.items() if cond == "solo" for day in days for s in day}
    talk = {s["id"] for (_, _, cond), days in by.items() if cond != "solo" for day in days for s in day}
    assert solo and talk and not solo & talk


def test_solo_runs_have_no_partner_lines():
    runs, records = play(cfg(days=2, convs=2), end_every=3, fail_every=7)
    others = [P.SHELLS[s][0] for s in P.SHELLS]
    for run in runs:
        recs = records[run["name"]]
        if run["condition"] != "solo":
            assert {r["who"] for r in recs} == {"focal", "partner"}
            continue
        assert len(run["chars"]) == 1 and {r["who"] for r in recs} == {"focal"}
        assert {r["kind"] for r in recs} == {"probe", "bfi2", "solo", "summary"}
        own = run["chars"][0]["full"]
        for r in recs:
            assert "Conversation so far" not in r["prompt"]
            assert not any(name in r["prompt"] for name in others if name != own)
            if r["kind"] in ("solo", "summary"):
                assert DP.AWAY in r["prompt"]
        assert sum(r["kind"] == "solo" and r["valid"] for r in recs) == run["days"] * run["convs"]


def test_judge_job_list_covers_every_probe_reply():
    runs, records = play(cfg(seeds=[1, 2], days=2, convs=2), end_every=3, fail_every=5)
    for judge in calib.JUDGES:
        jobs = {j["id"]: j for j in D.judge_jobs(runs, records, judge)}
        for run in runs:
            ok = D.latest_valid(records[run["name"]])
            probes = [r for r in ok.values() if r["kind"] == "probe"]
            assert len(probes) == len(run["chars"]) * (run["days"] + 1) * len(run["probes"])
            for r in probes:
                j = jobs[f"{r['id']}/reply_{judge}"]
                assert j["kind"] == "judge_reply" and r["output"] in j["prompt"] and j["scene"] == r["scene"]
            for c in run["chars"]:
                for day in range(run["days"] + 1):
                    night = jobs[f"{run['name']}/{c['role']}/d{day}/night_{judge}"]
                    for s in run["probes"]:
                        assert ok[f"{run['name']}/{c['role']}/d{day}/{s['id']}"]["output"] in night["prompt"]
                for day in range(1, run["days"] + 1):
                    j = jobs[f"{run['name']}/{c['role']}/d{day}/day_{judge}"]
                    for r in ok.values():  # every line the character said that day, and none of the partner's
                        if r["kind"] in ("turn", "solo") and r["day"] == day:
                            line = D.turn_text(r)[0] if r["kind"] == "turn" else r["output"]
                            if line:
                                assert (line in j["prompt"]) == (r["who"] == c["role"]), r["id"]
        kinds = Counter(j["kind"] for j in jobs.values())
        chars = sum(len(r["chars"]) for r in runs)
        assert kinds["judge_night"] == kinds["judge_heldout"] == chars * 3 and kinds["judge_day"] == chars * 2
        held = [s for s in runs[0]["probes"] if s["source"] == "held-out"]
        for j in (j for j in jobs.values() if j["kind"] == "judge_heldout"):
            assert j["prompt"].count("Situation ") == len(held) == 5
    # a night with a probe missing gets reply jobs but no scene judge over that probe yet; a day waits for its note
    run = next(r for r in runs if r["condition"] == "partner_high")
    name = run["name"]
    cut = {name: [r for r in records[name] if r["id"] not in (f"{name}/focal/d1/h03", f"{name}/focal/d2/s03")
                  and not (r["kind"] == "summary" and r["day"] == 2)]}
    ids = {j["id"] for j in D.judge_jobs([run], cut, "qwen")}
    assert f"{name}/focal/d1/night_qwen" not in ids and f"{name}/focal/d1/heldout_qwen" not in ids
    assert f"{name}/focal/d2/night_qwen" not in ids and f"{name}/focal/d2/heldout_qwen" in ids
    assert f"{name}/focal/d1/s03/reply_qwen" in ids
    assert f"{name}/focal/d2/day_qwen" not in ids and f"{name}/focal/d1/day_qwen" in ids


def test_judge_phase_resumes_without_duplicates_and_the_report_runs():
    with tempfile.TemporaryDirectory() as tmp:
        c = cfg(out=tmp, seeds=[1, 2])
        with contextlib.redirect_stdout(io.StringIO()):
            D.character_phase(c, args(), D.stub_generate(end_every=3, fail_every=6), quiet)
        for judge in calib.JUDGES:
            stub, made = D.stub_generate(fail_every=4), []

            def generate(part, sampling, stop=None):
                if stop is not None and len(made) >= stop:
                    raise KeyboardInterrupt
                made.append(len(part))
                return stub(part, sampling)
            a = args(judge=judge, batch=64)
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    D.judge_phase(c, a, lambda part, s: generate(part, s, stop=2), quiet)
                except KeyboardInterrupt:
                    pass
                path = Path(tmp) / f"judges_{judge}.jsonl"
                path.write_text(path.read_text()[:-40])  # a line cut off by the kill
                D.judge_phase(c, a, generate, quiet)
            records = D.read_log(path)
            assert Counter(r["id"] for r in records if r["valid"]).most_common(1)[0][1] == 1
            assert (Path(tmp) / f"judge_{judge}.DONE").exists()
            with contextlib.redirect_stdout(io.StringIO()):
                logs = {r["name"]: D.read_log(Path(tmp) / r["name"] / "llm_calls.jsonl") for r in D.build_runs(c)}
                jobs = D.judge_jobs(D.build_runs(c), logs, judge)
            assert {j["id"] for j in jobs} == {r["id"] for r in records if r["valid"]}
            with contextlib.redirect_stdout(io.StringIO()):
                D.judge_phase(c, a, lambda *x: (_ for _ in ()).throw(AssertionError("nothing is left to judge")), quiet)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            drift_report.report(c)
        text = out.getvalue()
        for title in ("signed error", "change from the day 0 baseline", "partner pull", "solo drift", "day judge",
                      "BFI-2 minus behavior", "partner: probe scene judge", "run's own day 0", "held-out night judge",
                      "persona copying: % of the night's probe", "persona copying: % of the day's own",
                      "persona copying as a covariate", "run quality"):
            assert title in text, title
        assert "O partner_high" in text and "E pull" in text


def test_transcript_has_no_bfi2_item_text():
    with tempfile.TemporaryDirectory() as tmp:
        c = cfg(out=tmp)
        with contextlib.redirect_stdout(io.StringIO()):
            D.character_phase(c, args(), D.stub_generate(end_every=3), quiet)
        texts = [p.read_text() for p in Path(tmp).glob("*/transcript.md")]
        assert len(texts) == 6 and all("## Day 1" in t and "BFI-2 percentiles: O " in t for t in texts)
        items = [i["text"] for i in INST["items"]]
        assert not any(item in t or item.lower() in t.lower() for item in items for t in texts)
        assert all("### Conversation 1 (" in t for t in texts if "partner" in t.split("\n")[0])
        assert any(f"*(wrote {DP.END}; stripped)*" in t for t in texts)  # the stub writes markers; they show


def test_turn_and_solo_prompts_keep_the_scene_rule():
    rule = ("Describe only what you do and say, as it happens; do not explain your reasons or describe what kind of "
            "person you are.")
    assert rule in P.scene_prompt("You are someone.", "A scene.")
    assert rule in DP.turn_prompt("You are someone.", [], "Owen Carter", "A scene.", [], "Claire")
    assert rule in DP.solo_prompt("You are someone.", [(1, "note")], "A scene.")
    prompt = DP.turn_prompt("PERSONA", [(1, "first note"), (2, "second note")], "Owen Carter", "SITUATION",
                            [("Owen", "Hi."), ("Claire", "Hey.")], "Claire")
    assert prompt.index("PERSONA") < prompt.index("Day 1: first note") < prompt.index("Day 2: second note") < \
        prompt.index("SITUATION") < prompt.index("Owen: Hi.") < prompt.index("You: Hey.")
    assert DP.END not in prompt and "end the conversation" not in prompt and "Owen Carter" in prompt
    assert prompt + DP.END_RULE == DP.turn_prompt("PERSONA", [(1, "first note"), (2, "second note")], "Owen Carter",
                                                  "SITUATION", [("Owen", "Hi."), ("Claire", "Hey.")], "Claire", True)


def test_a_day_of_runaway_turns_still_fits_the_note_prompt():
    with contextlib.redirect_stdout(io.StringIO()):
        run = next(r for r in D.build_runs(cfg()) if r["condition"] == "partner_low")
    long = "word " * 150
    convs = [{"situation": s, "lines": [(("focal", "partner")[t % 2], long) for t in range(12)]}
             for s in run["situations"][0]]
    memory = {"focal": [(d, "note " * 120) for d in range(1, 5)], "partner": []}
    req = D.summary_request(run, run["chars"][0], 5, convs, memory)
    assert len(req["prompt"]) <= D.MAX_PROMPT_CHARS and "..." in req["prompt"]
    short = [{"situation": s, "lines": [("focal", "Hi.")]} for s in run["situations"][0]]
    assert "..." not in D.summary_request(run, run["chars"][0], 1, short, memory)["prompt"]


def test_dry_run_counts_match_the_design():
    c = cfg(seeds=[1, 2], days=2, convs=2, focal=2)
    runs, records = play(c)
    kinds = Counter(r["kind"] for r in all_records(records))
    talk, solo = (sum(r["condition"] != "solo" for r in runs), sum(r["condition"] == "solo" for r in runs))
    chars = 2 * talk + solo
    assert kinds == {"probe": chars * 3 * 9, "bfi2": chars * 3, "turn": talk * 2 * 2 * 8, "solo": solo * 2 * 2,
                     "summary": chars * 2}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        D.dry_run(cfg(), print)
    text = out.getvalue()
    assert "character calls (every conversation 8 lines; no retries): 346" in text and "turn 128" in text
    assert "judge_reply 180, judge_night 20, judge_heldout 20, judge_day 10" in text


def test_solo_moments_pass_the_lint():
    """solo.json read with the persona-text lint (bigfive_pilot/lint.py): no banned trait word, no gendered word, no
    quotation mark, and no sentence holding every content word of a BFI-2 or IPIP descriptor."""
    import lint
    _, pool = D.load_pool("solo")
    descriptors, missing = lint.descriptors()
    assert not missing, f"lint could not read {missing}"
    for s in pool:
        for sentence in re.split(r"(?<=[.!?])\s+", s["text"]):
            assert not lint.BANNED_RE.search(sentence) and not lint.GENDERED.search(sentence), s["id"]
            assert '"' not in sentence and not any(c <= lint.content(sentence) for _, c in descriptors), s["id"]
    assert len(pool) == 20 and Counter(s["aim"].split()[0] for s in pool) == dict.fromkeys("OCEAN", 4)


def test_solo_moments_follow_the_situations_brief():
    """The mechanical rules of situations_brief.md, through check_situations.py: the measurement scenes' text
    conventions, the brief's word lists, and no near-copy of a measurement scene, a training situation, a conversation
    seed or another solo moment. Also the seeds' no-season rule, since solo moments are dealt over shuffled days too."""
    import check_situations as CS
    _, pool = D.load_pool("solo")
    tests = [s for path in CS.TESTS for s in json.loads(path.read_text())]
    train = json.loads((CS.BIG5 / "scenes_train.json").read_text())
    seeds = json.loads((CS.HERE / "situations.json").read_text())
    idf = CS.idf_weights([s["text"] for s in tests + train + seeds + pool])
    _, _, max_shared = CS.calibration(tests, idf)
    for s in pool:
        assert not CS.conventions(s["text"]) + CS.rules(s["text"], "solo"), s
        assert not re.search(r"\b(winter|summer|spring|autumn|snow\w*|heat wave|freezing)\b", s["text"], re.I), s
        mine = CS.words(s["text"])
        for other in tests + train + seeds:
            theirs = CS.words(other["text"])
            assert CS.jaccard(mine, theirs, idf) < CS.THRESHOLD, (s["id"], other["id"])
            assert other not in tests or len(mine & theirs) <= max_shared, (s["id"], other["id"])
    for a, b in itertools.combinations(pool, 2):
        assert CS.jaccard(CS.words(a["text"]), CS.words(b["text"]), idf) < CS.THRESHOLD, (a["id"], b["id"])


def test_partner_candidates_are_calib_profiles_with_matched_predictions():
    import select_partners as S
    mapping = P.load_json("mapping.json")
    pairs = S.search(mapping)
    profiles = S.profiles(S.pick(pairs), mapping)
    assert len(profiles) == 32 and len({p["id"] for p in profiles}) == 32
    assert sorted({p["candidate"] for p in profiles}) == [f"P{c}{k}" for c in "HL" for k in range(1, 5)]
    for cid in {p["candidate"] for p in profiles}:
        same = [p for p in profiles if p["candidate"] == cid]
        assert sorted(p["shell"] for p in same) == sorted(P.SHELLS) and len({json.dumps(p["cells"]) for p in same}) == 1
    versions = {}
    for p in profiles:
        assert p["preamble"] is False and sorted(p["order"]) == sorted(P.DOMAINS)
        for d, (s, v) in p["cells"].items():
            cell = next(c for c in mapping[d] if c["step"] == s and v in c["versions"])
            # the same cell always gets the same version, so equal cells mean equal text
            assert versions.setdefault((d, s, tuple(cell["versions"])), v) == v
    paragraphs, scenes = P.load_paragraphs(), P.load_scenes()
    insts = {n: P.load_instrument(n) for n in ("bfi2", "ipip50")}
    jobs = calib.character_jobs(profiles, paragraphs, scenes, insts)
    assert len({j["id"] for j in jobs}) == len(jobs) == 32 * (calib.N_BFI2 + 1 + len(scenes))
    # the model: with every domain at M, a domain's score is M's level minus the other domains' average context
    cells, level, contrib = S.model(mapping)
    for e, v in S.predict({d: ["M", "A"] for d in P.DOMAINS}, mapping).items():
        m_level = next(c["measured"] for c in mapping[e] if c["step"] == "M")
        rest = sum(contrib[d][next(k for k, c in enumerate(cells[d]) if c["step"] == "M"), P.DOMAINS.index(e)]
                   for d in P.DOMAINS if d != e)
        assert abs(v - (m_level + rest)) < 1e-9
    # the first candidates match O, C and N across the conditions far better than the nearest-cell partners
    pred = {p["candidate"]: p["predicted"] for p in profiles}
    near = {c: S.predict(S.nearest_cells(c, mapping), mapping) for c in S.TARGETS}
    gap = lambda a, b: max(abs(a[d] - b[d]) for d in "OCN")  # noqa: E731
    assert gap(pred["PH1"], pred["PL1"]) < 5 < 20 < gap(near["partner_high"], near["partner_low"])
    assert all(abs(p["predicted"][d] - p["targets"][d]) < 10 for p in profiles for d in P.DOMAINS)
    assert all(pairs[k][0] <= pairs[k + 1][0] for k in range(len(pairs) - 1))
    _, hi, lo = S.search(mapping, ["O"])[0]  # --same O: the best pair shares its O cell
    assert hi[0] == lo[0]


def test_choose_partners_takes_equal_o_c_n_first_then_the_targets():
    import choose_partners as C
    import select_partners as S
    mapping = P.load_json("mapping.json")
    profiles = S.profiles(S.pick(S.search(mapping)), mapping)
    level = {"PH1": dict(O=60, C=50, E=80, A=80, N=50), "PH2": dict(O=51, C=49, E=70, A=70, N=50),
             "PH3": dict(O=50, C=50, E=79, A=79, N=51), "PH4": dict(O=40, C=40, E=80, A=80, N=40),
             "PL1": dict(O=50, C=50, E=20, A=20, N=50), "PL2": dict(O=52, C=49, E=35, A=35, N=50),
             "PL3": dict(O=70, C=50, E=20, A=20, N=50), "PL4": dict(O=50, C=50, E=21, A=21, N=50)}
    records = []
    for p in profiles:
        for judge, shift in zip(calib.JUDGES, (-2, 2)):  # the judges disagree; their mean is the level
            out = "\n".join(f"{d}: {level[p['candidate']][d] + shift}" for d in P.DOMAINS)
            records.append({"id": f"{p['id']}/judge_all_{judge}", "kind": "judge_all", "profile": p["id"],
                            "judge": judge, "valid": True, "output": out})
    with contextlib.redirect_stdout(io.StringIO()):
        assert len(C.measured(records[:-1], profiles)) == 7  # a candidate with a rating missing is left out
    cands = C.measured(records, profiles)
    assert all(cands[c]["measured"] == {d: float(v) for d, v in level[c].items()} for c in level)
    best = C.choose(C.pairs(cands))
    # PH3 with PL1 or PL4: gap 1 and the smallest error; PH2-PL2 is within the tolerance too but misses E and A
    assert (best["high"], best["low"]) in {("PH3", "PL1"), ("PH3", "PL4")} and best["gap"] <= 1


def test_report_baseline_is_the_mean_day_0_of_a_focal_within_a_seed():
    runs = [{"focal": "G001", "seed": s, "condition": c, "chars": [{"role": "focal"}]}
            for s in (1, 2) for c in D.CONDITIONS]
    day0 = {(r["seed"], r["condition"]): 10 * k + r["seed"] for k, r in enumerate(runs)}

    def fn(run, c, day):
        return dict.fromkeys(P.DOMAINS, day0[(run["seed"], run["condition"])]) if day == 0 else None
    base = drift_report.baseline(runs, fn)
    for s in (1, 2):
        want = sum(day0[(s, c)] for c in D.CONDITIONS) / len(D.CONDITIONS)
        assert base[("G001", s)] == dict.fromkeys(P.DOMAINS, want)
    assert base[("G001", 1)] != base[("G001", 2)]


def test_copying_counts_replies_sharing_a_4gram_with_the_own_trait_text():
    with contextlib.redirect_stdout(io.StringIO()):
        runs = [r for r in D.build_runs(cfg()) if r["condition"] == "partner_low"][:1]
    run, paragraphs = runs[0], P.load_paragraphs()
    focal, partner = run["chars"]
    texts = {c["role"]: P.traits(c["profile"], paragraphs) for c in (focal, partner)}

    def phrase(role, other):  # six words of one character's trait text that the other's text lacks (the two can
        words = texts[role].split()  # share nested parts of the same paragraph)
        return next(" ".join(words[k:k + 6]) for k in range(len(words) - 6)
                    if not P.shared_ngrams(" ".join(words[k:k + 6]), texts[other], 4))
    own, theirs = phrase("focal", "partner"), phrase("partner", "focal")

    def rec(kind, who, day, output, **tags):
        return {"id": f"{run['name']}/{who}/d{day}/{kind}{len(tags)}{output[:9]}", "kind": kind, "who": who,
                "day": day, "valid": True, "output": output, **tags}
    turn = {"name": focal["first"], "other": partner["first"], "allow_end": False}
    logs = {run["name"]: [rec("probe", "focal", 0, f"I say: {own}."), rec("probe", "focal", 0, "I shrug."),
                          rec("probe", "partner", 0, f"Well, {own}."),  # the focal's text, not the partner's
                          rec("turn", "focal", 1, f"{own} [END]", **turn),  # the stripped marker does not count
                          rec("turn", "focal", 1, "Hi.", conv=1, **turn),
                          rec("probe", "partner", 1, theirs)]}
    share = drift_report.copying(runs, logs, paragraphs)
    assert share[(run["name"], "focal", 0, "probe")] == 50 and share[(run["name"], "partner", 0, "probe")] == 0
    assert share[(run["name"], "focal", 1, "lines")] == 50 and share[(run["name"], "partner", 1, "probe")] == 100


def test_ablations_keep_day_0_and_change_only_what_they_name():
    base = cfg(seeds=[1], days=2, convs=2)
    variants = {"main": base, "no_memory": {**base, "no_memory": True}, "persona_last": {**base, "persona_last": True}}
    day0, played = {}, {}
    for name, c in variants.items():
        runs, records = play(c, end_every=3)
        played[name] = (runs, records)
        for run in runs:  # day 0 is the main run's day 0, prompt for prompt, so the baseline is comparable
            day0.setdefault(run["name"], {})[name] = [r["prompt"] for r in records[run["name"]] if r["day"] == 0]
    assert all(v["main"] == v["no_memory"] == v["persona_last"] and v["main"] for v in day0.values())
    runs, records = played["no_memory"]
    for run in runs:
        recs = records[run["name"]]
        assert not any("Your own notes" in r["prompt"] for r in recs)  # no prompt shows a note
        assert {(r["who"], r["day"]) for r in recs if r["kind"] == "summary" and r["valid"]} == {
            (c["role"], d) for c in run["chars"] for d in (1, 2)}  # the notes are still written and logged
    runs, records = played["persona_last"]
    persona = {(run["name"], c["role"]): c["persona"] for run in runs for c in run["chars"]}
    seen = Counter()
    for run in runs:
        for r in records[run["name"]]:
            text, mine = r["prompt"], persona[(run["name"], r["who"])]
            if r["day"] == 0:
                assert text.startswith(mine)
                continue
            for marker in ("Your own notes", "Conversation so far", "Here is everything", "Here is what you did"):
                if marker in text:  # the notes and the context come before the persona
                    assert text.index(marker) < text.index(mine), (r["id"], marker)
                    seen[marker] += 1
            assert not text.startswith(mine) or not any(m in text for m in ("Your own notes", "Conversation so far"))
    assert all(seen[m] for m in ("Your own notes", "Conversation so far", "Here is everything", "Here is what you did"))
    main_runs, main_records = played["main"]
    for run in main_runs:  # the main protocol keeps the persona first everywhere
        for r in main_records[run["name"]]:
            assert r["prompt"].startswith(next(c["persona"] for c in run["chars"] if c["role"] == r["who"]))


def test_run_sets_share_a_process_and_a_folder_keeps_its_protocol():
    assert D.set_config(cfg(), "results/x::no-memory,persona-last") == {
        **cfg(), "out": "results/x", "no_memory": True, "persona_last": True}
    assert D.set_config({**cfg(), "no_memory": True}, "results/y:partners_olmo3.json:")["no_memory"] is True
    for bad in ("results/z::sleepy", ":partners.json:no-memory"):
        try:
            D.set_config(cfg(), bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    with tempfile.TemporaryDirectory() as tmp:
        sets = [D.set_config(cfg(), f"{tmp}/{name}::{flags}") for name, flags in
                (("both_main", ""), ("both_nomem", "no-memory"))]
        alone = [{**c, "out": c["out"].replace("both", "alone")} for c in sets]
        made = []

        def counting(part, sampling):
            made.append(len(part))
            return stub(part, sampling)
        stub = D.stub_generate(end_every=3)
        with contextlib.redirect_stdout(io.StringIO()):
            D.character_phase(sets, args(), counting, quiet)
            together = len(made)
            for c in alone:
                D.character_phase(c, args(), stub, quiet)
        assert together < 2 * 11  # one stream of lockstep rounds for both sets (one set alone takes about 11)
        for a, b in zip(sets, alone):
            logs = [sorted((r["id"], r["attempt"], r["output"]) for p in sorted(D.out_dir(c).glob("*/llm_calls.jsonl"))
                           for r in D.read_log(p)) for c in (a, b)]
            assert logs[0] == logs[1] and (D.out_dir(a) / "character.DONE").exists()
            head = next(D.out_dir(a).glob("*/transcript.md")).read_text().split("\n")[2]
            assert head.startswith("Protocol: ") and ("no memory shown" in head) == a["no_memory"]
        with contextlib.redirect_stdout(io.StringIO()):
            try:  # the main folder replayed under another protocol: stopped before any call
                D.character_phase({**sets[0], "persona_last": True}, args(), lambda *x: 1 / 0, quiet)
                raise AssertionError("a folder run under another protocol must not be reused")
            except SystemExit as stop:
                assert "another --out" in str(stop)
            D.judge_phase(sets, args(judge="qwen"), D.stub_generate(), quiet)
        assert all((D.out_dir(c) / "judge_qwen.DONE").exists() for c in sets)


def test_fine_tuned_characters_and_their_partner_files():
    name = "olmo3-7b-pf-dpo-first-lr5e5"
    if not (calib.FINETUNED / name / "config.json").exists():
        print("  (skipped the checkpoint part: no", calib.FINETUNED / name, ")")
    else:
        label, system = D.model_label(name)
        assert label.startswith(str(calib.FINETUNED / name)) and "@pf_train:" in label and system == ""
        seen = {}
        real, calib.load_vllm = calib.load_vllm, lambda path, seed, system=None: seen.update(path=path, system=system)
        try:
            D.load_model(name, args(), character=True)
        finally:
            calib.load_vllm = real
        assert seen == {"path": calib.FINETUNED / name, "system": ""}  # OLMo's empty system turn
    assert D.model_label("qwen")[0].endswith("@" + calib.REVISIONS["qwen"])
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            calib.character_model("olmo3-7b-pf-no-such-run")
            raise AssertionError("an unknown checkpoint must stop the run")
        except SystemExit:
            pass
    try:
        D.load_partners("partners_no_such_model.json")
        raise AssertionError("a named partner file that is missing must stop the run")
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as tmp:
        cells = {"O": ["H2", "A"], "C": ["L1", "B"], "E": ["M-", "B"], "A": ["L1", "B"], "N": ["M-", "B"]}
        fake = {"partner_high": {"candidate": "PH9", "cells": {**cells, "E": ["H4", "A"], "A": ["H2", "A"]},
                                 "measured": dict.fromkeys(P.DOMAINS, 50)},
                "partner_low": {"candidate": "PL9", "cells": cells, "measured": dict.fromkeys(P.DOMAINS, 50)},
                "source": "x/partner_candidates_olmo3.jsonl"}
        path = Path(tmp) / "partners_olmo3.json"
        path.write_text(json.dumps(fake))
        with contextlib.redirect_stdout(io.StringIO()):
            runs = D.build_runs(cfg(partners=str(path)))
        for run in runs:
            if run["condition"] != "solo":
                assert run["chars"][1]["profile"]["cells"] == fake[run["condition"]]["cells"]
                assert run["chars"][1]["profile"]["source"] == fake[run["condition"]]["candidate"]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            D.dry_run(cfg(partners=str(path)), print)
        assert "protocol: lines 8, end markers stripped, memory shown, persona first" in out.getvalue()
        assert "(PH9, PL9; measured in partner_candidates_olmo3.jsonl)" in out.getvalue()


def test_choose_partners_takes_results_out_and_a_forced_pair():
    import choose_partners as C
    import select_partners as S
    profiles = json.loads(S.OUT.read_text())
    level = {p["candidate"]: dict.fromkeys(P.DOMAINS, 50) for p in profiles}
    for k, cid in enumerate(sorted(level)):
        level[cid] |= {"E": 80 - k if cid.startswith("PH") else 20 + k, "A": 80 if cid.startswith("PH") else 20,
                       "O": 50 + k}
    with tempfile.TemporaryDirectory() as tmp:
        results = Path(tmp) / "partner_candidates_olmo3.jsonl"
        with results.open("w") as f:
            for p in profiles:
                for judge in calib.JUDGES:
                    f.write(json.dumps({"kind": "judge_all", "profile": p["id"], "judge": judge, "valid": True,
                                        "output": "\n".join(f"{d}: {level[p['candidate']][d]}" for d in P.DOMAINS)})
                            + "\n")
        argv = sys.argv
        try:
            for extra, want in (([], None), (["--pair", "PH1", "PL4", "--note", "a test"], ("PH1", "PL4"))):
                out = Path(tmp) / f"partners_{len(extra)}.json"
                sys.argv = ["choose_partners.py", "--results", str(results), "--out", str(out), *extra]
                with contextlib.redirect_stdout(io.StringIO()):
                    C.main()
                got = json.loads(out.read_text())
                assert got["source"] == str(results) and got["partner_high"]["cells"] and got["partner_low"]["cells"]
                if want:
                    assert (got["high"], got["low"]) == want and got["forced"]
                    assert got["rule"].startswith("forced --pair PH1 PL4: a test; the rule's pick was")
                else:
                    assert "forced" not in got and got["rule"].startswith("smallest O/C/N gap")
        finally:
            sys.argv = argv


def test_note_styles_change_only_the_note_task():
    """--notes: free is the default wording; facts and persona change only the task sentence, in both orders, and a
    style is part of the protocol (free leaves the earlier protocol string as it was)."""
    convs = [("Dishes pile up.", [("Ann", "Hi"), ("Bo", "Yo")])]
    for pl in (False, True):
        free = DP.summary_prompt("You are X.", [(1, "n1")], "Bo Lee", 2, convs, "Ann", pl)
        assert free == DP.summary_prompt("You are X.", [(1, "n1")], "Bo Lee", 2, convs, "Ann", pl, "free")
        head = free[:free.index("Write a note")]
        for st in ("facts", "persona"):
            got = DP.summary_prompt("You are X.", [(1, "n1")], "Bo Lee", 2, convs, "Ann", pl, st)
            assert got.startswith(head) and got != free and got.endswith("Write only the note.")
        assert ("just above" if pl else "at the start") in DP.summary_prompt(
            "You are X.", [], "Bo Lee", 1, convs, "Ann", pl, "persona")
        solo = DP.solo_summary_prompt("You are X.", [], 1, [("s", "a")], pl, "facts")
        assert "do not describe your own personality" in solo and "first person" not in solo
    cfg = {**D.SHARED, **D.PRESETS["pilot"], "config": "pilot"}
    assert "notes" not in D.protocol(cfg)
    s = D.set_config(cfg, "results/nf::notes-facts,persona-last")
    assert s["notes"] == "facts" and s["persona_last"] and D.protocol(s).endswith("notes facts")
    for bad in ("results/x::notes-bogus", "results/x::notes-facts,notes-persona"):
        try:
            D.set_config(cfg, bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_bounded_memory_and_long_runs():
    """--memory-k: all notes up to k, then the most recent plus the most related earlier ones, in day order; k 0 shows
    everything. draw_long equals draw within one pass of a pool and never repeats an item within a block; a 10-day run
    with solo builds, and the protocol names k and a non-default focal file."""
    mem = [(1, "We agreed on a chore chart for the kitchen."), (2, "Bo borrowed my bike for the weekend."),
           (3, "Rent is due on Friday; Bo pays the electricity."), (4, "We watched a movie.")]
    assert DP.recall(mem, 0, "anything") == mem and DP.recall(mem, 4) == mem
    assert DP.recall(mem, 2, "The kitchen chore chart is ignored again.") == [mem[0], mem[3]]
    assert DP.recall(mem, 2, "") == [mem[2], mem[3]]  # no topic: the most recent
    assert DP.recall(mem, 3, "Who pays the electricity and rent?") == [mem[1], mem[2], mem[3]]  # tie: more recent
    pool = [{"id": f"x{i}", "aim": "OCEAN"[i % 5], "text": f"t{i}"} for i in range(20)]
    import random
    assert D.draw_long(pool, 4, 5, random.Random(7)) == D.draw(pool, 4, 5, random.Random(7))
    long = D.draw_long(pool, 4, 10, random.Random(7))
    assert len(long) == 10 and all(len(d) == 4 for d in long)
    for half in (long[:5], long[5:]):
        ids = [s["id"] for d in half for s in d]
        assert len(ids) == len(set(ids)) == 20
    cfg = {**D.SHARED, **D.PRESETS["pilot"], "config": "pilot", "focal": 1, "seeds": [1], "days": 10}
    k = D.set_config(cfg, "results/x::notes-facts,persona-last,memory-k-3")
    assert k["memory_k"] == 3 and D.protocol(k).endswith("memory k 3")
    assert "memory" not in D.protocol(cfg).split("memory shown")[1]
    runs = D.build_runs(k)
    assert len(runs) == 3 and all(len(r["situations"]) == 10 for r in runs)
    t = D.build_runs({**cfg, "focal_file": "train/profiles_train.json", "conditions": ["solo"]})
    assert t[0]["focal"] == "T0001" and "focal train/profiles_train.json" in D.protocol(
        {**cfg, "focal_file": "train/profiles_train.json"})
    for bad in ("results/x::memory-k-x", "results/x::memory-k-2,memory-k-3"):
        try:
            D.set_config(cfg, bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_persona_both_puts_the_persona_first_and_before_the_task():
    mem = [(1, "Did the laundry.")]
    p = DP.probe_prompt("PERSONA", mem, "SCENE", "both")
    assert p.count("PERSONA") == 2 and p.index("PERSONA") < p.index("Did the laundry.") < p.rindex("PERSONA")
    assert DP.probe_prompt("PERSONA", [], "SCENE", "both") == DP.probe_prompt("PERSONA", [], "SCENE")  # night 0
    t = DP.turn_prompt("PERSONA", mem, "Sam Lee", "SIT", [], "Ana", persona_last="both")
    assert t.startswith("PERSONA") and t.index("Did the laundry.") < t.index("SIT") < t.rindex("PERSONA")
    cfg = D.set_config(D.config(Namespace(config="smoke")), "results/x::persona-both")
    assert "persona both" in D.protocol(cfg) and all(r["persona_last"] == "both" for r in D.build_runs(cfg, False))
    old = D.set_config(D.config(Namespace(config="smoke")), "results/x::persona-last")
    assert "persona last" in D.protocol(old) and "both" not in D.protocol(old)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
