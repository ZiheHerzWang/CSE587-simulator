"""Couple pilot tests (stub models). The engine itself is tested in duo_v2/test_v2.py; these cover what the couple
pilot changes: the start as a couple, the relationship line, the couple's acts, and whole runs."""
import json
import re

import driver
import prompts as P
import sim as S
import stub
import world as W

STEP, TICK = W.STEP, W.TICK
CONTINUE = "THOUGHT: x\nACTION: continue\nDETAIL: \nSAY: \nALSO: none"


def script(gen, reply=lambda kind, prompt: None):
    try:
        reqs = next(gen)
        while True:
            reqs = gen.send([stub.embed([r["prompt"]])[0] if r["kind"] == "embed"
                             else reply(r["kind"], r["prompt"]) or stub.stub(r["prompt"], r["kind"]) for r in reqs])
    except StopIteration as stop:
        return stop.value


def at_home(pair="ethan_claire", time="17:00", day=1, **places):
    s = S.Sim(pair, 1)
    s.s = S.secs(day, time)
    for p in s.p.values():
        p.arrived, p.loc, p.seen = True, places.get(p.name, S.COMMON), s.s
        p.hunger, p.thirst, p.bladder, p.energy, p.mood = 20.0, 20.0, 10.0, 70.0, 50.0
    return s


def types(s, *names):
    return [e["type"] for e in s.events if e["type"] in names]


def test_same_seed_gives_identical_events():
    a, b = (stub.run_stub(S.Sim("owen_megan", 1).run())[0] for _ in range(2))
    assert json.dumps(a["events"]) == json.dumps(b["events"])


def test_resume_from_the_log_reaches_the_same_end(tmp_path):
    def drive_to_end(path, stop_after=None):
        calls = {"n": 0}

        def generate(prompts, n):
            calls["n"] += len(prompts)
            if stop_after and calls["n"] > stop_after:
                raise KeyboardInterrupt
            return stub.generate(prompts, n)
        run = driver.Run("t", S.Sim("ethan_claire", 2).run(), path)
        try:
            driver.drive([run], generate, 8, stub.embed)
        except KeyboardInterrupt:
            return None
        return run.result["events"]
    full = drive_to_end(tmp_path / "full.jsonl")
    assert drive_to_end(tmp_path / "cut.jsonl", stop_after=700) is None
    with (tmp_path / "cut.jsonl").open("a") as f:
        f.write('{"i": 999, "kind": "dec')
    assert json.dumps(drive_to_end(tmp_path / "cut.jsonl")) == json.dumps(full)


def test_the_run_starts_as_a_couple_at_home_with_partner_speech():
    s = S.Sim("ethan_claire", 1)
    e = s.p["Ethan"]
    assert "agreed to be a couple" in e.persona and "board games" in e.persona and "just moved into" not in e.persona
    assert W.COUPLE_ROMANCE["Ethan"].format(o="Claire") in e.persona and W.ROMANCE["Ethan"] not in e.persona
    assert W.INTIMACY["Ethan"] in e.persona and W.INTIMACY["Claire"] in s.p["Claire"].persona
    gen, decision = s.run(), None
    reqs = next(gen)
    while decision is None:
        decision = next((r["prompt"] for r in reqs if r["kind"] in ("decision", "plan")), None)
        reqs = gen.send([stub.embed([r["prompt"]])[0] if r["kind"] == "embed" else stub.stub(r["prompt"], r["kind"])
                         for r in reqs])
    assert W.TOGETHER.format(o="Claire", since=W.COUPLE_SINCE) in decision and "unpacking" not in decision
    assert "haven't met" not in decision and e.inv["servings"] == W.STOCKED["servings"]
    assert "someone you are dating" in P.SPEECH and "new roommate" not in P.SPEECH


def test_bringing_something_up_needs_words_opens_a_talk_and_logs_the_moment():
    s = at_home()
    e = s.p["Ethan"]
    check = s.decision_check(e, s.menu(e), s.quick(e))
    _, err = check({"action": "bring_up", "detail": "", "say": "", "also": ""})
    assert err == "write what you say to them in SAY"
    v, err = check({"action": "bring_up", "detail": "", "say": "You left the dishes again.", "also": ""})
    assert err is None
    v |= {"message": "none", "takes": None}
    openers, _ = s.resolve([(e, v)], ["Ethan", "Claire"])
    assert openers and openers[0][1] == "You left the dishes again."
    act = next(x for x in s.events if x["type"] == "couple_act")
    assert act["act"] == "bring_up" and act["together"] and {"mood", "energy", "sleepiness", "hunger", "other_mood"} <= set(act)
    s2 = at_home(Ethan="Ethan's room", Claire="Claire's room")
    e2 = s2.p["Ethan"]
    v2, _ = s2.decision_check(e2, s2.menu(e2), s2.quick(e2))({"action": "apologize", "detail": "", "say": "Sorry about earlier.",
                                                              "also": ""})
    s2.resolve([(e2, v2 | {"message": "none", "takes": None})], ["Ethan", "Claire"])
    assert [m["text"] for m in s2.outbox] == ["Sorry about earlier."]   # apart: by text
    assert "affection" not in {o[0] for o in s2.menu(e2)}               # a hug needs both in one place


def test_a_breakup_needs_one_and_getting_back_together_needs_both():
    s = at_home(Ethan="Ethan's room", Claire="Claire's room")
    e, c = s.p["Ethan"], s.p["Claire"]
    v, _ = s.decision_check(c, s.menu(c), s.quick(c))({"action": "end_relationship", "detail": "", "also": "",
                                                       "say": "I think we should stop seeing each other."})
    s.resolve([(c, v | {"message": "none", "takes": None})], ["Claire", "Ethan"])
    assert s.couple["status"] == "ex" and types(s, "breakup") == ["breakup"]
    assert s.relationship(e) == f"You and Claire were a couple until 17:00, when Claire ended it."
    assert {"bring_up", "end_relationship"}.isdisjoint(o[0] for o in s.menu(e))
    v, _ = s.decision_check(e, s.menu(e), s.quick(e))({"action": "get_back_together", "detail": "", "also": "",
                                                       "say": "Can we try again?"})
    s.resolve([(e, v | {"message": "none", "takes": None})], ["Ethan", "Claire"])
    inv = s.outbox[-1]["invite"]
    assert inv["kind"] == "couple" and s.couple["status"] == "ex"
    s.answer(inv, False, "Claire")
    assert s.couple["status"] == "ex"
    inv2 = s.make_invite(e, "couple", "get back together", "get back together with Ethan", 0, S.COMMON, None)
    s.answer(inv2, True, "Claire")
    assert s.couple["status"] == "couple" and types(s, "reunited") == ["reunited"]
    assert s.relationship(c).startswith("You and Ethan have been a couple since Saturday, October 3, 17:00.")


def test_whole_runs_keep_invariants_and_survey_the_relationship():
    for pair in W.PAIRS:
        for seed in (1, 2):
            for fail in (0, 5):
                sim = S.Sim(pair, seed)
                out, _ = stub.run_stub(sim.run(), fail_every=fail)
                ev = out["events"]
                for who in W.PAIRS[pair]:
                    assert [e["of"] for e in ev if e["type"] == "nightly" and e["who"] == who] == list(W.DAYS)
                surveys = [e for e in ev if e["type"] == "survey"]
                assert surveys and all("satisfaction" in e and "annoyed" in e for e in surveys)
                assert not {(p.name, k) for p in sim.p.values() for k, v in p.inv.items() if v < 0}
                assert all(0 <= r[k] <= 100 for r in out["rows"] for k in ("hunger", "thirst", "bladder", "energy", "mood"))
                assert max(e["s"] for e in ev) <= S.secs(W.DAYS[-1] + 1, W.LAST_NIGHT_CAP)
                assert not any(re.search(r"\bboxes\b", e.get("say") or "") for e in ev if e["type"] == "decision")


def test_a_couple_has_dates_cuddles_evenings_and_small_sweet_acts():
    s = at_home()
    e, c = s.p["Ethan"], s.p["Claire"]
    labels = [o[1] for o in s.menu(e) if o[0] == "invite"]
    for want in ("Claire to cuddle on the couch and watch something now", "Claire to go out on a date at the taco place now",
                 "Claire to spend the evening together in your room now"):
        assert want in labels
    acts = {(o[0], o[1]) for o in s.menu(e)}
    assert ("thoughtful", "make Claire a cup of tea") in acts and ("sweet", "say something sweet to Claire (write it in SAY)") in acts
    hang = next(o for o in s.menu(e) if o[0] == "invite" and o[2]["kind"] == "hang" and o[2]["when"] is None)
    s.resolve([(e, {"option": hang, "say": "Come hang out in my room tonight?", "message": "none", "also": None,
                    "takes": None, "when": None})], ["Ethan", "Claire"])
    assert s.invites[-1]["their"] == "spend the evening together in Ethan's room" and s.invites[-1]["place"] == e.room
    tea = next(o for o in s.menu(e) if o[0] == "thoughtful" and "tea" in o[1])
    s.resolve([(e, {"option": tea, "say": "", "message": "none", "also": None, "takes": None})], ["Ethan", "Claire"])
    assert any("made you a cup of tea" in r for r in c.recent)


def test_what_the_partner_did_lately_is_shown_as_facts_for_a_day():
    s = at_home()
    e, c = s.p["Ethan"], s.p["Claire"]
    inv = s.make_invite(e, "watch", "cuddle on the couch and watch something", "cuddle on the couch and watch something",
                        3 * TICK, S.COMMON, None)
    s.answer(inv, False, "Claire")
    line = next(x for x in s.situation(e).split("\n") if x.startswith("Lately with Claire"))
    assert "Claire turned down your invitation to cuddle on the couch and watch something (17:00)" in line
    assert not any(x.startswith("Lately with") for x in s.situation(c).split("\n"))
    s.outbox.append({"from": "Claire", "to": "Ethan", "text": "sorry, was busy", "invite": None, "conv": None, "final": True,
                     "at": s.s, "accept": None, "wait": 90})
    s.deliver_messages()
    assert "Claire took about 1.5 hours to text you back" in s.situation(e)
    s.s += W.LATELY_HOURS * 3600
    assert "Lately with" not in s.situation(e)
