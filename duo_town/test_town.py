"""Duo town tests (stub models): determinism and resume, whole-run invariants, and the town rules (DESIGN.md)."""
import json

import driver
import prompts as P
import sim as S
import stub
import world as W

STEP = W.STEP


def script(gen, reply=lambda kind, prompt: None):
    """Drive a generator to its end; reply(kind, prompt) may return a scripted model output (else the stub's)."""
    try:
        reqs = next(gen)
        while True:
            reqs = gen.send([stub.embed([r["prompt"]])[0] if r["kind"] == "embed"
                             else reply(r["kind"], r["prompt"]) or stub.stub(r["prompt"], r["kind"]) for r in reqs])
    except StopIteration as stop:
        return stop.value


def at_home(scenario="couple", pair="ethan_claire", time="17:00", day=1, **places):
    s = S.Sim(scenario, pair, 1)
    s.s = S.secs(day, time)
    for p in s.p.values():
        p.arrived, p.loc = True, places.get(p.name, S.COMMON)
        p.hunger, p.thirst, p.bladder, p.energy, p.mood = 20.0, 20.0, 10.0, 70.0, 50.0
    return s


def item(s, p, line):
    x, err = s.item(p, P.schedule_line(line))
    assert err is None, err
    return x


def types(s, *names):
    return [e["type"] for e in s.events if e["type"] in names]


def test_same_seed_gives_identical_events():
    for sc in W.SCENARIOS:
        a, b = (stub.run_stub(S.Sim(sc, "owen_megan", 1).run())[0] for _ in range(2))
        assert json.dumps(a["events"]) == json.dumps(b["events"])


def test_resume_from_the_log_reaches_the_same_end(tmp_path):
    def drive_to_end(path, stop_after=None):
        calls = {"n": 0}

        def generate(prompts, n):
            calls["n"] += len(prompts)
            if stop_after and calls["n"] > stop_after:
                raise KeyboardInterrupt
            return stub.generate(prompts, n)
        run = driver.Run("t", S.Sim("strangers", "ethan_claire", 2).run(), path)
        try:
            driver.drive([run], generate, 8, stub.embed)
        except KeyboardInterrupt:
            return None
        return run.result["events"]
    full = drive_to_end(tmp_path / "full.jsonl")
    assert drive_to_end(tmp_path / "cut.jsonl", stop_after=400) is None
    with (tmp_path / "cut.jsonl").open("a") as f:
        f.write('{"i": 999, "kind": "rea')
    assert json.dumps(drive_to_end(tmp_path / "cut.jsonl")) == json.dumps(full)


def test_whole_runs_keep_invariants():
    for sc in W.SCENARIOS:
        for pair in W.PAIRS:
            for seed, fail in ((1, 0), (2, 5)):
                sim = S.Sim(sc, pair, seed)
                out, _ = stub.run_stub(sim.run(), fail_every=fail)
                ev = out["events"]
                for who in W.PAIRS[pair]:
                    assert [e["of"] for e in ev if e["type"] == "nightly" and e["who"] == who] == list(sim.days)
                surveys = [e for e in ev if e["type"] == "survey"]
                assert surveys and all(set(P.SURVEYS[sc]) <= set(e) for e in surveys)
                assert all(0 <= r[k] <= 100 for r in out["rows"] for k in ("hunger", "thirst", "bladder", "energy", "mood"))
                assert max(e["s"] for e in ev) <= S.secs(sim.days[-1] + 1, W.LAST_NIGHT_CAP)
                assert {"react", "plan", "conversation", "start"} <= {e["type"] for e in ev}


def test_personas_differ_by_scenario():
    st, cp = (S.Sim(sc, "ethan_claire", 1).p["Ethan"].persona for sc in ("strangers", "couple"))
    assert "just moved into" in st and W.ROMANCE["Ethan"] in st and "a couple" not in st
    assert W.COUPLE_ROMANCE["Ethan"].format(o="Claire") in cp and W.INTIMACY["Ethan"] in cp and "just moved into" not in cp
    assert P.SPEECH["couple"] != P.SPEECH["strangers"]


def test_perception_is_same_space_only():
    s = at_home(Ethan="Ethan's room", Claire=S.COMMON)
    e, c = s.p["Ethan"], s.p["Claire"]
    s.start_item(c, item(s, c, "17:00-18:00 | the kitchen | cooking chili for the two of us | eat"))
    assert not e.news and not any("Claire" in r for r in e.recent)
    s.move(e, S.COMMON)
    assert e.news and e.recent[-1].endswith("Claire is here, cooking chili for the two of us.")
    assert c.news and c.recent[-1].endswith("Ethan came into the kitchen/living room.")
    assert "Claire is here, cooking chili" in s.situation(e)
    s.move(e, e.room)
    assert c.recent[-1].endswith("Ethan went to their room.")
    assert "You last saw Claire at 17:00 in the kitchen/living room" in s.situation(e)


def test_talk_is_offered_whenever_both_are_free_together_and_the_last_talk_is_shown():
    s = at_home(Ethan="Ethan's room")
    e, c = s.p["Ethan"], s.p["Claire"]
    prompt = lambda p: P.react(s.ctx(p, []), p.other, s.can_talk(p, s.other(p)), s.speech, [p.other, "mom"], "17:00")
    assert "- talk:" not in prompt(e)
    s.move(e, S.COMMON)
    assert "- talk:" in prompt(e) and s.speech in prompt(e)
    script(s.open_conversation([(e, "Hey, you hungry?", 1.0)]))
    conv = next(x for x in s.events if x["type"] == "conversation")
    assert s.last_talk == s.s + conv["seconds"]
    assert e.revise_due and c.revise_due and s.talking(e) and s.talking(c) and not s.can_talk(e, c)
    s.s += conv["seconds"] + 600
    assert s.can_talk(e, c) and "- talk:" in prompt(e)  # round 2: no town buffer
    assert "You last talked with Claire at 17:" in prompt(e) and "(about 10 minutes ago)" in prompt(e)
    assert "polite but brief" not in P.SPEECH["strangers"]


def test_every_schedule_line_needs_a_type_and_a_meal_counts_only_as_eat():
    s = at_home(time="12:00")
    e = s.p["Ethan"]
    assert s.item(e, P.schedule_line("12:00-12:30 | kitchen | eating lunch"))[1].startswith("end the line with its type")
    assert P.schedule_line("12:00-12:30 | kitchen | eating lunch | Eat.")["type"] == "eat"
    untyped = "TODAY: lunch.\n12:00-12:30 | kitchen | eating lunch\n12:30-23:00 | your room | reading | other"
    typed = "TODAY: lunch.\n12:00-12:30 | kitchen | eating lunch | eat\n12:30-23:00 | your room | reading | other"
    seen = []

    def reply(kind, prompt):
        if kind == "plan":
            seen.append(prompt)
            return untyped if len(seen) == 1 else typed
    script(s.make_plan(e, None), reply)
    assert len(seen) == 2 and "end every line with its type" in seen[1]
    assert [x["type"] for x in e.plan] == ["eat", "other"]
    assert "eat whenever you have a meal during it" in seen[0]


def test_going_back_to_bed_soon_after_waking_continues_the_night():
    s = at_home(time="03:30", day=2, Ethan="Ethan's room")
    e = s.p["Ethan"]
    e.asleep, e.night, e.bed, e.alarm = True, True, (s.s - 7 * 3600, 50.0, 20.0, 20.0), None
    s.wake(e)
    assert e.woke_night and e.plan_needed
    s.s += 900
    s.start_item(e, item(s, e, "03:45-08:00 | your room | going back to sleep | sleep"))
    assert e.asleep and not e.night and e not in s.going_to_bed and S.hhmm(e.wake_s) == "08:00"
    s2 = at_home(time="23:00", Ethan="Ethan's room")
    e2 = s2.p["Ethan"]
    e2.woke, e2.woke_night = s2.s - 14 * 3600, True
    s2.start_item(e2, item(s2, e2, "23:00-07:00 | your room | sleeping | sleep"))
    assert e2.night and e2 in s2.going_to_bed


def test_phone_in_hand_is_a_moment_to_text_and_sleep_habits_are_in_the_persona():
    s = at_home(Ethan="Ethan's room", Claire="out:grocery store")
    e, c = s.p["Ethan"], s.p["Claire"]
    assert W.SLEEP_HABIT["Ethan"] in e.persona and W.SLEEP_HABIT["Claire"] in c.persona
    s.start_item(e, item(s, e, "17:00-18:00 | your room | scrolling on the phone | other"))
    assert e.compose_due
    script(s.compose(e), lambda kind, prompt: "THOUGHT: miss her.\nMESSAGE: Claire, grab me some chips?" if kind == "compose" else None)
    assert not e.compose_due and [m["text"] for m in s.outbox] == ["grab me some chips?"]
    s.start_item(e, item(s, e, "18:00-19:00 | your room | reading a book | other"))
    assert not e.compose_due


def test_a_change_happens_now_and_the_interrupted_item_resumes():
    s = at_home()
    e = s.p["Ethan"]
    e.plan = [item(s, e, "17:00-18:00 | the kitchen | cooking chili | eat"), item(s, e, "18:00-19:00 | your room | reading | other")]
    s.next_item(e)
    s.s += 1200
    check = s.react_check(e, True)
    v, err = check({"react": "change", "now": "17:20-17:25 | your room | using the bathroom | bathroom", "say": "", "takes": None,
                    "thought": "", "message": ""})
    assert err is None
    s.resolve([(e, v)], ["Ethan", "Claire"])
    assert e.activity["what"] == "using the bathroom" and e.loc == e.room
    rest = [x for x in e.plan if x["status"] == "pending"]
    assert [(x["what"], S.hhmm(x["start"]), S.hhmm(x["end"])) for x in rest] == [("cooking chili", "17:25", "18:00"),
                                                                              ("reading", "18:00", "19:00")]
    _, err = check({"react": "talk", "now": "", "say": "", "takes": None, "thought": "", "message": ""})
    assert err == "write your first words in SAY"
    _, err = s.react_check(e, False)({"react": "talk", "now": "", "say": "hi", "takes": None, "thought": "", "message": ""})
    assert err == "REACT must be continue or change"


def test_plan_lines_resolve_places_times_and_gaps():
    s = at_home(time="22:00")
    e = s.p["Ethan"]
    assert s.item(e, P.schedule_line("22:00-22:30 | the attic | sorting | other"))[1].startswith("place must be")
    late = item(s, e, "23:30-07:00 | your room | sleeping | sleep")
    assert late["end"] - late["start"] == 7.5 * 3600
    assert item(s, e, "22:00-24:00 | Claire's room | watching a movie with Claire | other")["place"] == "Claire's room"
    assert item(s, e, "22:00-23:00 | out: The Taco Place | eating tacos | eat")["place"] == "out:taco place"
    plan = ("TODAY: A quiet evening.\n21:50-22:30 | kitchen | making tea | drink\n22:45-23:00 | your room | reading | other\n"
            "22:50-23:20 | your room | texting Claire | other\n23:30-07:00 | your room | sleeping | sleep")
    script(s.make_plan(e, None), lambda kind, prompt: plan if kind == "plan" else None)
    got = [(S.hhmm(x["start"]), S.hhmm(x["end"]), x["what"]) for x in e.plan]
    assert got == [("22:00", "22:45", "making tea"), ("22:45", "23:00", "reading"), ("23:00", "23:30", "texting Claire"),
                   ("23:30", "07:00", "sleeping")]


def test_out_places_named_two_ways_are_the_same_place():
    s = at_home()
    e, c = s.p["Ethan"], s.p["Claire"]
    s.move(c, "out:taco place on liberty avenue")
    s.move(e, "out:taco place")
    assert s.together(e, c)
    s.move(c, "out:")
    s.move(e, "out:")
    assert not s.together(e, c)


def test_sleep_is_a_plan_item_the_night_asks_for_an_alarm_and_a_nap_ends_with_its_item():
    s = at_home(time="23:00", Ethan="Ethan's room")
    e = s.p["Ethan"]
    s.start_item(e, item(s, e, "23:00-07:00 | your room | sleeping | sleep"))
    assert e.asleep and e.night and e in s.going_to_bed
    script(s.bedtime(), lambda kind, prompt: "Tired.\nABOUT CLAIRE: fine.\nSTATUS: ok.\nALARM: 05:30" if kind == "nightly" else None)
    assert S.hhmm(e.wake_s) == "05:30" and e.last_night == 1
    s2 = at_home(time="14:00", Ethan="Ethan's room")
    e2 = s2.p["Ethan"]
    s2.start_item(e2, item(s2, e2, "14:00-14:40 | your room | taking a nap | nap"))
    assert e2.asleep and not e2.night and S.hhmm(e2.wake_s) == "14:40"


def test_feelings_are_perceived_and_never_force_anything():
    s = at_home(Ethan="Ethan's room")
    e = s.p["Ethan"]
    e.plan = [item(s, e, "17:00-19:00 | your room | reading | other")]
    s.next_item(e)
    e.news, e.hunger, e.bladder = False, 56.0, 99.9
    s.feelings(e)
    assert e.news and any(r.endswith("You notice you are getting hungry.") for r in e.recent)
    for _ in range(60):
        s.tick_body(e)
        s.advance(e)
        s.s += STEP
    assert e.bladder == 100 and e.activity["what"] == "reading" and not types(s, "bathroom", "sleep")
    e.news = False
    s.feelings(e)
    assert not e.news  # already felt; it re-arms only after easing


def test_a_meal_counts_in_proportion_to_how_much_was_eaten():
    s = at_home()
    e, c = s.p["Ethan"], s.p["Claire"]
    for p in (e, c):
        p.hunger = 70.0
        p.plan = [item(s, p, "17:00-17:30 | kitchen | eating dinner | eat")]
        s.next_item(p)
    s.s += 900
    s.end_activity(c, "changed")
    s.s += 900
    s.end_activity(e, "done")
    assert e.hunger == W.FULL_AFTER and abs(c.hunger - 40.0) < 0.5
    assert e.last_ate[0] == "eating dinner" and c.last_ate[0] == "eating dinner"


def test_texts_thread_change_plans_and_a_last_text_leads_to_a_revision():
    s = at_home(Ethan="Ethan's room", Claire="out:grocery store")
    e, c = s.p["Ethan"], s.p["Claire"]
    s.send(e, "Claire, want to grab tacos at 7?")
    s.deliver_messages()
    assert c.inbox and 'Ethan texted you: "want to grab tacos at 7?"' in c.recent[-1]
    reply = "INNER: yes!\nSAY: omw home now\nREPLY_IN: 0\nCONTINUE: no\nNOW: 17:00-17:20 | your room | heading home | other"
    script(s.converse(c.inbox.pop(0), c), lambda kind, prompt: reply if kind == "text" else None)
    assert c.loc == c.room and c.activity["what"] == "heading home" and s.thread is None
    s.deliver_messages()
    assert e.revise_due and not e.inbox
    s.send(e, "Claire, want to grab tacos at 7?")
    assert types(s, "repeat_message") == ["repeat_message"]
