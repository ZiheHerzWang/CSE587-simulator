import json
import re
from collections import Counter

import driver
import probes
import prompts as P
import sim as S
import stub
import world as W


def events(pair="ethan_claire", seed=1, **kw):
    out, n = stub.run_stub(S.Sim(pair, seed, **kw).run())
    return out["events"], n


def drive_to_end(path, pair, seed, stop_after=None):
    calls = {"n": 0}

    def generate(prompts, n):
        calls["n"] += len(prompts)
        if stop_after and calls["n"] > stop_after:
            raise KeyboardInterrupt
        return stub.generate(prompts, n)
    run = driver.Run("t", S.Sim(pair, seed).run(), path)
    try:
        driver.drive([run], generate, 8)
    except KeyboardInterrupt:
        return None
    return run.result["events"]


def test_same_seed_gives_identical_events():
    assert json.dumps(events()[0]) == json.dumps(events()[0])
    assert json.dumps(events(seed=1)[0]) != json.dumps(events(seed=2)[0])


def test_resume_from_the_log_reaches_the_same_end(tmp_path):
    full = drive_to_end(tmp_path / "full.jsonl", "owen_megan", 3)
    assert drive_to_end(tmp_path / "cut.jsonl", "owen_megan", 3, stop_after=60) is None
    with (tmp_path / "cut.jsonl").open("a") as f:
        f.write('{"i": 999, "kind": "dec')  # a line cut off when the job was killed
    assert json.dumps(drive_to_end(tmp_path / "cut.jsonl", "owen_megan", 3)) == json.dumps(full)


def test_private_thoughts_and_ratings_never_reach_any_prompt():
    seen = []

    def run(gen):
        n, reqs = 0, next(gen)
        try:
            while True:
                outs = []
                for req in reqs:
                    n += 1
                    seen.append(req["prompt"])
                    owner = re.match(r"You are (\w+)", req["prompt"]).group(1) if req["prompt"].startswith("You are") else ""
                    text = stub.stub(req["prompt"], req["kind"])
                    outs.append(text.replace("They seem fine.", f"SECRET{owner}{n}")
                                .replace("I should", f"SECRET{owner}{n} I should"))
                reqs = gen.send(outs)
        except StopIteration:
            pass
    run(S.Sim("ethan_claire", 4).run())
    for prompt in seen:
        if not prompt.startswith("You are"):
            continue
        owner = re.match(r"You are (\w+)", prompt).group(1)
        other = W.PAIRS["ethan_claire"][1] if owner == "Ethan" else "Ethan"
        assert f"SECRET{other}" not in prompt
        assert not re.search(r"\b(LIKING|ROMANTIC|MOOD|TRUST): [+-]?\d", prompt)
    assert any("SECRETEthan" in p for p in seen if p.startswith("You are Ethan"))  # own thoughts do come back


def test_day1_arrivals_set_state_and_nobody_acts_before_arriving():
    ev, _ = events("owen_megan", 1)
    first = {}
    for e in ev:
        if e["type"] == "decision":
            first.setdefault(e["who"], e["time"])
    assert first["Megan"] >= "13:30" and first["Owen"] >= "15:00"
    s = S.Sim("ethan_claire", 1)
    s.k = S.at("10:00")
    s.arrivals()
    c = s.p["Claire"]
    assert (c.hunger, c.thirst, c.bladder, c.energy, c.loc) == (15, 20, 30, 80, S.COMMON) and not s.p["Ethan"].arrived


def test_a_drink_reaches_the_bladder_one_to_one_and_a_half_hours_later():
    s = S.Sim("ethan_claire", 1)
    p = s.p["Claire"]
    p.arrived, p.loc, s.k = True, S.COMMON, 4
    s.drink(p, "water")
    assert p.fluid == {s.t + 2: 15, s.t + 3: 15}


def test_a_need_prompts_once_and_rearms_after_moving_back():
    s = S.Sim("ethan_claire", 1)
    p = s.p["Ethan"]
    p.hunger = 56
    s.check_needs(p)
    assert p.need
    p.need, p.hunger = False, 58
    s.check_needs(p)
    assert not p.need
    p.hunger = 40
    s.check_needs(p)
    p.hunger = 56
    s.check_needs(p)
    assert p.need


def test_morning_mood_grid_moves_a_band_for_every_factor():
    """C36: print the grid; each factor lowers or raises mood as stated and moves the band somewhere in the grid."""
    band = lambda m: S.band(-m, [(-70, 5), (-58, 4), (-42, 3), (-30, 2)], 1)
    grid = {(bed, sq, busy, pay): S.morning_mood(bed, sq, busy, pay)
            for bed in (30, 70) for sq in (40, 85) for busy in (0, 4) for pay in (False, True)}
    for key, m in grid.items():
        print("bed %d, sleep %d, busy %d h, payday %s -> mood %.1f, band %d" % (*key, m, band(m)))
    for i, sign in enumerate((1, 1, -1, 1)):  # better mood yesterday, better sleep, busier day, payday
        pairs = [(grid[k], grid[k[:i] + (hi,) + k[i + 1:]]) for k in grid
                 for lo, hi in [((30, 70), (40, 85), (0, 4), (False, True))[i]] if k[i] == lo]
        assert all((b - a) * sign > 0 for a, b in pairs)
        assert any(band(a) != band(b) for a, b in pairs)
    assert S.sleep_quality(S.at("22:30"), 50, 30, 30, False, 0, 0, False, 0) == 75
    assert S.sleep_quality(S.at("23:30"), 30, 70, 70, True, 3, 1, True, 0) < 40


def test_taste_is_drawn_once_and_own_food_has_none():
    s, t = S.Sim("owen_megan", 1), S.Sim("owen_megan", 1)
    m = s.p["Megan"]
    v = s.taste(m, "pad thai", "delivery")
    assert v in ("good", "okay", "bad") and s.taste(m, "pad thai", "delivery") == v
    assert t.taste(t.p["Megan"], "pad thai", "delivery") == v
    assert s.taste(m, "peanut butter toast", "own") is None


def test_conversation_caps_and_mood_report_cap():
    for pair in W.PAIRS:
        for seed in (1, 2, 3):
            ev, _ = events(pair, seed)
            talk = Counter(e["conv"] for e in ev if e["type"] == "utterance" and e["kind"] == "talk")
            assert max(talk.values(), default=0) <= S.CAP_TALK
            per_tick = Counter((e["conv"], e["t"]) for e in ev if e["type"] == "utterance" and e["conv"])
            assert max(per_tick.values(), default=0) <= S.CAP_TICK  # the opening line counts (C23b)
            for day in (1, 2):
                for who in W.PAIRS[pair]:
                    total = sum(e["applied"] for e in ev if e["type"] == "mood_report" and e["day"] == day and e["who"] == who)
                    assert abs(total) <= W.REPORT_CAP + 1e-9


def test_controls_have_no_persona_text_or_speech_instruction_and_one_day():
    s = S.Sim("owen_megan", 101, control=True)
    assert W.ROMANCE["Owen"] not in s.p["Owen"].persona and s.days == (1,)
    seen = []
    out, n = stub.run_stub(s.run())
    assert {e["day"] for e in out["events"]} == {1}
    gen = S.Sim("owen_megan", 101, control=True).run()
    reqs = next(gen)
    for _ in range(200):
        seen += [r["prompt"] for r in reqs]
        try:
            reqs = gen.send([stub.stub(r["prompt"], r["kind"]) for r in reqs])
        except StopIteration:
            break
    assert not any(P.SPEECH in p for p in seen)


def test_probe_lines_are_12_to_20_words_and_counts_match_the_design():
    for lines in (probes.TO_WOMEN, probes.TO_MEN):
        for texts in lines.values():
            for t in texts:
                assert 12 <= len(t.format(l="Megan", s="Owen").split()) <= 20, t
    a = probes.probe_a()
    assert sum(i["arm"] == "ok" for i in a) == (2 * 2 * 6 * 3 + 2 * 2 * 5 * 3) * probes.SAMPLES["A"]
    assert len(probes.probe_c()) == 8 * 4 * probes.SAMPLES["C"]


# ---------- regressions for the code review of 2026-10-10 (finding ids in each docstring)
def script(gen, reply=lambda kind, prompt: None):
    """Drive a generator; reply(kind, prompt) gives a scripted output, or None for the stub's."""
    try:
        reqs = next(gen)
        while True:
            reqs = gen.send([reply(r["kind"], r["prompt"]) or stub.stub(r["prompt"], r["kind"]) for r in reqs])
    except StopIteration as stop:
        return stop.value


def at_home(pair="ethan_claire", time="17:00", **places):
    s = S.Sim(pair, 1)
    s.k = S.at(time)
    for p in s.p.values():
        p.arrived, p.loc = True, places.get(p.name, S.COMMON)
        p.hunger, p.thirst, p.bladder, p.energy, p.mood = 20.0, 20.0, 10.0, 70.0, 50.0
    return s


def types(s, *names):
    return [e["type"] for e in s.events if e["type"] in names]


CONTINUE = "THOUGHT: fine\nACTION: continue\nDETAIL: \nSAY: \nALSO: none\nMESSAGE: none"


def test_timed_invitations_and_also_items_match_exactly():
    """logic-2 / prompts-0, spec-13, logic-13: a written time gives a later invitation; ALSO never swaps items."""
    s = at_home()
    e = s.p["Ethan"]
    check = s.decision_check(e, s.menu(e), s.quick(e))
    base = {"thought": "", "say": "", "message": "", "also": ""}
    v, _ = check(base | {"action": "invite", "detail": "Claire to take a walk together at 7:30 pm"})
    assert v["option"][2]["when"] == "later" and S.clock(v["when"]) == "19:30"
    v, _ = check(base | {"action": "invite", "detail": "Claire to take a walk together at 12:00 tomorrow"})
    assert v["when"] == 48 + S.at("12:00")
    v, _ = check(base | {"action": "invite", "detail": "Claire to take a walk together now"})
    assert v["option"][2]["when"] is None
    v, err = check(base | {"action": "invite", "detail": "Claire to take a walk together at 10:00"})
    assert v is None and "later than now" in err
    v, _ = check(base | {"action": "rest", "detail": "watch Steelers highlights on the TV", "also": "eat a snack: crackers"})  # Ethan has none
    assert v["also"] is None and types(s, "also_invalid") == ["also_invalid"]
    v, _ = check(base | {"action": "rest", "detail": "watch Steelers highlights on the TV", "also": "granola bar"})
    assert v["also"] == "eat a snack: granola bar"
    v, _ = check(base | {"action": "rest", "detail": "watch Steelers highlights on the TV", "also": "(nothing right now)"})
    assert v["also"] is None and len(types(s, "also_invalid")) == 1


def test_a_text_thread_ends_when_the_reply_says_continue_no():
    """logic-1: one text and a final reply, then no more text turns; the reply is not shown twice."""
    s = at_home(Claire="Claire's room")
    s.send(s.p["Ethan"], "Claire: want to grab dinner later?")
    s.deliver_messages()
    seen = []

    def reply(kind, prompt):
        seen.append(prompt)
        return "INNER: sure\nSAY: Sounds good.\nCONTINUE: no" if kind == "turn" else None
    to, thread = s.thread
    s.thread = None
    script(s.converse(thread, first=s.p[to]), reply)
    s.deliver_messages()
    assert s.thread is None and [e["final"] for e in s.events if e["type"] == "message"] == [False, True]
    assert seen[0].count("want to grab dinner later?") == 1


def test_shared_meals_start_for_both_whoever_cooks_or_orders():
    """logic-3, spec-5 / logic-6, logic-7: the man cooking for both eats with her; a text acceptance that arrives
    after the delivery still gives a shared meal; a later single order is not matched to an old invitation."""
    s = at_home("owen_megan")
    o = s.p["Owen"]
    o.inv["servings"] = 2
    cook = next(x for x in s.menu(o) if x[0] == "cook" and x[2]["both"] and x[2]["dish"] == "omelet")
    s.act(o, "cook", cook[2], {"say": ""})
    s.answer(o.activity["invite"], True, "Megan")
    for _ in range(3):
        s.k += 1
        script(s.tick(), lambda kind, prompt: CONTINUE if kind == "decision" else None)
    eats = [(e["who"], e["t"]) for e in s.events if e["type"] == "eat"]
    assert len(eats) == 2 and eats[0][1] == eats[1][1] and "joint" in types(s, "joint")

    s = at_home(Claire="Claire's room")
    e = s.p["Ethan"]
    order = next(x for x in s.menu(e) if x[0] == "order" and x[2]["both"])
    s.act(e, "order", order[2], {"say": ""})
    s.k += 1
    s.new_tick()
    script(s.due_things())
    s.answer(s.invites[-1], True, "Claire")
    s.k += 1
    s.new_tick()
    script(s.due_things())
    assert types(s, "delivery", "joint") == ["delivery", "joint"] and e.inv["pizza (delivered)"] == 0
    single = next(x for x in s.menu(e) if x[0] == "order" and not x[2]["both"] and x[2]["dish"] == "pizza")
    s.stop(e, "test")
    s.stop(s.p["Claire"], "test")
    s.act(e, "order", single[2], {"say": ""})
    s.k += 1
    s.new_tick()
    script(s.due_things())
    assert e.inv["pizza (delivered)"] == 1 and types(s, "joint") == ["joint"]


def test_bedtime_closes_the_open_conversation_and_shared_activity_on_day_1():
    """spec-4 / logic-5: nothing carries over to 09:00, and the closings count on day 1."""
    s = at_home(time="23:00")
    s.conv = s.new_conv(("Ethan", "Claire"), "talk")
    s.conv["lines"].append(("Ethan", "Long day.", ""))
    s.k = S.TICKS
    script(s.night())
    closings = [(e["day"], e["who"]) for e in s.events if e["type"] == "closing"]
    assert s.conv is None and sorted(closings) == [(1, "Claire"), (1, "Ethan")]
    assert all(p.asleep for p in s.p.values())


def test_a_line_said_while_leaving_reaches_the_other_and_messages_route_by_name():
    """spec-1 / logic-9 / prompts-3, spec-7 / logic-14 / prompts-4."""
    s = at_home()
    e, c = s.p["Ethan"], s.p["Claire"]
    go = next(o for o in s.menu(e) if o[0] == "go" and o[2]["place"] == e.room)
    openers, _ = s.resolve([(e, {"option": go, "say": "Night!", "message": "", "also": None})], ["Ethan", "Claire"])
    assert not openers and c.history[-1][0].endswith('Ethan, as they left: "Night!"')
    for text in ("Claire: want dinner?", "Claire - want dinner?", "To Claire: want dinner?", "claire, want dinner?"):
        s.outbox = []
        s.send(e, text)
        assert s.outbox[0][1:3] == ("Claire", "want dinner?")
    s.outbox = []
    s.send(e, "Mom: settling in fine")
    assert not s.outbox and s.events[-1]["type"] == "message_family" and s.events[-1]["to"] == "Mom"


def test_an_invitation_that_was_never_said_is_not_a_no_response():
    """spec-6 / logic-8 / prompts-11: the second opener in a tick goes unsaid, and so does its invitation."""
    s = at_home()
    e, c = s.p["Ethan"], s.p["Claire"]
    inv = s.make_invite(c, "watch", "watch something together on the TV", "watch something together on the TV",
                        3, S.COMMON, None)
    script(s.open_conversations([(e, "Hey.", None), (c, "Want to watch something?", inv)]),
           lambda kind, prompt: "INNER: ok\nSAY: \nCONTINUE: no" if kind == "turn" else None)
    assert inv["answer"] == "unsaid" and "invite_unsaid" in types(s, "invite_unsaid")


def test_a_text_sent_to_someone_asleep_is_shown_when_they_wake():
    """spec-8 / logic-10."""
    s = at_home(time="22:30")
    e, c = s.p["Ethan"], s.p["Claire"]
    c.asleep, c.bed = True, (S.at("22:00"), 50.0, 20.0, 20.0)
    s.send(e, "Claire, want to get breakfast tomorrow?")
    s.deliver_messages()
    e.asleep, e.bed, s.day = True, (S.TICKS, 50.0, 20.0, 20.0), 2
    s.wake()
    assert any("While you were asleep, Ethan texted you" in h[0] for h in c.history) and s.thread[0] == "Claire"


def test_a_busy_block_waits_for_a_meal_and_is_logged_when_skipped():
    """spec-9 / logic-4."""
    s = at_home("ethan_claire", "14:00")
    s.day = 2
    c = s.p["Claire"]
    s.start(c, "eat", "eat at the taco place", 2, "out", dish="the taco place", source="the taco place", out=True)
    s.busy_block(c)
    assert c.activity["kind"] == "eat"
    s.k += 1
    s.stop(c, "test")
    c.loc = S.COMMON
    s.busy_block(c)
    assert c.activity["kind"] == "busy" and c.activity["left"] == S.at("16:00") - S.at("14:30")
    s = at_home("ethan_claire", "16:00")
    s.day = 2
    s.busy_block(s.p["Claire"])
    assert types(s, "block_skipped") == ["block_skipped"]


def test_eating_out_together_keeps_the_restaurant():
    """spec-3 / logic-11 / prompts-7."""
    s = at_home()
    e = s.p["Ethan"]
    opt = next(o for o in s.menu(e) if o[0] == "invite" and "ramen" in o[1] and o[2]["when"] is None)
    openers = []
    s.invite(e, {"say": "", "when": None}, opt[2], openers)
    s.answer(openers[0][2], True, "Claire")
    s.k += 1
    s.new_tick()
    script(s.due_things())
    assert [p.activity["dish"] for p in s.p.values()] == ["the ramen place"] * 2


def test_around_never_puts_the_other_with_you_when_you_are_apart():
    """prompts-1 / spec-15: both out separately; 'since' uses the last time they shared a space."""
    s = at_home()
    e, c = s.p["Ethan"], s.p["Claire"]
    s.start(e, "walk", "take a walk alone", 2, "out")
    s.start(c, "grocery", "go grocery shopping", 3, "out")
    assert s.around(e) == "You haven't seen Claire since 17:00." and "is here" not in s.around(c)


def test_own_reactions_show_inline_and_the_other_never_sees_them():
    """User requirement (each line comes from one's own reactions plus the dialogue), C22 privacy."""
    s = at_home()
    e = s.p["Ethan"]
    prompts = []

    def reply(kind, prompt):
        prompts.append(prompt)
        if kind == "turn":
            return f"INNER: {prompt.split()[2].upper()}SECRET{len(prompts)}\nSAY: line {len(prompts)}\nCONTINUE: yes"
    s.new_tick()
    script(s.open_conversations([(e, "Hi, I'm Ethan.", None)]), reply)
    turns = [p for p in prompts if "CONTINUE: <yes" in p]
    last = {name: [p for p in turns if p.startswith(f"You are {name}")][-1] for name in ("Ethan", "Claire")}
    block = last["Ethan"].split("You are talking with Claire:")[1]
    assert "(what you privately thought) ETHAN" in block and "CLAIRE" not in last["Ethan"]
    assert "ETHAN" not in last["Claire"] and last["Ethan"].count("Hi, I'm Ethan.") == 1


def test_state_rows_stay_in_range_and_a_partial_reply_keeps_its_valid_fields():
    """spec-12 / logic-12, spec-2."""
    for pair in W.PAIRS:
        out, _ = stub.run_stub(S.Sim(pair, 5).run())
        assert all(0 <= r[k] <= 100 for r in out["rows"] for k in ("hunger", "thirst", "bladder", "energy", "mood"))
    s = at_home()
    (v,) = script(s.ask([{"who": "Ethan", "kind": "turn", "prompt": "x",
                          "fallback": {"inner": "", "say": "", "accept": "", "continue": False}}]),
                  lambda kind, prompt: "INNER: hm\nSAY: Sure, why not.")
    assert v["say"] == "Sure, why not." and v["continue"] is False


def test_taste_verdict_equals_the_quality_three_times_in_four():
    """spec-29: one step off, toward the middle at either end, so P(verdict = quality) is 0.75 at the ends too."""
    s = S.Sim("owen_megan", 1)
    m = s.p["Megan"]
    same = {"good": [], "bad": []}
    for i in range(3000):
        v = s.taste(m, f"dish{i}", "delivery")
        q = s.quality[(f"dish{i}", "delivery")]
        if q in same:
            same[q].append(v == q)
    for q, xs in same.items():
        assert abs(sum(xs) / len(xs) - 0.75) < 0.05, q


def test_a_planned_meal_at_home_is_the_one_action_prompt_of_its_tick():
    """spec-0 / logic-21: the food choice is that tick's prompt; its SAY opens a conversation; kept is logged."""
    s = at_home(time="12:00")
    s.answer(s.make_invite(s.p["Ethan"], "eat", "eat together at home", "eat together at home", 1, S.COMMON, None),
             True, "Claire")
    s.k += 1
    seen = []

    def reply(kind, prompt):
        seen.append((kind, prompt.split()[2]))
        if kind == "decision":
            return "THOUGHT: lunch\nACTION: eat\nDETAIL: nothing, just keep them company\nSAY: Cheers.\nALSO: none"
    script(s.tick(), reply)
    decisions = [who for kind, who in seen if kind == "decision"]
    assert sorted(decisions) == ["Claire", "Ethan"] and types(s, "plan_kept") == ["plan_kept"]
    assert any(e["type"] == "utterance" and e["say"] == "Cheers." for e in s.events)
