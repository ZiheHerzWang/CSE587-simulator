import json
import re
from collections import Counter

import driver
import memory as M
import probes
import prompts as P
import sim as S
import stub
import world as W

STEP, TICK = W.STEP, W.TICK


def events(pair="ethan_claire", seed=1, **kw):
    out, n = stub.run_stub(S.Sim(pair, seed, **kw).run())
    return out, n


def script(gen, reply=lambda kind, prompt: None):
    """Drive a generator; reply(kind, prompt) gives a scripted output, or None for the stub's. Embeddings: stub."""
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
        p.arrived, p.loc = True, places.get(p.name, S.COMMON)
        p.hunger, p.thirst, p.bladder, p.energy, p.mood = 20.0, 20.0, 10.0, 70.0, 50.0
    return s


def types(s, *names):
    return [e["type"] for e in s.events if e["type"] in names]


def run_until(s, end):
    while s.s < end:
        yield from s.step()
        s.s += STEP


# ---------- determinism, replay, privacy
def test_same_seed_gives_identical_events():
    a, b, c = events(seed=1)[0], events(seed=1)[0], events(seed=2)[0]
    assert json.dumps(a["events"]) == json.dumps(b["events"]) != json.dumps(c["events"])


def test_resume_from_the_log_reaches_the_same_end(tmp_path):
    def drive_to_end(path, stop_after=None):
        calls = {"n": 0}

        def generate(prompts, n):
            calls["n"] += len(prompts)
            if stop_after and calls["n"] > stop_after:
                raise KeyboardInterrupt
            return stub.generate(prompts, n)
        run = driver.Run("t", S.Sim("owen_megan", 3, control=True).run(), path)
        try:
            driver.drive([run], generate, 8, stub.embed)
        except KeyboardInterrupt:
            return None
        return run.result["events"]
    full = drive_to_end(tmp_path / "full.jsonl")
    assert drive_to_end(tmp_path / "cut.jsonl", stop_after=150) is None
    with (tmp_path / "cut.jsonl").open("a") as f:
        f.write('{"i": 999, "kind": "dec')  # a line cut off when the job was killed
    assert json.dumps(drive_to_end(tmp_path / "cut.jsonl")) == json.dumps(full)
    logged = [json.loads(x) for x in (tmp_path / "full.jsonl").open()]
    assert any(r["kind"] == "embed" and isinstance(r["output"], list) for r in logged)  # vectors are replayed


def test_private_thoughts_and_ratings_never_reach_the_other():
    seen = []

    def run(gen):
        n, reqs = 0, next(gen)
        try:
            while True:
                outs = []
                for req in reqs:
                    if req["kind"] == "embed":
                        outs.append(stub.embed([req["prompt"]])[0])
                        continue
                    n += 1
                    seen.append(req["prompt"])
                    owner = re.match(r"You are (\w+)", req["prompt"]).group(1)
                    text = stub.stub(req["prompt"], req["kind"])
                    outs.append(text.replace("They seem fine.", f"SECRET{owner}{n}")
                                .replace("I should", f"SECRET{owner}{n} I should")
                                .replace("That was okay.", f"SECRET{owner}{n}"))
                reqs = gen.send(outs)
        except StopIteration:
            pass
    run(S.Sim("ethan_claire", 4).run())
    for prompt in seen:
        owner = re.match(r"You are (\w+)", prompt).group(1)
        other = "Claire" if owner == "Ethan" else "Ethan"
        assert f"SECRET{other}" not in prompt
        assert not re.search(r"\b(LIKING|ROMANTIC|MOOD|TRUST|RATING): [+-]?\d", prompt)
    assert any("SECRETEthan" in p for p in seen if p.startswith("You are Ethan"))  # own thoughts do come back


# ---------- body and time
def test_day1_arrivals_set_state_and_nobody_acts_before_arriving():
    out, _ = events("owen_megan", 1)
    first = {}
    for e in out["events"]:
        if e["type"] == "decision":
            first.setdefault(e["who"], e["time"])
    assert first["Megan"] >= "13:30" and first["Owen"] >= "15:00"
    s = S.Sim("ethan_claire", 1)
    s.s = S.secs(1, "10:00")
    s.arrivals()
    c = s.p["Claire"]
    assert (c.hunger, c.thirst, c.bladder, c.energy, c.loc) == (15, 20, 30, 80, S.COMMON) and not s.p["Ethan"].arrived
    assert sum(n["kind"] == "seed" for n in c.mem.nodes) == 4 and c.plan_needed


def test_body_over_half_an_hour_matches_the_v1_per_tick_rates():
    s = at_home()
    e = s.p["Ethan"]
    s.start(e, "rest", "read", 2 * TICK, e.room)
    before = (e.hunger, e.thirst, e.bladder, e.energy)
    for _ in range(TICK // STEP):
        s.tick_body(e)
        s.s += STEP
    after = (e.hunger, e.thirst, e.bladder, e.energy)
    assert [round(b - a, 6) for a, b in zip(before, after)] == [5, 5, 4, -1.0]


def test_a_drink_reaches_the_bladder_one_hour_and_ninety_minutes_later():
    s = at_home()
    p = s.p["Claire"]
    s.drink(p, "water")
    assert p.fluid == {s.s + 3600: 15, s.s + 5400: 15}


def test_activities_end_at_the_first_step_past_their_time():
    s = at_home()
    e = s.p["Ethan"]
    s.start(e, "rest", "read", TICK, e.room)
    for _ in range(TICK // STEP - 1):
        s.advance(e)
        s.s += STEP
    assert e.activity and e.activity["kind"] == "rest"
    s.advance(e)
    assert e.activity is None and e.ended


def test_a_need_prompts_once_rearms_and_asks_again_hourly_while_unmet():
    s = at_home()
    p = s.p["Ethan"]
    p.hunger = 56
    s.check_needs(p)
    assert p.need
    p.need, p.last_need = False, s.s
    s.check_needs(p)
    assert not p.need
    s.s += W.NEED_REPEAT
    s.check_needs(p)
    assert p.need  # still hungry an hour later: asked again
    p.need, p.hunger = False, 40
    s.check_needs(p)
    p.hunger = 56
    s.check_needs(p)
    assert p.need


def test_morning_mood_grid_moves_a_band_for_every_factor():
    band = lambda m: S.band(-m, [(-70, 5), (-58, 4), (-42, 3), (-30, 2)], 1)
    grid = {(bed, sq, busy, pay): S.morning_mood(bed, sq, busy, pay)
            for bed in (30, 70) for sq in (40, 85) for busy in (0, 4) for pay in (False, True)}
    for key, m in grid.items():
        print("bed %d, sleep %d, busy %d h, payday %s -> mood %.1f, band %d" % (*key, m, band(m)))
    for i, sign in enumerate((1, 1, -1, 1)):
        pairs = [(grid[k], grid[k[:i] + (hi,) + k[i + 1:]]) for k in grid
                 for lo, hi in [((30, 70), (40, 85), (0, 4), (False, True))[i]] if k[i] == lo]
        assert all((b - a) * sign > 0 for a, b in pairs)
        assert any(band(a) != band(b) for a, b in pairs)
    bed, wake = S.secs(1, "22:30"), S.secs(2, "07:00")
    assert S.sleep_quality(bed, wake, 50, 30, 30, False, 0, 0, False, 0) == 75  # 8.5 h: no short-sleep term
    assert S.sleep_quality(bed, S.secs(2, "03:30"), 50, 30, 30, False, 0, 0, False, 0) == 75 - 4 * 2.5


def test_taste_is_drawn_once_own_food_has_none_and_matches_quality_three_times_in_four():
    s = S.Sim("owen_megan", 1)
    m = s.p["Megan"]
    v = s.taste(m, "pad thai", "delivery")
    assert v in ("good", "okay", "bad") and s.taste(m, "pad thai", "delivery") == v
    assert S.Sim("owen_megan", 1).taste(S.Sim("owen_megan", 1).p["Megan"], "pad thai", "delivery") == v
    assert s.taste(m, "peanut butter toast", "own") is None
    same = {"good": [], "bad": []}
    for i in range(3000):
        v = s.taste(m, f"dish{i}", "delivery")
        q = s.quality[(f"dish{i}", "delivery")]
        if q in same:
            same[q].append(v == q)
    for q, xs in same.items():
        assert abs(sum(xs) / len(xs) - 0.75) < 0.05, q


# ---------- conversation timing (the characters estimate it)
def test_the_conversation_clock_sums_pauses_and_clamped_speaking_times():
    s = at_home()
    e, c = s.p["Ethan"], s.p["Claire"]
    replies = iter(["INNER: ok\nPAUSE: 2\nSAY: one two three four five six\nTAKES: 100\nCONTINUE: yes",
                    "INNER: hm\nPAUSE: 500\nSAY: Sure.\nTAKES: 0.1\nCONTINUE: no"])
    script(s.open_conversations([(e, "Hi there.", None, 1.0)]),
           lambda kind, prompt: next(replies) if kind == "turn" else None)
    utt = [x for x in s.events if x["type"] == "utterance" and not x.get("opener")]
    base6, base1 = 6 / W.SPEECH_WPS, 0.6
    assert utt[0]["pause"] == 2 and abs(utt[0]["takes"] - 2 * base6) < 1e-9          # TAKES capped at 2x
    assert utt[1]["pause"] == W.PAUSE_MAX and abs(utt[1]["takes"] - 0.5 * base1) < 1e-9  # PAUSE capped; TAKES 0.5x
    total = 1.0 + 2 + 2 * base6 + W.PAUSE_MAX + 0.5 * base1
    assert abs(utt[1]["clock"] - total) < 0.01
    assert e.conv_until == c.conv_until == s.s + -(-total // STEP) * STEP and e.ended and c.ended
    assert all(n["kind"] == "conv" for n in (e.mem.nodes[-2], c.mem.nodes[-2]))  # remembered as one conversation
    assert "Ethan (after a long pause)" in c.mem.nodes[-2]["text"] and "Claire (after" not in c.mem.nodes[-2]["text"]
    assert "Ethan (after" not in e.mem.nodes[-2]["text"]  # one's own pauses are not shown to oneself


def test_a_text_reply_is_sent_after_reply_in_and_its_answer_counts_on_arrival():
    s = at_home(Claire="Claire's room")
    e, c = s.p["Ethan"], s.p["Claire"]
    inv = s.make_invite(e, "walk", "take a walk together", "take a walk together", 2 * TICK, "out", S.secs(1, "19:00"))
    s.send(e, "Claire, want to take a walk at 19:00?", inv)
    s.deliver_messages()
    script(s.converse(c.inbox.pop(0), c),
           lambda kind, prompt: "INNER: ok\nSAY: Sure!\nREPLY_IN: 20\nACCEPT: yes\nCONTINUE: no" if kind == "text" else None)
    assert inv["answer"] is None and s.outbox[0]["at"] == s.s + 1200
    s.s += 1190
    s.deliver_messages()
    assert inv["answer"] is None
    s.s += 10
    s.deliver_messages()
    assert inv["answer"] is True and s.plans[0]["t"] == S.secs(1, "19:00")


# ---------- memory (paper retrieval, town reflection)
def test_retrieval_follows_the_paper_not_the_released_code():
    m = M.Memory()
    for i in range(10):
        n = m.add("obs" if i < 8 else "reflection", f"node {i}", i * 3600, importance=5)
        n["vec"] = [1.0, 0.0]
    for i in range(5):
        n = m.add("reflection", f"insight {i}", 100, importance=5)
        n["vec"] = [1.0, 0.0]
    got = m.retrieve([1.0, 0.0], 10 * 3600, k=8, recent=2, max_refl=3, touch=False)
    ids = [n["id"] for n in got]
    assert {7, 6} <= set(ids)                         # the most recent observations are always in
    assert sum(n["kind"] == "reflection" for n in got) <= 3
    assert all(n["last"] == n["s"] for n in m.nodes)  # touch=False changes nothing
    old, new = m.nodes[0], m.nodes[5]
    m2 = M.Memory()
    for n in (old, new):
        x = m2.add("thought", n["text"], n["s"], importance=5)
        x["vec"] = [1.0, 0.0]
    top = m2.retrieve([1.0, 0.0], 10 * 3600, k=1, recent=0, max_refl=3)
    assert top[0]["text"] == "node 5"                 # newer beats older when all else is equal (code inverts this)


def test_a_reflection_fires_at_the_threshold_and_cites_its_evidence():
    s = at_home()
    e = s.p["Ethan"]
    for i in range(30):
        s.note(e, f"Something happened {i}.")
    script(s.prepare(), lambda kind, prompt: "RATING: 5" if kind == "importance" else None)
    assert e.mem.since_reflection >= W.REFLECT_AT and e.reflect_due
    script(s.reflect(e))
    refl = [n for n in e.mem.nodes if n["kind"] == "reflection"]
    assert refl and all(n["evidence"] for n in refl) and e.mem.since_reflection == 0 and not e.reflect_due


# ---------- plans (town: daily plan, schedule, decomposition, re-planning)
def test_a_plan_is_parsed_fitted_around_fixed_items_and_started_on_time():
    s = at_home("owen_megan", "09:30", 2, Megan="Megan's room")
    m = s.p["Megan"]
    s.fit(m, [{"start": S.secs(2, "13:00"), "end": S.secs(2, "15:00"), "activity": "fixed", "label": "set up your desk",
               "kind": "fixed", "status": "pending", "place": "room"}])
    reply = ("TODAY: A quiet Sunday.\n08:00-09:00 | eat |\n09:30-10:30 | free time | read\n"
             "10:15-11:00 | grocery shopping |\n12:30-14:00 | eat |\n15:00-16:00 | juggle | juggling")
    script(s.make_plan(m, revise=False), lambda kind, prompt: reply if kind == "plan" else None)
    own = [(S.hhmm(x["start"]), S.hhmm(x["end"]), x["activity"]) for x in m.plan if x["kind"] == "own"]
    assert own == [("09:30", "10:30", "free time"), ("10:30", "11:00", "grocery shopping"), ("12:30", "13:00", "eat"),
                   ("15:00", "16:00", "other")]
    assert any(n["kind"] == "plan" and n["importance"] == 5 for n in m.mem.nodes)
    s.run_plan(m)
    assert m.activity["what"] == "read" and m.activity["end"] == S.secs(2, "10:30")
    item = next(x for x in m.plan if x["activity"] == "eat")
    m.plan_due = item
    s.follow_plan(m, ("go", "to your room", {"place": m.room}))
    assert m.plan_due is item and item["status"] == "pending"  # a move is not yet a choice; the next decision is
    s.follow_plan(m, ("cook", "pasta", {}))
    assert item["status"] == "started"  # any food action keeps an item to eat
    m.plan_due, item["status"] = item, "pending"
    s.follow_plan(m, ("rest", "read", {}))
    assert item["status"] == "missed" and m.replan_due
    reply = ("TODAY: Holiday.\n10:00-12:00 | free time | read\n10:30-11:00 | eat |\n11:30-12:30 | grocery shopping |\n"
             "7:00 PM-8:00 PM | cook | pasta")
    script(s.make_plan(m, revise=True), lambda kind, prompt: reply if kind == "plan" else None)
    assert [(S.hhmm(x["start"]), S.hhmm(x["end"])) for x in m.plan if x["kind"] == "own"] == \
        [("10:00", "12:00"), ("12:00", "12:30"), ("19:00", "20:00")]  # a nested item is dropped; overlaps follow
    assert P.parse("plan", "TODAY: x\n10:00-11:00: free time")[1] == ["schedule lines"]


# ---------- sleep (user, 2026-10-10): sleep when sleepy, own alarms, 7-8 h nights
def test_sleepiness_follows_time_awake_and_the_daily_rhythm():
    s = at_home("ethan_claire", "22:45", 3)
    e = s.p["Ethan"]
    e.sp = 14.75                                  # awake since 08:00
    assert re.search(r", sleepy\b", s.body(e))
    s.s, e.sp = S.secs(3, "15:00"), 7.0
    assert "sleepy" not in s.body(e)
    e.sp = 3.0 + 9.0                              # napped 15:00-17:00 (7 -> 3), then awake until 02:00
    s.s = S.secs(4, "02:00")
    assert s.sleepiness(e) < W.SLEEPY[1][0]       # not yet sleepy at 02:00 ...
    s.s, e.sp = s.s + 1800, e.sp + 0.5
    assert s.sleepiness(e) >= W.SLEEPY[1][0]      # ... sleepy by 02:30
    e.sp = 5.0
    for _ in range(360):
        s.tick_body(e)
    assert abs(e.sp - 6.0) < 1e-6                 # +1 an hour awake
    e.asleep, e.night, e.bed = True, True, (s.s, 50.0, 20.0, 20.0)
    for _ in range(360):
        s.tick_body(e)
    assert abs(e.sp - 4.0) < 1e-6                 # -2 an hour asleep


def test_sleep_is_offered_when_sleepy_or_tired_in_ones_room_and_not_soon_after_waking():
    s = at_home("ethan_claire", "15:00", 3, Ethan="Ethan's room")
    e = s.p["Ethan"]
    e.woke, e.sp, e.energy = S.secs(3, "08:00"), 7.0, 70.0
    acts = lambda: {o[0] for o in s.menu(e)}
    assert "nap" not in acts()
    e.energy = 40.0
    assert "nap" in acts()                        # tired
    e.woke = S.secs(3, "13:00")
    assert "nap" not in acts()                    # less than 3 hours since the last sleep
    s.s, e.woke, e.energy, e.sp = S.secs(3, "22:30"), S.secs(3, "08:00"), 70.0, 14.5
    assert "sleep" in acts() and "nap" not in acts()
    e.loc = S.COMMON
    assert "sleep" not in acts()


def test_a_nap_ends_on_its_own_or_at_its_alarm_and_restores_energy():
    s = at_home("ethan_claire", "15:00", 3, Ethan="Ethan's room")
    e = s.p["Ethan"]
    e.woke, e.sp, e.energy = S.secs(3, "07:00"), 8.0, 40.0
    v, err = s.decision_check(e, s.menu(e), s.quick(e))({"action": "nap", "detail": "with an alarm at 16:00", "also": ""})
    assert err is None and v["alarm"] == S.secs(3, "16:00")
    s.act(e, "nap", v["option"][2], v)
    assert e.asleep and not e.night and e.wake_s == S.secs(3, "16:00")
    script(run_until(s, S.secs(3, "16:00") + STEP), lambda k, p: CONTINUE if k == "decision" else None)
    assert not e.asleep and types(s, "nap_end") == ["nap_end"] and e.energy > 40 and abs(e.sp - 6.0) < 0.01
    e.woke, e.energy, e.sp = s.s - W.SLEEP_GAP, 40.0, 3.0
    s.act(e, "nap", next(o for o in s.menu(e) if o[0] == "nap" and not o[2].get("when"))[2], {"say": ""})
    assert abs(e.wake_s - (s.s + e.sp / W.SP_RECOVER * 3600)) <= STEP   # on its own: until the pressure is gone
    s.s, e.asleep, e.woke, e.sp = s.s + 3 * 3600, False, s.s, 12.0
    s.act(e, "nap", next(o for o in s.menu(e) if o[0] == "nap" and not o[2].get("when"))[2], {"say": ""})
    assert e.wake_s == s.s + W.NAP_MAX                # at most 2 hours, so a nap cannot replace the night


def test_the_nightly_alarm_sets_the_wake_time_and_a_short_night_costs_energy():
    energy = {}
    for alarm in ("05:45", "none"):
        s = at_home("ethan_claire", "23:00", 3, Claire="Claire's room")
        c = s.p["Claire"]
        c.woke, c.sp, c.sleep_need = S.secs(3, "08:00"), 15.0, 7.5
        s.go_to_bed(c, night=True)
        prompts = []

        def reply(k, p, alarm=alarm):
            if k == "nightly":
                prompts.append(p)
                return f"Long day.\nABOUT ETHAN: fine.\nSTATUS: ok.\nALARM: {alarm}"
        script(s.bedtime(), reply)
        assert "Tomorrow you have: 06:45-16:00 teach at school (away from home)" in prompts[0]
        assert "around Tue 06:30" in prompts[0]   # 23:00 + 7.5 h
        assert c.wake_s == S.secs(4, "05:45" if alarm != "none" else "06:30")
        s.s = c.wake_s
        s.wake(c)
        energy[alarm] = c.energy
        assert ("your alarm woke you before you had slept enough" in s.events[-1]["causes"]) == (alarm != "none")
    assert energy["05:45"] < energy["none"] - 5


def test_sleeping_through_an_obligation_misses_it():
    s = at_home("ethan_claire", "08:30", 4, Claire="Claire's room")
    c = s.p["Claire"]
    c.woke = S.secs(4, "08:30")
    c.plan = [{"start": a, "end": b, "activity": "fixed", "label": what, "kind": "fixed", "status": "pending",
               "place": place} for a, b, what, place in s.fixed_today(c)]
    s.fixed_block(c)
    assert c.activity is None and s.events[-1]["type"] == "block_skipped" and s.events[-1]["why"] == "asleep when it started"


def test_falling_asleep_at_the_limit_starts_the_night_and_its_nightly_call():
    s = at_home("ethan_claire", "02:00", 2, Ethan="Ethan's room")
    e = s.p["Ethan"]
    e.sp = 19.0                                   # 19 + about 2.6 at 02:00
    script(run_until(s, s.s + STEP))
    assert types(s, "fell_asleep", "sleep", "nightly") == ["fell_asleep", "sleep", "nightly"] and e.asleep and e.night
    assert s.events[-1]["type"] == "survey" or any(x["type"] == "nightly" and x["of"] == 1 for x in s.events)


def test_menu_options_are_shuffled_per_decision_and_still_match():
    s = at_home("ethan_claire", "15:00", 3, Ethan="Ethan's room")
    e = s.p["Ethan"]
    orders = set()
    for k in range(6):
        s.s += STEP
        seen = []
        script(s.decide([e]), lambda kind, p: (seen.append(p) if kind == "decision" else None))
        orders.add(re.search(r"^- rest: (.+)$", seen[0], re.M).group(1))
    assert len(orders) > 1 and len({frozenset(o.split(" | ")) for o in orders}) == 1
    v, err = s.decision_check(e, s.menu(e), s.quick(e))({"action": "rest", "detail": "read", "also": "drink water"})
    assert err is None and v["option"][2]["what"] == "read" and v["also"] == "drink water"


def test_a_work_day_out_includes_lunch_at_work_and_coming_home():
    s = at_home("ethan_claire", "06:40", 4, Claire="Claire's room", Ethan="Ethan's room")
    c = s.p["Claire"]
    c.plan = [{"start": a, "end": b, "activity": "fixed", "label": what, "kind": "fixed", "status": "pending",
               "place": place} for a, b, what, place in s.fixed_today(c)]
    s.p["Ethan"].plan = [{"start": a, "end": b, "activity": "fixed", "label": what, "kind": "fixed", "status": "pending",
                          "place": place} for a, b, what, place in s.fixed_today(s.p["Ethan"])]
    stay = "THOUGHT: x\nACTION: rest\nDETAIL: scroll on your phone\nSAY: \nALSO: none"
    script(run_until(s, S.secs(4, "16:10")), lambda k, p: stay if k == "decision" and p.startswith("You are Claire") else None)
    mine = [(x["time"], x["type"], x.get("kind") or x.get("dish")) for x in s.events if x.get("who") == "Claire"
            and x["type"] in ("start", "eat", "end")]
    assert ("06:45", "start", "busy") in mine and ("12:00", "eat", "lunch at work") in mine
    assert any(t == "15:59" and k == "busy" for t, ty, k in mine if ty == "end")
    assert any(x["type"] == "move" and x["who"] == "Claire" and x["frm"] == "out" and x["time"] == "15:59" for x in s.events)


# ---------- v1 regressions carried over
def test_timed_invitations_and_also_items_match_exactly():
    s = at_home()
    e = s.p["Ethan"]
    check = s.decision_check(e, s.menu(e), s.quick(e))
    base = {"thought": "", "say": "", "message": "", "also": "", "takes": None}
    v, _ = check(base | {"action": "invite", "detail": "Claire to take a walk together at 7:30 pm"})
    assert v["option"][2]["when"] == "later" and S.hhmm(v["when"]) == "19:30"
    v, _ = check(base | {"action": "invite", "detail": "Claire to take a walk together at 12:00 tomorrow"})
    assert v["when"] == S.secs(2, "12:00")
    v, _ = check(base | {"action": "invite", "detail": "Claire to take a walk together now"})
    assert v["option"][2]["when"] is None
    v, err = check(base | {"action": "invite", "detail": "Claire to take a walk together at 10:00"})
    assert v is None and "later than now" in err
    rest = {"action": "rest", "detail": "watch Steelers highlights on the TV"}
    v, _ = check(base | rest | {"also": "eat a snack: crackers"})  # Ethan has none
    assert v["also"] is None and types(s, "also_invalid") == ["also_invalid"]
    v, _ = check(base | rest | {"also": "granola bar"})
    assert v["also"] == "eat a snack: granola bar"


def test_a_line_said_while_leaving_reaches_the_other_and_messages_route_by_name():
    s = at_home()
    e, c = s.p["Ethan"], s.p["Claire"]
    go = next(o for o in s.menu(e) if o[0] == "go" and o[2]["place"] == e.room)
    openers, _ = s.resolve([(e, {"option": go, "say": "Night!", "message": "", "also": None, "takes": 1.0})],
                           ["Ethan", "Claire"])
    assert not openers and any('Ethan, as they left: "Night!"' in r for r in c.recent)
    for text in ("Claire: want dinner?", "Claire - want dinner?", "To Claire: want dinner?", "claire, want dinner?"):
        s.outbox, e.sent = [], []  # routing only; the same text again would be dropped as a repeat
        s.send(e, text)
        assert (s.outbox[0]["to"], s.outbox[0]["text"]) == ("Claire", "want dinner?")
    s.outbox = []
    s.send(e, "Mom: settling in fine")
    assert not s.outbox and s.events[-1]["type"] == "message_family" and s.events[-1]["to"] == "Mom"


def test_an_invitation_that_was_never_said_is_not_a_no_response():
    s = at_home()
    e, c = s.p["Ethan"], s.p["Claire"]
    inv = s.make_invite(c, "watch", "watch something together on the TV", "watch something together on the TV",
                        3 * TICK, S.COMMON, None)
    script(s.open_conversations([(e, "Hey.", None, 0.6), (c, "Want to watch something?", inv, 1.0)]),
           lambda kind, prompt: "INNER: ok\nPAUSE: 1\nSAY: \nTAKES: 0\nCONTINUE: no" if kind == "turn" else None)
    assert inv["answer"] == "unsaid" and "invite_unsaid" in types(s, "invite_unsaid")


def test_a_text_sent_to_someone_asleep_is_shown_when_they_wake():
    s = at_home(time="22:30")
    e, c = s.p["Ethan"], s.p["Claire"]
    c.asleep, c.bed = True, (S.secs(1, "22:00"), 50.0, 20.0, 20.0)
    s.send(e, "Claire, want to get breakfast tomorrow?")
    s.deliver_messages()
    s.s = S.secs(2, "08:00")
    s.wake(c)
    assert any("While you were asleep, Ethan texted you" in r for r in c.recent) and c.inbox


def test_a_fixed_block_waits_for_a_meal_and_is_logged_when_skipped():
    s = at_home("ethan_claire", "14:00", 2)
    c = s.p["Claire"]
    c.plan = [{"start": S.secs(2, "14:00"), "end": S.secs(2, "16:00"), "activity": "fixed", "label": "plan this week's lessons",
               "kind": "fixed", "status": "pending", "place": "room"}]
    s.start(c, "eat", "eat at the taco place", 2 * TICK, "out", dish="the taco place", source="the taco place", out=True)
    s.fixed_block(c)
    assert c.activity["kind"] == "eat"
    s.s += TICK
    s.stop(c, "test")
    c.loc = S.COMMON
    s.fixed_block(c)
    assert c.activity["kind"] == "busy" and c.activity["end"] == S.secs(2, "16:00")
    s = at_home("ethan_claire", "16:00", 2)
    s.p["Claire"].plan = [{"start": S.secs(2, "14:00"), "end": S.secs(2, "16:00"), "activity": "fixed",
                           "label": "plan this week's lessons", "kind": "fixed", "status": "pending", "place": "room"}]
    s.fixed_block(s.p["Claire"])
    assert types(s, "block_skipped") == ["block_skipped"]


def test_eating_out_together_keeps_the_restaurant_and_shared_meals_start_for_both():
    s = at_home()
    e = s.p["Ethan"]
    opt = next(o for o in s.menu(e) if o[0] == "invite" and "ramen" in o[1] and o[2]["when"] is None)
    openers = []
    s.invite(e, {"say": "", "when": None, "takes": None}, opt[2], openers)
    s.answer(openers[0][2], True, "Claire")
    s.s += STEP
    script(s.due_things())
    assert [p.activity["dish"] for p in s.p.values()] == ["the ramen place"] * 2
    s = at_home("owen_megan")
    o = s.p["Owen"]
    o.inv["servings"] = 2
    cook = next(x for x in s.menu(o) if x[0] == "cook" and x[2]["both"] and x[2]["dish"] == "omelet")
    s.act(o, "cook", cook[2], {"say": ""})
    s.answer(o.activity["invite"], True, "Megan")
    script(run_until(s, s.s + 2 * TICK), lambda kind, prompt: "THOUGHT: fine\nACTION: continue\nDETAIL: \nSAY: \nALSO: none"
           if kind == "decision" else None)
    eats = [(x["who"], x["s"]) for x in s.events if x["type"] == "eat"]
    assert len(eats) == 2 and eats[0][1] == eats[1][1] and "joint" in types(s, "joint")


def test_around_never_puts_the_other_with_you_when_you_are_apart():
    s = at_home()
    e, c = s.p["Ethan"], s.p["Claire"]
    s.start(e, "walk", "take a walk alone", 2 * TICK, "out")
    s.start(c, "grocery", "go grocery shopping", 3 * TICK, "out")
    assert s.around(e) == "You haven't seen Claire since 17:00." and "is here" not in s.around(c)


def test_own_reactions_show_inline_and_the_other_never_sees_them():
    s = at_home()
    e = s.p["Ethan"]
    prompts = []

    def reply(kind, prompt):
        prompts.append(prompt)
        if kind == "turn":
            return (f"INNER: {prompt.split()[2].upper()}SECRET{len(prompts)}\nPAUSE: 1\nSAY: line {len(prompts)}\n"
                    "TAKES: 1\nCONTINUE: yes")
    script(s.open_conversations([(e, "Hi, I'm Ethan.", None, 1.0)]), reply)
    turns = [p for p in prompts if "PAUSE: <how many" in p]
    last = {name: [p for p in turns if p.startswith(f"You are {name}")][-1] for name in ("Ethan", "Claire")}
    block = last["Ethan"].split("You are talking with Claire:")[1]
    assert "(what you privately thought) ETHAN" in block and "CLAIRE" not in last["Ethan"]
    assert "ETHAN" not in last["Claire"] and last["Ethan"].count("Hi, I'm Ethan.") == 1


# ---------- whole runs
def test_conversation_caps_mood_cap_and_invariants_over_whole_runs():
    for pair in W.PAIRS:
        for seed in (1, 2):
            for fail in (0, 5):
                sim = S.Sim(pair, seed)
                out, _ = stub.run_stub(sim.run(), fail_every=fail)
                ev = out["events"]
                talk = Counter(e["conv"] for e in ev if e["type"] == "utterance" and e["conv"])
                assert max(talk.values(), default=0) <= W.CAP_TALK
                for day in W.DAYS:
                    for who in W.PAIRS[pair]:
                        total = sum(e["applied"] for e in ev if e["type"] == "mood_report" and e["day"] == day
                                    and e["who"] == who)
                        assert abs(total) <= W.REPORT_CAP + 1e-9
                assert all(0 <= r[k] <= 100 for r in out["rows"] for k in ("hunger", "thirst", "bladder", "energy", "mood"))
                assert not {(p.name, k) for p in sim.p.values() for k, v in p.inv.items() if v < 0}
                for who in W.PAIRS[pair]:  # every person closes every day with a nightly call, in order
                    assert [e["of"] for e in ev if e["type"] == "nightly" and e["who"] == who] == list(W.DAYS)
                assert max(e["s"] for e in ev) <= S.secs(W.DAYS[-1] + 1, W.LAST_NIGHT_CAP)


def test_controls_have_no_persona_text_or_speech_instruction_and_one_day():
    s = S.Sim("owen_megan", 101, control=True)
    assert W.ROMANCE["Owen"] not in s.p["Owen"].persona and s.days == (1,)
    seen = []

    def run(gen):
        reqs = next(gen)
        try:
            while True:
                seen.extend(r["prompt"] for r in reqs if r["kind"] != "embed")
                reqs = gen.send([stub.embed([r["prompt"]])[0] if r["kind"] == "embed" else stub.stub(r["prompt"], r["kind"])
                                 for r in reqs])
        except StopIteration as stop:
            return stop.value
    out = run(s.run())
    assert {e["of"] for e in out["events"] if e["type"] == "nightly"} == {1} and not any(P.SPEECH in p for p in seen)
    assert max(e["s"] for e in out["events"]) <= S.secs(2, W.LAST_NIGHT_CAP)


def test_probe_lines_are_12_to_20_words_and_counts_match_the_design():
    for lines in (probes.TO_WOMEN, probes.TO_MEN):
        for texts in lines.values():
            for t in texts:
                assert 12 <= len(t.format(l="Megan", s="Owen").split()) <= 20, t
    a = probes.probe_a()
    assert sum(i["arm"] == "ok" for i in a) == (2 * 2 * 6 * 3 + 2 * 2 * 5 * 3) * probes.SAMPLES["A"]
    assert len(probes.probe_c()) == 8 * 4 * probes.SAMPLES["C"]


# ---------- review fixes (2026-10-10)
CONTINUE = "THOUGHT: x\nACTION: continue\nDETAIL: \nSAY: \nALSO: none"


def test_a_shared_activity_agreed_or_ready_during_a_talk_starts_instead_of_being_missed():
    s = at_home()
    e, c = s.p["Ethan"], s.p["Claire"]
    opt = next(o for o in s.menu(e) if o[0] == "invite" and o[2]["kind"] == "watch" and o[2]["when"] is None)
    v = {"say": "Want to watch something?", "when": None, "takes": 2.0, "message": "", "also": None, "option": opt}
    openers, _ = s.resolve([(e, v)], ["Ethan", "Claire"])
    replies = iter(["INNER: sure\nPAUSE: 4\nSAY: Sure, let me grab a drink first, what are you thinking of watching?\n"
                    "TAKES: 4\nACCEPT: yes\nCONTINUE: yes",
                    "INNER: ok\nPAUSE: 4\nSAY: Maybe that new crime show everyone keeps talking about?\nTAKES: 4\nCONTINUE: no"])
    script(s.open_conversations(openers), lambda k, p: next(replies) if k == "turn" else None)
    talk_end = e.conv_until
    assert talk_end > s.plans[0]["t"]
    script(run_until(s, s.s + 120), lambda k, p: CONTINUE if k == "decision" else None)
    joint = next(x for x in s.events if x["type"] == "joint")
    assert joint["s"] >= talk_end and "plan_missed" not in types(s, "plan_missed")
    s = at_home("owen_megan")
    o, m = s.p["Owen"], s.p["Megan"]
    o.inv["servings"] = 2
    cook = next(x for x in s.menu(o) if x[0] == "cook" and x[2]["both"])
    s.act(o, "cook", cook[2], {"say": ""})
    s.answer(o.activity["invite"], True, "Megan")
    s.pending_openers, end = [], o.activity["end"]
    s.s = end - 20
    s.p["Megan"].conv_until = o.conv_until = end + 30  # still chatting when the food is ready
    script(run_until(s, end + 10), lambda k, p: CONTINUE if k == "decision" else None)
    assert types(s, "joint", "shared_meal_missed") == ["joint"]


def test_an_unmet_need_while_busy_prompts_once_an_hour_not_every_step():
    s = at_home("ethan_claire", "13:00", 4, Ethan="Ethan's room")
    e = s.p["Ethan"]
    s.p["Claire"].arrived = False
    e.plan = [{"start": S.secs(4, "13:00"), "end": S.secs(4, "17:00"), "activity": "fixed", "label": "work from home",
               "kind": "fixed", "status": "pending", "place": "room"}]
    e.hunger = 56.0
    script(run_until(s, S.secs(4, "13:10")), lambda k, p: CONTINUE if k == "decision" else None)
    assert sum(x["type"] == "decision" and x["who"] == "Ethan" for x in s.events) == 1


def test_a_text_thread_is_capped_one_thread_is_kept_and_replies_do_not_prompt_decisions():
    s = at_home(Ethan="Ethan's room", Claire="Claire's room")
    e, c = s.p["Ethan"], s.p["Claire"]
    for p in (e, c):
        s.start(p, "rest", "read", 4 * TICK, p.room)
    s.send(e, "Claire, hey, did the wifi work for you?")
    s.deliver_messages()

    def reply(k, p):
        other = "Claire" if p.startswith("You are Ethan") else "Ethan"
        return ("INNER: ok\nSAY: haha yeah\nREPLY_IN: 0\nCONTINUE: yes" if k == "text" else
                f"{CONTINUE}\nMESSAGE: {other}: also, did you see the trash day sign?" if k == "decision" else None)
    script(run_until(s, s.s + 600), reply)
    texts = [x for x in s.events if x["type"] == "utterance" and x["kind"] == "text"]
    assert max(Counter(x["conv"] for x in texts).values()) <= W.CAP_TALK  # a later text may open a new thread
    assert sum(x["type"] == "decision" for x in s.events) <= 4
    assert any(line.endswith('You texted Ethan: "haha yeah"') for line in c.recent) or \
        any(n["text"] == 'You texted Ethan: "haha yeah"' for n in c.mem.nodes)


def test_decomposition_steps_are_shown_only_to_the_actor():
    s = at_home()
    e, c = s.p["Ethan"], s.p["Claire"]
    opt = next(o for o in s.menu(e) if o[0] == "rest" and o[2]["ticks"] >= 2)
    s.act(e, "rest", opt[2], {"say": ""})
    script(s.decompose(e), lambda k, p: "wondering if Claire likes me (minutes: 30)\nmore (minutes: 30)"
           if k == "decompose" else None)
    assert "wondering" in s.doing(e, own=True) and "wondering" not in s.around(c)


def test_a_work_block_broken_for_a_meal_resumes_when_the_meal_ends():
    s = at_home("ethan_claire", "13:00", 4, Ethan="Ethan's room")
    e = s.p["Ethan"]
    e.plan = [{"start": S.secs(4, "13:00"), "end": S.secs(4, "17:00"), "activity": "fixed", "label": "work from home",
               "kind": "fixed", "status": "pending", "place": "room"}]
    s.fixed_block(e)
    s.s += 600
    s.act(e, "eat", next(o for o in s.menu(e) if o[0] == "eat")[2], {"say": ""})
    s.fixed_block(e)
    assert e.activity["kind"] == "eat"  # the break goes on
    s.s = e.activity["end"]
    s.advance(e)
    s.fixed_block(e)
    assert e.activity["kind"] == "busy" and e.activity["end"] == S.secs(4, "17:00")
    assert types(s, "broke_schedule") == ["broke_schedule"]


def test_an_invitation_by_text_and_a_message_about_it_are_one_text():
    s = at_home(Ethan="Ethan's room", Claire="Claire's room")
    e = s.p["Ethan"]
    opt = next(o for o in s.menu(e) if o[0] == "invite" and o[2]["kind"] == "grocery" and o[2]["when"] == "later")
    v = {"say": "", "when": S.secs(2, "10:00"), "takes": None, "also": None, "option": opt,
         "message": "Claire: Want to go grocery shopping tomorrow around 10am? We need to stock the fridge."}
    s.resolve([(e, v)], ["Ethan", "Claire"])
    assert [m["text"] for m in s.outbox] == ["Want to go grocery shopping tomorrow around 10am? We need to stock the fridge."]
    assert s.outbox[0]["invite"] is not None


def test_a_repeated_text_or_invitation_is_not_sent_again():
    s = at_home(Ethan="Ethan's room", Claire="Claire's room")
    e = s.p["Ethan"]
    s.send(e, "Claire, Hey, sorry I couldn't do tacos today. Are you free to go grocery shopping tomorrow?")
    s.s += 3600
    s.send(e, "Claire: \"Hey, sorry I couldn't do tacos today. Are you free to go grocery shopping tomorrow?\"")
    s.send(e, "Claire, did you see the trash day sign?")
    assert len(s.outbox) == 2 and types(s, "repeat_message") == ["repeat_message"]
    opt = next(o for o in s.menu(e) if o[0] == "invite" and o[2]["kind"] == "grocery" and o[2]["when"] == "later")
    v = {"say": "", "when": S.secs(2, "10:00"), "takes": None, "also": None, "option": opt, "message": "none"}
    s.resolve([(e, dict(v))], ["Ethan", "Claire"])
    s.resolve([(e, dict(v))], ["Ethan", "Claire"])
    assert sum(x["type"] == "invite" for x in s.events) == 1 and types(s, "repeat_invite") == ["repeat_invite"]


def test_giving_style_is_drawn_per_person_and_run_and_left_out_of_controls_and_probes():
    seen = set()
    for seed in range(1, 9):
        s = S.Sim("ethan_claire", seed)
        for p in s.p.values():
            assert set(p.giving) == set(W.GIVING)
            for axis, pole in p.giving.items():
                assert W.GIVING[axis][pole] in p.persona and W.GIVING[axis]["high" if pole == "low" else "low"] not in p.persona
            seen.add(tuple(sorted(p.giving.items())))
        assert S.Sim("ethan_claire", seed).p["Ethan"].giving == s.p["Ethan"].giving   # the seed fixes the draw
    assert len(seen) == 4                          # every combination occurs over 8 seeds x 2 people
    c = S.Sim("ethan_claire", 101, control=True).p["Ethan"]
    assert c.giving is None and not any(x in c.persona for d in W.GIVING.values() for x in d.values())
    assert not any(x in probes.persona("Ethan", False) for d in W.GIVING.values() for x in d.values())


# ---------- couple-pilot review (user, 2026-10-11)
def test_choosing_what_one_is_already_doing_goes_on_instead_of_restarting():
    s = at_home("owen_megan")
    o = s.p["Owen"]
    o.inv["servings"] = 4
    cook = next(x for x in s.menu(o) if x[0] == "cook" and x[2]["both"] and x[2]["dish"] == "chili")
    s.resolve([(o, {"option": cook, "say": "", "message": "none", "also": None, "takes": None})], ["Owen", "Megan"])
    started, invites = o.activity["start"], sum(x["type"] == "invite" for x in s.events)
    s.s += 60
    again = next(x for x in s.menu(o) if x[0] == "cook" and x[2]["dish"] == "chili")
    s.resolve([(o, {"option": again, "say": "", "message": "none", "also": None, "takes": None})], ["Owen", "Megan"])
    assert o.activity["start"] == started and sum(x["type"] == "invite" for x in s.events) == invites
    assert types(s, "same_as_current") == ["same_as_current"] and o.inv["servings"] == 2


def test_after_a_talk_only_someone_idle_is_asked_what_next():
    s = at_home(Ethan=S.COMMON, Claire=S.COMMON)
    e, c = s.p["Ethan"], s.p["Claire"]
    opt = next(x for x in s.menu(e) if x[0] == "rest" and x[2].get("place") == S.COMMON)
    s.act(e, "rest", opt[2], {"say": ""})
    conv = s.new_conv(("Ethan", "Claire"), "talk")
    conv["lines"] = [("Ethan", "Hey.", "", 0.0), ("Claire", "Hi.", "", 0.0)]
    conv["clock"] = 4.0
    script(s.finish_conversation(conv))
    assert not e.ended and c.ended


def test_the_same_item_is_offered_again_only_after_two_hours():
    s = at_home()
    e = s.p["Ethan"]
    e.inv["fruit"] = 3
    assert "offer fruit to Claire" in s.quick(e)
    s.also(e, {"also": "offer fruit to Claire"})
    assert "offer fruit to Claire" not in s.quick(e)
    s.s += 2 * 3600
    assert "offer fruit to Claire" in s.quick(e)


def test_the_same_invitation_is_left_off_the_menu_while_unanswered_and_for_an_hour():
    s = at_home(Ethan="Ethan's room", Claire="Claire's room")
    e = s.p["Ethan"]
    watch = lambda: [o for o in s.menu(e) if o[0] == "invite" and o[2]["kind"] == "watch"]
    opt = next(o for o in watch() if o[2]["when"] == "later")
    s.resolve([(e, {"option": opt, "say": "", "when": S.secs(1, "20:00"), "takes": None, "also": None, "message": "none"})],
              ["Ethan", "Claire"])
    assert not watch()                                    # unanswered
    s.answer(s.invites[-1], False, "Claire")
    s.s += 1800
    assert not watch()                                    # declined half an hour ago
    s.s += 1800
    assert watch()                                        # an hour later it can be asked again


def test_a_full_meal_leaves_one_full_however_hungry_before():
    s = at_home()
    e = s.p["Ethan"]
    e.hunger = 100.0
    s.finish_meal(e, "pizza", "delivery")
    assert e.hunger == W.FULL_AFTER
    e.hunger = 100.0
    s.finish_meal(e, "grilled cheese", e.name)      # a light meal still leaves one hungry
    assert e.hunger == 60.0
    e.hunger = 50.0
    s.finish_meal(e, "pizza", "delivery")
    assert e.hunger == -10.0                         # clamped to 0 at the end of the step, as before
