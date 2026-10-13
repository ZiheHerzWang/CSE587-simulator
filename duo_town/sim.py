"""Two people in one apartment, run the way Generative Agents runs Smallville (duo town; DESIGN.md).

Time advances 10 game seconds per step. The program keeps the clock, the places, who perceives what (the same space
only; texts reach a phone anywhere), the body as feelings, and the measurements. Each character's model plans its day
as free-form schedule lines (place, what, type), decomposes long items, decides whether and how to react to what it
perceives (keep going, talk, or do something else now), talks, texts, rates the importance of its memories, reflects,
and sets its alarm. Nothing is forced: the type of an action only drives the feelings. Sim.run() is a generator for
driver.drive(): it yields lists of requests (model calls, and "embed" requests for memory vectors) and receives their
outputs in order.

Model outputs applied to state, each parsed and range-checked with raw and applied values logged: schedule lines
(times, place, type), PAUSE and TAKES (conversation clock), REPLY_IN (text delivery), ALARM, the closing MOOD report
(x3, capped per day) and memory IMPORTANCE.
"""
import difflib
import math
import random
import re

import memory as M
import prompts as P
import world as W
from run_pilot import persona as shell_text

COMMON, DAY, STEP, TICK = "common", 86400, W.STEP, W.TICK
F = STEP / TICK             # body rates are per 30-minute tick; each step applies this share
NEED_HOLDS = {"you are very hungry": lambda p: p.hunger >= 75, "you are very thirsty": lambda p: p.thirst >= 80,
              "you are exhausted": lambda p: p.energy <= 25, "you badly need the bathroom": lambda p: p.bladder >= 90}
MAX_TOKENS = {"react": 260, "turn": 200, "text": 230, "rating": 20, "closing": 170, "call_turn": 120,
              "call_closing": 100, "nightly": 260, "survey": 180, "plan": 700, "decompose": 260, "importance": 12,
              "focal": 120, "insight": 360, "compose": 160}
SHORT = ("bathroom", "drink", "snack")   # types that may last a minute or two


def hhmm(s):
    return f"{s % DAY // 3600:02d}:{s % 3600 // 60:02d}"


def secs(day, text):
    h, m = map(int, text.split(":"))
    return (day - 1) * DAY + h * 3600 + m * 60


def day_of(s):
    return s // DAY + 1


def dur(seconds):
    if seconds < 3600:
        return f"about {max(1, round(seconds / 60))} minutes"
    h = round(seconds / 1800) / 2
    return f"about {h:g} hour" + ("" if h == 1 else "s")


def band(v, cuts, top):
    return next((w for c, w in cuts if v < c), top)


def same_words(a, b):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", a.lower()).split()) == " ".join(re.sub(r"[^a-z0-9 ]", " ", b.lower()).split())


def sleep_quality(bed_s, wake_s, mood, hunger, thirst, coffee_late, wakeups, first_night, noise_draw, need=7.5):
    """C12 with a sleep-length term: -4 per hour under the person's sleep need. Noise is not modelled here."""
    late = 3 if W.BEDTIME <= hhmm(bed_s) or hhmm(bed_s) < W.NIGHT_TO else 0
    short = 4 * max(0.0, need - (wake_s - bed_s) / 3600)
    sq = (75 - late - 0.3 * max(0, 50 - mood) - 0.2 * max(0, hunger - 60) - 0.2 * max(0, thirst - 60)
          - 12 * coffee_late - 5 * wakeups - 10 * first_night - short + noise_draw)
    return min(100.0, max(0.0, sq))


def morning_mood(bed_mood, sq, busy_hours):
    """C11: yesterday's mood carries half over; an ordinary night (72) is neutral; busy days count."""
    return 50 + 0.5 * (bed_mood - 50) + 0.4 * (sq - 72) - min(6, busy_hours)


def persona_text(name, other, pair, scenario, giving):
    sc = W.SCENARIOS[scenario]
    parts = [shell_text({"shell": name, "story": None}) + " " + sc["schedule"][name] + " " + W.SLEEP_HABIT[name]]
    traits = " ".join(" ".join(W.PARAGRAPHS[W.DIM_OF[c]][c]["A"][:W.LEVEL]) for c in W.LETTERS[name])
    ways = "".join(f" {W.GIVING[axis][pole]}" for axis, pole in giving.items())
    romance = W.COUPLE_ROMANCE[name].format(o=other) if scenario == "couple" else W.ROMANCE[name]
    parts.append(f"How you tend to act: {traits}{ways} {romance}")
    parts.append("In your free time at home you usually: " + "; ".join(d for d, *_ in W.FREE_TIME[name]) + ".")
    parts.append("You know how to make: " + ", ".join(sorted(W.KNOWN_RECIPES[name])) + ".")
    home = ("a two-bedroom, two-bathroom apartment on the second floor of a converted house in Bloomfield, Pittsburgh. "
            "Each bedroom has its own bathroom; the kitchen and living room are one open space you share with")
    if scenario == "couple":
        hobby, place = W.SHARED[pair]
        parts.append(f"You live in {home} {other}; you moved in on September 5. You brought {W.ITEM[name]}.")
        parts.append("How the two of you got here: " + W.HISTORY.format(o=other, hobby=hobby, place=place) + " "
                     + W.TOGETHER.format(o=other, since=W.COUPLE_SINCE) + " " + W.INTIMACY[name])
    else:
        parts.append(f"You have just moved into {home} your new roommate, {other}. You brought {W.ITEM[name]}. "
                     f"You found {other} on a roommate-finder app.")
    return "\n\n".join(parts)


def where_key(text):
    """An outing's place for matching: lower case, no article or punctuation."""
    t = " ".join(re.sub(r"[^a-z0-9' ]", " ", text.lower()).split())
    return re.sub(r"^(?:the|a|an)\s+", "", t)


class Person:
    def __init__(self, name, other, pair, scenario, giving, woke):
        self.name, self.other, self.giving = name, other, giving
        self.persona = persona_text(name, other, pair, scenario, giving)
        self.room = f"{name}'s room"
        self.loc, self.arrived, self.asleep = "out:", False, False
        self.hunger = self.thirst = self.bladder = 0.0
        self.energy, self.mood, self.morning = 80.0, 50.0, 50.0
        self.fluid = {}             # step time -> fluid reaching the bladder then
        self.activity = None        # {what, type, place, start, end, item, steps}
        self.plan = []              # schedule items {start, end, place, what, type, status}
        self.last_ate = None        # (what, s)
        self.armed = {(var, cut): True for var, cut, _ in W.FEELING_LEVELS}
        self.news = False           # perceived something new since the last reaction prompt
        self.mem = M.Memory()
        self.recent = []            # what happened since this person was last prompted (shown, then cleared)
        self.perceived = []         # texts of perceived events, newest last (Smallville retention)
        self.status = None          # last night's STATUS line (the town's "currently")
        self.plan_needed, self.revise_due, self.reflect_due, self.decomp_due = False, None, False, None
        self.last_plan = -DAY
        self.causes, self.reported = [], 0.0   # today's (words, mood delta); today's applied closing-MOOD total
        self.coffee_late, self.ex_mood = False, 0.0
        self.bed, self.wake_s, self.wakeups = None, None, 0
        self.sp, self.night, self.alarm = 0.0, False, None   # sleep pressure (h); this sleep is the night's; alarm
        self.woke = woke            # end of the last sleep
        self.wday, self.day_s, self.last_night = 1, 0, 0   # the day being lived (from its morning), when it began
        self.seen = None            # (s, place words, doing) when this person last saw the other
        self.on_call_until = self.conv_until = -1
        self.unread, self.inbox, self.sent = [], [], []
        self.woke_night = False     # the last sleep that ended was a night's (going back to bed soon after continues it)
        self.compose_due = False    # an activity with the phone in hand just started


class Sim:
    def __init__(self, scenario, pair, seed):
        self.scenario, self.pair, self.seed = scenario, pair, seed
        self.S = W.SCENARIOS[scenario]
        self.speech = P.SPEECH[scenario]
        a, b = W.PAIRS[pair]
        giving = {n: {axis: "high" if self.rng("giving", n, axis).random() < 0.5 else "low" for axis in W.GIVING}
                  for n in (a, b)}
        woke = secs(1, self.S["woke"])
        self.p = {a: Person(a, b, pair, scenario, giving[a], woke), b: Person(b, a, pair, scenario, giving[b], woke)}
        for p in self.p.values():
            p.sleep_need = round(self.rng("sleep_need", p.name).uniform(*W.SLEEP_NEED), 2)
        self.days = self.S["days"]
        self.s = secs(1, self.S["start"])
        self.events, self.rows = [], []
        self.outbox, self.thread, self.done_calls, self.going_to_bed = [], None, set(), []
        self.last_talk = None       # when the two last finished talking (shown to both; round 2 drops the town's buffer)
        self.n_conv = self.n_utt = 0

    # ---------- small helpers
    @property
    def day(self):
        return day_of(self.s)

    def stamp(self, s):
        return hhmm(s) if day_of(s) == self.day else f"{self.S['day_short'][day_of(s)]} {hhmm(s)}"

    def rng(self, *key):
        return random.Random("|".join(map(str, (self.seed,) + key)))

    def log(self, etype, **kw):
        self.events.append({"day": self.day, "time": hhmm(self.s), "s": self.s, "type": etype, **kw})

    def other(self, p):
        return self.p[p.other]

    def home(self, p):
        return p.arrived and not p.loc.startswith("out:")

    def awake(self, p):
        return p.arrived and not p.asleep

    def talking(self, p):
        return self.s < p.conv_until

    def on_call(self, p):
        return self.s < p.on_call_until

    def free(self, p):
        return self.awake(p) and not self.talking(p) and not self.on_call(p)

    def together(self, a, b):
        return a.arrived and b.arrived and a.loc == b.loc and a.loc != "out:"   # "out:" is somewhere unnamed

    def can_talk(self, p, q):
        """Smallville lets_talk gates without its 800-step buffer (round 2, user): both awake, neither already talking,
        same place. When they last talked is shown instead, and the character decides."""
        return self.together(p, q) and self.free(p) and self.free(q)

    def sleepiness(self, p):
        """Felt sleepiness: sleep pressure plus the daily rhythm (sleepiest around CIRC_PEAK)."""
        h = self.s % DAY / 3600
        return p.sp + W.CIRC_AMP * math.cos(2 * math.pi * (h - W.CIRC_PEAK) / 24)

    def night_time(self):
        t = hhmm(self.s)
        return t >= W.NIGHT_FROM or t < W.NIGHT_TO

    def where(self, viewer, place):
        if place == COMMON:
            return "the kitchen/living room"
        if place == viewer.room:
            return "your room"
        if place.startswith("out:"):
            return f"out ({place[4:]})" if place[4:] else "out"
        return place

    def doing(self, p, viewer=None):
        """What p is doing, as p sees it (with the current step of a decomposed item) or as viewer sees it. The steps
        are p's own words about its own activity, so only p sees them (duo v2)."""
        if p.asleep:
            return "asleep"
        if self.talking(p):
            return "talking with " + ("you" if viewer and viewer.name == p.other else p.other)
        if self.on_call(p):
            return "on the phone"
        a = p.activity
        if not a:
            return "not doing anything in particular"
        if viewer is not None:
            return re.sub(r"\b(?:your|my)\b", "their", a["what"], flags=re.I)
        step = next((t for t, end in a.get("steps", ()) if self.s < end), None)
        return f"{a['what']} ({step})" if step else a["what"]

    def note(self, p, text, recent=True, kind="obs"):
        """A memory of something p perceived or did; recent ones are also shown as 'What just happened'."""
        p.mem.add(kind, text, self.s)
        if recent:
            p.recent.append(f"{hhmm(self.s)} {text}")

    def perceive(self, p, text, retain=True):
        """An event p perceives in its own space (or a feeling): remembered once, and p may react to it. An event
        already among p's newest RETENTION perceived events is not perceived again (Smallville)."""
        if not self.awake(p) or retain and text in p.perceived[-W.RETENTION:]:
            return
        if retain:
            p.perceived.append(text)
        self.note(p, text)
        p.news = True

    # ---------- what a character perceives and feels
    def body(self, p):
        words = [band(p.hunger, [(30, "not hungry"), (55, "a little hungry"), (75, "hungry")], "very hungry"),
                 band(p.thirst, [(30, "not thirsty"), (60, "a bit thirsty"), (80, "thirsty")], "very thirsty"),
                 band(-p.energy, [(-70, "energetic"), (-45, "fine energy-wise"), (-25, "tired")], "exhausted")]
        sleepy = next((w for cut, w in reversed(W.SLEEPY) if self.sleepiness(p) >= cut), None)
        if sleepy:
            words.append(sleepy)
        line = "How you feel: " + ", ".join(words)
        if p.bladder >= 70:
            line += "; " + ("you urgently need to use the bathroom" if p.bladder >= 90 else "you need to use the bathroom")
        mood = band(-p.mood, [(-70, "in a great mood"), (-58, "in a good mood"), (-42, "in an okay mood"),
                              (-30, "a bit down")], "in a bad mood")
        sign = -1 if p.mood < 42 else 1 if p.mood >= 58 else 0
        merged = {}
        for cause, d in p.causes:
            if cause not in NEED_HOLDS or NEED_HOLDS[cause](p):
                merged[cause] = merged.get(cause, 0) + d
        why = sorted((c for c in merged.items() if c[1] * sign > 0), key=lambda c: -abs(c[1]))[:2]
        line += f". You are {mood}" + (f" ({'; '.join(w for w, _ in why)})" if why else "") + "."
        if p.last_ate:
            what, s0 = p.last_ate
            line += f" You last ate at {self.stamp(s0)} ({what}; {'just now' if self.s - s0 < 300 else dur(self.s - s0) + ' ago'})."
        return line

    def around(self, p):
        q = self.other(p)
        last = ""
        if self.last_talk is not None and self.last_talk <= self.s:
            ago = "just now" if self.s - self.last_talk < 120 else dur(self.s - self.last_talk) + " ago"
            last = f" You last talked with {q.name} at {self.stamp(self.last_talk)} ({ago})."
        if self.together(p, q):
            return f"{q.name} is here, {self.doing(q, p)}.{last}"
        if not q.arrived:
            return f"{q.name} hasn't arrived yet."
        if p.seen is None:
            return f"You haven't met {q.name} yet."
        s0, place, what = p.seen
        return f"You last saw {q.name} at {self.stamp(s0)} in {place}, {what}.{last}"

    def plan_line(self, p):
        items = [x for x in p.plan if x["end"] > self.s and x["status"] in ("pending", "started")]
        if not items:
            return "Your plan: nothing planned for now."
        show = lambda x: f"{self.stamp(x['start'])}-{hhmm(x['end'])} {x['what']} ({self.where(p, x['place'])})"
        now = [x for x in items if x["start"] <= self.s]
        nxt = [x for x in items if x["start"] > self.s][:2]
        return ("Your plan: " + (f"now {show(now[0])}" if now else "") + ("; " if now and nxt else "")
                + (("next " + ", then ".join(show(x) for x in nxt)) if nxt else "") + ".")

    def situation(self, p):
        place = "out" + (f" ({p.loc[4:]})" if p.loc[4:] else "") if p.loc.startswith("out:") else "in " + self.where(p, p.loc)
        lines = [self.body(p), f"It is {self.S['day_name'][self.day]}, {hhmm(self.s)}. You are {place}. {self.around(p)}"]
        a = p.activity
        if a:
            left = a["end"] - self.s
            lines.append(f"Right now you are {self.doing(p)}" + (f" ({dur(left)} left)" if left > 0 else "") + ".")
        lines.append(self.plan_line(p))
        return "\n".join(lines)

    def ctx(self, p, memories, recent=True):
        return {"persona": p.persona, "status": p.status, "situation": self.situation(p), "memories": memories,
                "recent": p.recent[-10:] if recent else []}

    # ---------- model calls with one re-ask (C29), memory preparation and retrieval
    def ask(self, reqs, extra=()):
        """reqs: dicts with who, kind, prompt, fallback and an optional check (parsed -> (value, error)).
        extra: raw requests (embeddings) sent in the same batch; their outputs are returned unchanged.
        After a second failure, fields that did not parse take their fallback; a rejected reply takes all of it."""
        if not reqs and not extra:  # an empty request list would read as a finished run to driver.drive()
            return [], []

        def attempt(r, text):
            val, missing = P.parse(r["kind"], text)
            if missing:
                return val, missing, "missing or invalid: " + ", ".join(missing)
            if r.get("check"):
                checked, err = r["check"](val)
                return (val if err else checked), [], err
            return val, [], None
        outs = yield [{"kind": r["kind"], "prompt": r["prompt"], "max_new_tokens": MAX_TOKENS[r["kind"]]}
                      for r in reqs] + list(extra)
        results, again = [], []
        for i, (r, text) in enumerate(zip(reqs, outs)):
            val, _, err = attempt(r, text)
            results.append(val)
            if err:
                again.append((i, err))
        if again:
            outs2 = yield [{"kind": reqs[i]["kind"], "max_new_tokens": MAX_TOKENS[reqs[i]["kind"]],
                            "prompt": f"{reqs[i]['prompt']}\n\nYour last reply could not be used ({err}). "
                                      "Reply again, exactly in the format above."} for i, err in again]
            for (i, _), text in zip(again, outs2):
                r = reqs[i]
                val, missing, err = attempt(r, text)
                if err:
                    self.log("parse_fail", who=r["who"], kind=r["kind"], error=err)
                    if missing and all(m.lower() in r["fallback"] for m in missing):
                        val = val | {m.lower(): r["fallback"][m.lower()] for m in missing}
                        if r.get("check"):
                            checked, cerr = r["check"](val)
                            val = dict(r["fallback"]) if cerr else checked
                    else:
                        val = dict(r["fallback"])
                results[i] = val
        return results, outs[len(reqs):]

    def prepare(self, queries=()):
        """Score and embed every new memory node (both characters), and embed the queries, in one batch."""
        imp = [(p, n) for p in self.p.values() for n in p.mem.unscored()]
        emb = [n for p in self.p.values() for n in p.mem.unembedded()]
        reqs = [{"who": p.name, "kind": "importance", "prompt": P.importance(p.persona, n["text"], n["kind"]),
                 "fallback": {"score": 3}} for p, n in imp]
        extra = [{"kind": "embed", "prompt": t, "max_new_tokens": 0} for t in [n["text"] for n in emb] + list(queries)]
        vals, vecs = yield from self.ask(reqs, extra)
        for (p, n), v in zip(imp, vals):
            n["importance"] = v["score"]
            p.mem.count(n)
            self.log("importance", who=p.name, node=n["id"], kind=n["kind"], score=v["score"])
        for n, v in zip(emb, vecs):
            n["vec"] = v
        for p in self.p.values():
            if p.mem.since_reflection >= W.REFLECT_AT:
                p.reflect_due = True
        return vecs[len(emb):]

    def recall(self, wants, touch=True, k=W.RETRIEVE_K, recent=W.RETRIEVE_RECENT):
        """wants: [(person, query)] -> per person, the retrieved memories as time-stamped lines."""
        vecs = yield from self.prepare([q for _, q in wants])
        out = []
        for (p, q), v in zip(wants, vecs):
            nodes = p.mem.retrieve(v, self.s, k, recent, W.RETRIEVE_MAX_REFL if k == W.RETRIEVE_K else k, touch=touch)
            out.append([f"{self.stamp(n['s'])} {clip(n['text'])}" for n in nodes])
        return out

    def query(self, p):
        """What a reaction retrieves on: the latest things that happened, the current activity, the body."""
        return " ".join(p.recent[-3:] + [self.doing(p), self.body(p)])

    # ---------- the body as feelings (they never force an action)
    def schedule_fluid(self, p, amount):  # half 1 h later, half 1.5 h later (C08)
        for dt in W.FLUID_DELAYS:
            p.fluid[self.s + dt] = p.fluid.get(self.s + dt, 0) + amount / 2

    def mood_change(self, p, delta, cause):
        p.mood += delta
        if delta:
            p.causes.append((cause, delta))

    def tick_body(self, p):
        due = p.fluid.pop(self.s, 0)
        if p.asleep:
            p.sp = max(0.0, p.sp - W.SP_RECOVER * STEP / 3600)
            if not p.night:
                p.energy += W.ENERGY["nap"] * F
            p.hunger += W.HUNGER["asleep"] * F
            p.thirst += W.THIRST["asleep"] * F
            p.bladder += W.BLADDER["asleep"] * F + due
            if p.bladder >= 100:  # wakes, goes, sleeps on (counts against the night's sleep)
                p.bladder, p.wakeups = 0, p.wakeups + 1
                self.log("night_wakeup", who=p.name)
            self.clamp(p)
            return
        p.mood += (1 - (1 - W.MOOD_RELAX) ** F) * (p.morning - p.mood)
        p.sp += STEP / 3600
        kind = (p.activity or {}).get("type", "other")
        energy = W.ENERGY.get(kind, W.ENERGY["other"]) if not self.talking(p) else W.ENERGY["other"]
        p.hunger += W.HUNGER["awake"] * F
        p.thirst += W.THIRST["awake"] * F
        if kind == "exercise" and not self.talking(p):  # sweat: half the fluid due now reaches the bladder (C08)
            p.hunger += W.EXERCISE_EXTRA["hunger"] * F
            p.thirst += W.EXERCISE_EXTRA["thirst"] * F
            p.bladder += due / 2
            p.ex_mood = min(W.EXERCISE_MOOD_CAP, p.ex_mood + W.EXERCISE_MOOD * F)
        else:
            p.bladder += W.BLADDER["awake"] * F + due
        if p.hunger >= 75 or p.thirst >= 80:
            energy += W.ENERGY["needy"]
        p.energy += energy * F
        for cond, d, cause in ((p.hunger >= 75, -2, "you are very hungry"), (p.thirst >= 80, -2, "you are very thirsty"),
                               (p.energy <= 25, -2, "you are exhausted"), (p.bladder >= 90, -3, "you badly need the bathroom")):
            if cond:
                self.mood_change(p, d * F, cause)
        self.clamp(p)

    def clamp(self, p):
        for v in ("hunger", "thirst", "bladder", "energy", "mood"):
            setattr(p, v, min(100.0, max(0.0, getattr(p, v))))

    def feelings(self, p):
        """A feeling reaching a level is perceived once, like an event; it re-arms after easing (C19)."""
        for var, cut, text in W.FEELING_LEVELS:
            v = self.sleepiness(p) if var == "sleepiness" else getattr(p, var)
            worse = v <= cut if var == "energy" else v >= cut
            back = v >= cut + 10 if var == "energy" else v < cut - (3 if var == "sleepiness" else 10)
            if p.armed[(var, cut)] and worse:
                p.armed[(var, cut)] = False
                self.perceive(p, text, retain=False)
            elif not p.armed[(var, cut)] and back:
                p.armed[(var, cut)] = True

    def effects(self, p, a, frac):
        """What an action of a given type does to the body, in proportion to how much of it was done."""
        kind = a["type"]
        if kind in W.SATIETY:
            p.hunger -= W.SATIETY[kind] * frac
            if kind == "eat":
                if frac >= 0.9:  # a whole meal leaves one full, however hungry one was before it
                    p.hunger = min(p.hunger, W.FULL_AFTER)
                p.thirst += W.MEAL_THIRST * frac
                self.schedule_fluid(p, W.MEAL_FLUID * frac)
            if frac >= 0.5:
                p.last_ate = (a["what"], self.s)
        elif kind == "drink":
            p.thirst += W.DRINK["thirst"] * frac
            self.schedule_fluid(p, W.DRINK["fluid"] * frac)
            if "coffee" in a["what"].lower():
                p.energy += W.COFFEE_ENERGY * frac
                p.coffee_late = p.coffee_late or hhmm(self.s) >= W.COFFEE_LATE
        elif kind == "bathroom" and self.s - a["start"] >= 60:
            p.bladder = 0
        elif kind == "exercise" and p.ex_mood:
            self.mood_change(p, p.ex_mood, "the exercise")
            p.ex_mood = 0
        self.clamp(p)

    # ---------- places and activities
    def place_of(self, p, text):
        """A schedule line's place -> a location, or None. Each bedroom has its own bathroom."""
        t = text.lower().strip(" .")
        if t.startswith("out"):
            return "out:" + where_key(re.sub(r"^out\s*(?:[:\-–,(]|\bat\b|\bto\b)?\s*", "", t).rstrip(")"))
        if p.other.lower() in t:
            return self.other(p).room
        if any(w in t for w in ("kitchen", "living", "couch", "sofa", "common")):
            return COMMON
        if any(w in t for w in ("room", "bed", "bath", "desk", "home")):
            return p.room
        return None

    def move(self, p, place):
        old, q = p.loc, self.other(p)
        if old == place:
            return
        mine, theirs = set(place[4:].split()), set(q.loc[4:].split())
        if place.startswith("out:") and q.loc.startswith("out:") and mine and theirs and (mine <= theirs or theirs <= mine):
            place = q.loc  # the same outing, named two ways
        if self.together(p, q) and self.awake(p) and self.awake(q):
            p.seen = (self.s, self.where(p, old), self.doing(q, p))
            q.seen = (self.s, self.where(q, old), self.doing(p, q))
        p.loc = place
        self.log("move", who=p.name, frm=old, to=place)
        if not q.arrived:
            return
        if q.loc == old and old != "out:":
            dest = ("out" if place.startswith("out:") else "home" if old.startswith("out:") else
                    "to their room" if place == p.room else f"to {self.where(q, place)}")
            self.perceive(q, f"{p.name} went {dest}.")
        elif self.together(p, q):
            self.perceive(q, f"{p.name} came into {self.where(q, place)}." if not place.startswith("out:")
                          else f"{p.name} is here too.")
        if self.together(p, q):  # what one sees on coming in
            self.perceive(p, f"{q.name} is here, {self.doing(q, p)}.")

    def item(self, p, raw):
        """A raw schedule line -> an item with absolute times, or (None, error). Times are read as the next occurrence
        around now (an item may run past midnight); an item already over is an error."""
        place = self.place_of(p, raw["place"])
        if place is None:
            return None, f"place must be your room, {p.other}'s room, the kitchen/living room, or out: <where>"
        a, b = self.at(raw["start"]), self.at(raw["end"])
        if a is None or b is None:
            return None, "write times as HH:MM"
        shift = DAY if a < self.s - 6 * 3600 else -DAY if a > self.s + 12 * 3600 else 0  # around midnight
        a, b = a + shift, b + shift
        if b <= a:
            b += DAY
        kind = raw["type"]
        if kind not in W.TYPES:  # round 1: a third of meals had no type or 'other', so eating did not count
            return None, f"end the line with its type, one of: {P.TYPES}"
        if b - a > 14 * 3600 or b <= self.s:
            return None, "the times do not fit: write HH:MM-HH:MM from now on"
        return {"start": max(a, self.s), "end": b, "place": place, "what": raw["what"], "type": kind,
                "status": "pending"}, None

    def at(self, text):
        h, m = map(int, text.split(":"))
        return None if h > 24 or m > 59 else (self.day - 1) * DAY + h * 3600 + m * 60

    def start_item(self, p, x):
        x["status"] = "started"
        if x["type"] in ("sleep", "nap"):
            night = x["type"] == "sleep" and (self.night_time() or x["end"] - self.s >= 4 * 3600) \
                and not (p.woke_night and self.s - p.woke < 3 * 3600)  # back to bed soon after waking: same night
            self.go_to_bed(p, night, x["place"] if x["place"].endswith("'s room") else p.room,
                           None if night else x["end"])
            return
        self.move(p, x["place"])
        p.activity = {"what": x["what"], "type": x["type"], "place": x["place"], "start": self.s, "end": x["end"],
                      "item": x}
        self.log("start", who=p.name, what=x["what"], kind=x["type"], place=x["place"], end=self.stamp(x["end"]))
        self.note(p, f"You started {x['what']}.", recent=False)
        q = self.other(p)
        if self.together(p, q):
            self.perceive(q, f"{p.name} is {self.doing(p, q)}.")
        if W.DECOMPOSE_MIN <= x["end"] - self.s <= 3 * W.DECOMPOSE_MIN and self.home(p):
            p.decomp_due = p.activity
        p.compose_due = bool(re.search(r"\btext|\bmessag|\bphone\b", x["what"], re.I))

    def end_activity(self, p, why):
        """End p's activity, done or not; its effects on the body count in proportion to how much was done."""
        a, p.activity = p.activity, None
        if not a:
            return
        done = why == "done"
        frac = 1.0 if done else min(1.0, (self.s - a["start"]) / max(STEP, a["end"] - a["start"]))
        self.effects(p, a, frac)
        a["item"]["status"] = "done" if done else "interrupted"
        self.log("end", who=p.name, what=a["what"], kind=a["type"], done=done, why=why)

    def advance(self, p):
        a = p.activity
        if a and self.s + STEP >= a["end"]:
            self.end_activity(p, "done")

    def next_item(self, p):
        """When p is free with nothing to do: the schedule item for now starts; a short gap is skipped; a plan that
        has run out (or a long gap) is revised by the character."""
        for x in p.plan:
            if x["status"] == "pending" and x["end"] <= self.s:
                x["status"] = "missed"
                self.log("plan_item", who=p.name, what=x["what"], kept=False, why="time passed")
        x = next((x for x in p.plan if x["status"] == "pending" and x["start"] <= self.s + 900), None)
        if x:
            self.start_item(p, x)
        elif self.s - p.last_plan >= 600:  # a plan call that failed is not repeated every step
            p.revise_due = "Your plan has nothing for now."

    def fit(self, p, new):
        """Put new items into p's plan; pending items they overlap keep only the parts outside them."""
        out = []
        for x in p.plan:
            pieces = [x]
            if x["status"] == "pending":
                for y in new:
                    pieces = [z for piece in pieces for z in (
                        [piece] if piece["end"] <= y["start"] or y["end"] <= piece["start"] else
                        ([piece | {"end": y["start"]}] if piece["start"] < y["start"] else [])
                        + ([piece | {"start": y["end"]}] if y["end"] < piece["end"] else []))]
            out += [z for z in pieces if z["end"] - z["start"] >= 60]
        p.plan = sorted(out + new, key=lambda z: (z["start"], z["end"]))

    def interject(self, p, x, why):
        """Do x now (a reaction): the interrupted item resumes afterwards if it had time left."""
        a = p.activity
        rest = [a["item"] | {"start": x["end"], "status": "pending"}] if a and a["end"] > x["end"] + 60 else []
        if rest:
            rest[0]["end"] = a["end"]
        self.end_activity(p, why)
        self.fit(p, [x] + rest)
        self.log("change", who=p.name, what=x["what"], kind=x["type"], place=x["place"], end=self.stamp(x["end"]))
        self.start_item(p, x)

    def go_to_bed(self, p, night, place, alarm=None):
        """A night's sleep lasts the person's sleep need or until the alarm set in the nightly call; a nap ends
        when its schedule item does."""
        self.end_activity(p, "bed")
        self.move(p, place)
        p.asleep, p.night, p.alarm = True, night, alarm
        p.bed = (self.s, p.mood, p.hunger, p.thirst)
        p.wake_s = None if night else alarm
        self.log("sleep", who=p.name, night=night, place=place, sleepiness=round(self.sleepiness(p), 1),
                 alarm=self.stamp(alarm) if alarm else None)
        q = self.other(p)
        if self.together(p, q):
            self.perceive(q, f"{p.name} went to sleep." if night else f"{p.name} lay down for a nap.")
        if night:
            self.going_to_bed.append(p)

    # ---------- plans (town: daily plan, schedule, decomposition, revision)
    def fixed_lines(self, p, day):
        return [f"{a}-{b} {what} ({'away from home' if place == 'out' else 'at home'})"
                for a, b, what, place in self.S["fixed"].get(day, {}).get(p.name, [])]

    def make_plan(self, p, why):
        """The day's schedule from now until bed (why None), or its revision (why: what changed). Lines that do not
        resolve are dropped; overlaps start when the earlier item ends; gaps are filled by the earlier item."""
        p.plan_needed, p.revise_due, p.last_plan = False, None, self.s
        (mems,) = yield from self.recall([(p, f"my plan for {self.S['day_name'][self.day]}. important recent events "
                                             "in my life.")])

        def check(v):
            if any(raw["type"] not in W.TYPES for raw in v["items"]):
                return None, f"end every line with its type, one of: {P.TYPES}"
            items = [x for x, _ in (self.item(p, raw) for raw in v["items"]) if x]
            return (v | {"resolved": items}, None) if items else (None, "write schedule lines in the format given")
        (v,), _ = yield from self.ask([{"who": p.name, "kind": "plan", "check": check,
                                        "fallback": {"today": "", "items": [], "resolved": []},
                                        "prompt": P.plan(self.ctx(p, mems, recent=why is not None), why,
                                                         self.fixed_lines(p, self.day), p.other, hhmm(self.s))}])
        items = sorted(v["resolved"], key=lambda x: x["start"])
        for x, y in zip(items, items[1:]):
            y["start"] = max(y["start"], x["end"])
        items = [x for x in items if x["end"] - x["start"] >= (60 if x["type"] in SHORT else 300)]
        for x, y in zip(items, items[1:]):
            x["end"] = y["start"]
        a = p.activity
        if not items:  # the call failed: the old plan stands
            self.log("plan", who=p.name, why=why, today="", items=None)
            return
        if a and items[0]["start"] > self.s:
            a["end"] = a["item"]["end"] = items[0]["start"]   # carries on until the plan's first item
        elif a and same_words(items[0]["what"], a["what"]):
            a["item"]["status"] = "replaced"
            a["end"], a["item"], items[0]["status"] = items[0]["end"], items[0], "started"   # still the plan
        elif a:
            self.end_activity(p, "revised")
        else:
            items[0]["start"] = self.s
        p.plan = [x for x in p.plan if x["status"] != "pending"] + items
        text = (f"Your plan for {self.S['day_name'][self.day]}" + (" (revised)" if why else "") + f": {v['today']} "
                + "; ".join(f"{hhmm(x['start'])}-{hhmm(x['end'])} {x['what']}" for x in items))
        p.mem.add("plan", text, self.s, importance=5)  # the town stores the day's plan with importance 5
        self.log("plan", who=p.name, why=why, today=v["today"],
                 items=[(hhmm(x["start"]), hhmm(x["end"]), x["place"], x["what"], x["type"]) for x in items])

    def decompose(self, p):
        """Town task decomposition: steps in 5-minute increments, shown to the actor as what it is doing."""
        a, p.decomp_due = p.decomp_due, None
        if p.activity is not a:
            return
        minutes = (a["end"] - self.s) // 60
        (v,), _ = yield from self.ask([{"who": p.name, "kind": "decompose", "fallback": {"steps": []},
                                        "prompt": P.decompose(self.ctx(p, [], recent=False), a["what"], hhmm(self.s),
                                                              hhmm(a["end"]), minutes)}])
        steps, t = [], self.s
        for text, m in v["steps"]:
            m = max(5, m - m % 5)
            if t + m * 60 > a["end"]:
                m = (a["end"] - t) // 60
            if m <= 0:
                break
            t += m * 60
            steps.append((text, t))
        if steps:
            steps[-1] = (steps[-1][0], a["end"])
        a["steps"] = steps
        self.log("decompose", who=p.name, what=a["what"], steps=[(x, hhmm(e)) for x, e in steps])

    # ---------- reactions (town: perceive, then decide whether and how to react)
    def react(self, ps):
        """One reaction prompt per person who perceived something new (same snapshot)."""
        mems = yield from self.recall([(p, self.query(p)) for p in ps])
        reqs = []
        for p, m in zip(ps, mems):
            can = self.can_talk(p, self.other(p))
            fam = self.S["family"].get(p.name, ("", "", "your family", ""))[2]
            reqs.append({"who": p.name, "kind": "react", "check": self.react_check(p, can), "can_talk": can,
                         "fallback": {"thought": "", "react": "continue", "say": "", "takes": None, "now": "",
                                      "message": "", "item": None},
                         "prompt": P.react(self.ctx(p, m), p.other, can, self.speech, [p.other, fam], hhmm(self.s))})
            p.news, p.recent = False, []
        results, _ = yield from self.ask(reqs)
        for r, p, v in zip(reqs, ps, results):
            if v["thought"]:
                self.note(p, f"(what you privately thought) {v['thought']}", recent=False, kind="thought")
            self.log("react", who=p.name, thought=v["thought"], react=v["react"], say=v["say"], now=v["now"],
                     message=v["message"], can_talk=r["can_talk"])
        return list(zip(ps, results))

    def react_check(self, p, can):
        def check(v):
            ok = ("continue", "talk", "change") if can else ("continue", "change")
            if v["react"] not in ok:
                return None, f"REACT must be {' or '.join(ok)}"
            if v["react"] == "talk" and not v["say"]:
                return None, "write your first words in SAY"
            v["item"] = None
            if v["react"] == "change":
                raw = P.schedule_line(v["now"])
                if raw is None:
                    return None, f"write NOW as one line: {P.LINE}"
                v["item"], err = self.item(p, raw)
                if err:
                    return None, err
            return v, None
        return check

    def resolve(self, choices, order):
        """Texts, then talk openers and changes, in the seeded order (C01). Returns the openers."""
        openers, by = [], {p.name: (p, v) for p, v in choices}
        for name in [n for n in order if n in by]:
            p, v = by[name]
            q = self.other(p)
            self.send(p, v["message"])
            if v["react"] == "talk":
                openers.append((p, v["say"], self.takes(p, v["say"], v["takes"])))
                continue
            if v["react"] != "change":
                continue
            was = self.together(p, q) and self.awake(q)
            if v["say"] and was:  # said on the way to something else; it opens no conversation
                self.log("utterance", who=p.name, to=q.name, conv=None, kind="aside", inner="", say=v["say"],
                         cont=False, takes=self.takes(p, v["say"], v["takes"]))
                self.note(p, f'You said to {q.name}: "{v["say"]}"', recent=False)
                self.perceive(q, f'{p.name} said: "{v["say"]}"')
            self.interject(p, v["item"], "changed")
        return openers

    def takes(self, p, say, raw):
        """Speaking time: the character's own estimate, kept within 0.5x-2x of the word-count time (170 wpm)."""
        base = max(0.6, len(say.split()) / W.SPEECH_WPS)
        lo, hi = W.TAKES_BOUNDS
        applied = base if raw is None else min(hi * base, max(lo * base, raw))
        self.log("takes", who=p.name, raw=raw, words=len(say.split()), applied=round(applied, 2))
        return applied

    # ---------- texts
    def roommate_text(self, p, message):
        """The text of a MESSAGE line addressed to the roommate ('<name>, <text>', or ':' or '-'), else None."""
        if not message or message.lower().strip(" .") in ("none", "no", "n/a"):
            return None
        m = re.match(rf"\s*(?:to\s+)?{re.escape(p.other)}\b\s*[,:\-–]?\s*(.+)", message, re.I | re.S)
        return m.group(1).strip().strip('"') if m else None

    def send(self, p, message):
        """MESSAGE line: '<name>, <text>' (or ':' or '-'). Texts to the roommate are answered in a text thread. A text
        that repeats one this person sent the roommate in the last 12 hours is not sent again (v1 s2)."""
        if not message or message.lower().strip(" .") in ("none", "no", "n/a"):
            return
        text = self.roommate_text(p, message)
        if text is not None:
            words = re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()
            if any(self.s - s0 < 12 * 3600 and difflib.SequenceMatcher(None, w0, words).ratio() >= 0.9
                   for s0, w0 in p.sent):
                self.log("repeat_message", who=p.name, text=text)
                return
            p.sent.append((self.s, words))
            conv = self.thread
            if conv:
                conv["lines"].append((p.name, text, "", 0))
                conv["count"] += 1
            self.outbox.append({"from": p.name, "to": p.other, "text": text, "conv": conv, "final": False, "at": self.s})
            self.note(p, f'You texted {p.other}: "{text}"', recent=False)
            return
        fam = re.match(r"\s*(?:to\s+)?([^,:\-–]+?)\s*[,:\-–]\s*(.+)", message, re.S)
        to, text = (fam.group(1).strip(), fam.group(2).strip()) if fam else ("your family", message.strip())
        self.log("message_family", who=p.name, to=to, text=text)
        self.note(p, f'You texted {to}: "{text}"', recent=False)

    def deliver_messages(self):
        """Texts whose send time has come. A text that starts or continues a thread is answered in it; a final text
        (its sender said CONTINUE: no) opens none, and its reader revises the rest of the day."""
        due, self.outbox = [m for m in self.outbox if m["at"] <= self.s], [m for m in self.outbox if m["at"] > self.s]
        for m in due:
            q = self.p[m["to"]]
            self.log("message", who=m["from"], to=m["to"], text=m["text"], final=m["final"], wait=m.get("wait"))
            if not self.awake(q):
                q.unread.append(m)
                continue
            self.note(q, f'{m["from"]} texted you: "{m["text"]}"')
            if m["final"]:
                q.revise_due = q.revise_due or f"You have been texting with {m['from']}."
                continue
            conv = m["conv"]
            if conv is None:
                conv = self.thread = self.new_conv((m["from"], m["to"]), "text")
                conv["lines"].append((m["from"], m["text"], "", 0))
            if conv not in q.inbox:
                q.inbox.append(conv)

    def new_conv(self, people, kind):
        self.n_conv += 1
        return {"id": f"c{self.n_conv}", "people": people, "kind": kind, "lines": [], "count": 0, "empty": 0,
                "clock": 0.0}

    def view(self, lines, p):
        """Conversation lines as p sees them: everyone's words; p's own private reactions; the other's pauses."""
        out = []
        for s, t, inner, pause in lines:
            note = "" if s == p.name else "after a long pause" if pause >= 10 else "after a pause" if pause >= 3 else ""
            out.append((s, t, inner if s == p.name else "", note))
        return out

    # ---------- conversations (generated as a whole, as in the town; the clock comes from the characters)
    def converse(self, conv, first):
        """Run turns until the conversation ends. Face to face, each turn adds the speaker's PAUSE and TAKES to the
        conversation's clock; a text turn sends its reply REPLY_IN minutes later and may change what the writer does."""
        speaker = first
        while True:
            listener = self.other(speaker)
            last = " ".join(t for _, t, _, _ in conv["lines"][-2:])
            (mems,) = yield from self.recall([(speaker, f"{listener.name} {last}")])
            mode = "text" if conv["kind"] == "text" else "turn"
            prompt = P.turn(self.ctx(speaker, mems), listener.name, self.view(conv["lines"], speaker),
                            "text" if mode == "text" else "face", self.speech, hhmm(self.s))

            def check(v, speaker=speaker):
                v["item"] = None
                raw = P.schedule_line(v["now"]) if mode == "text" and v["now"] else None
                if raw is None:
                    return v, None
                v["item"], err = self.item(speaker, raw)
                return (None, err) if err else (v, None)
            (v,), _ = yield from self.ask([{"who": speaker.name, "kind": mode, "prompt": prompt, "check": check,
                                            "fallback": {"inner": "", "say": "", "continue": False, "pause": None,
                                                         "takes": None, "reply_in": None, "now": "", "item": None}}])
            say = "" if v["say"].lower().strip(" .()") in ("", "nothing", "none", "says nothing") else v["say"]
            pause = 0.0 if mode != "turn" else min(W.PAUSE_MAX, max(0.0, v["pause"] if v["pause"] is not None else 0.3))
            takes = self.takes(speaker, say, v["takes"]) if say and mode != "text" else 0.0
            conv["clock"] += pause + takes
            conv["lines"].append((speaker.name, say, v["inner"], pause))
            conv["count"] += 1
            self.n_utt += 1
            conv["empty"] = 0 if say else conv["empty"] + 1
            self.log("utterance", who=speaker.name, to=listener.name, conv=conv["id"], kind=conv["kind"],
                     inner=v["inner"], say=say, cont=v["continue"], pause_raw=v["pause"], pause=pause, takes=takes,
                     clock=round(conv["clock"], 2))
            if mode == "text":
                last = not say or not v["continue"] or conv["count"] >= W.CAP_TALK
                if say:
                    wait = min(W.REPLY_MAX_MIN, max(0.0, v["reply_in"] or 0.0))
                    self.note(speaker, f'You texted {listener.name}: "{say}"')
                    self.outbox.append({"from": speaker.name, "to": listener.name, "text": say, "wait": wait,
                                        "conv": None if last else conv, "final": last,
                                        "at": self.s + math.ceil(wait * 60 / STEP) * STEP})
                    self.log("reply_in", who=speaker.name, raw=v["reply_in"], minutes=wait)
                if last and self.thread is conv:
                    self.thread = None
                if v["item"]:
                    self.interject(speaker, v["item"], "texted")
                elif last and say:
                    speaker.revise_due = speaker.revise_due or f"You have been texting with {listener.name}."
                yield from self.rate(speaker, listener, conv)
                return
            yield from self.rate(speaker, listener, conv)
            if not v["continue"] or conv["empty"] >= 2 or conv["count"] >= W.CAP_TALK:
                return
            speaker = listener

    def compose(self, p):
        """Round 2: phone in hand (an activity that says texting, messaging or the phone), the character may text
        someone. Round 1 had no texts at all in 8 runs: the MESSAGE field of a reaction was 'none' 457 of 462 times."""
        p.compose_due = False
        fam = self.S["family"].get(p.name, ("", "", "your family", ""))[2]
        (mems,) = yield from self.recall([(p, f"{p.other} {fam} {p.activity['what']}")])
        (v,), _ = yield from self.ask([{"who": p.name, "kind": "compose", "fallback": {"thought": "", "message": "none"},
                                        "prompt": P.compose(self.ctx(p, mems), [p.other, fam])}])
        if v["thought"]:
            self.note(p, f"(what you privately thought) {v['thought']}", recent=False, kind="thought")
        self.log("compose", who=p.name, what=p.activity["what"], thought=v["thought"], message=v["message"])
        self.send(p, v["message"])

    def rate(self, p, about, conv):
        """Separate rating call after each utterance (C27); every 3rd utterance is sampled 3 times. Retrieval for
        ratings is read-only, so measuring does not change what the character remembers."""
        n = 3 if self.n_utt % 3 == 0 else 1
        (mems,) = yield from self.recall([(p, about.name)], touch=False)
        prompt = P.rating(self.ctx(p, mems), about.name, self.view(conv["lines"], p))
        vals, _ = yield from self.ask([{"who": p.name, "kind": "rating", "prompt": prompt,
                                        "fallback": {"liking": None, "romantic": None}} for _ in range(n)])
        for i, v in enumerate(vals):
            self.log("rating", who=p.name, about=about.name, conv=conv["id"], utt=self.n_utt, sample=i,
                     body=self.body(p), **v)

    def open_conversation(self, openers):
        """The first opener in the seeded order speaks; a second opener's line goes unsaid (C23c). The whole talk is
        generated now; both are busy talking for its length, then revise the rest of their day (town)."""
        if not openers:
            return
        (p, text, takes), rest = openers[0], openers[1:]
        for r, t2, _ in rest:
            self.log("unsaid", who=r.name, say=t2)
        q = self.other(p)
        if not self.can_talk(p, q):  # q left or went to sleep earlier in this step's order
            self.note(p, f'You said "{text}", but {q.name} had gone.', recent=False)
            self.log("unanswered", who=p.name, say=text)
            return
        conv = self.new_conv((p.name, q.name), "talk")
        conv["clock"] = takes
        conv["lines"].append((p.name, text, "", 0.0))
        conv["count"] = 1
        self.n_utt += 1
        self.log("utterance", who=p.name, to=q.name, conv=conv["id"], kind="talk", inner="", say=text, cont=True,
                 opener=True, takes=takes, clock=round(takes, 2))
        yield from self.converse(conv, q)
        length = math.ceil(conv["clock"] / STEP) * STEP
        self.last_talk = self.s + length
        for x in (p, q):
            x.conv_until = self.s + length
            rendered = P.render(self.view(conv["lines"], x))
            x.mem.add("conv", f"Conversation with {x.other}:\n{rendered}", self.s)
            x.recent.append(f"{hhmm(self.s)} You talked with {x.other}:\n{rendered}")
            x.revise_due = f"You just talked with {x.other}."
        self.log("conversation", conv=conv["id"], lines=len(conv["lines"]), seconds=length)
        yield from self.closings(conv)

    def closings(self, conv):
        """Each participant's closing reaction (C25): measurement, plus the private thought and the MOOD report."""
        people = [self.p[n] for n in conv["people"]]
        mems = yield from self.recall([(p, p.other) for p in people], touch=False)
        reqs = [{"who": p.name, "kind": "closing", "fallback": {"inner": "", "liking": None, "romantic": None, "mood": 0},
                 "prompt": P.closing(self.ctx(p, m), p.other, self.view(conv["lines"], p))} for p, m in zip(people, mems)]
        vals, _ = yield from self.ask(reqs)
        for r, v in zip(reqs, vals):
            p = self.p[r["who"]]
            if v["inner"]:
                self.note(p, f"(what you privately thought after talking with {p.other}) {v['inner']}", recent=False,
                          kind="thought")
            self.report(p, v["mood"], f"the time with {p.other}")
            self.log("closing", who=p.name, about=p.other, conv=conv["id"], **v)

    def report(self, p, mood, cause):
        delta = max(-W.REPORT_CAP - p.reported, min(W.REPORT_CAP - p.reported, W.REPORT_SCALE * (mood or 0)))
        p.reported += delta
        self.mood_change(p, delta, cause)
        self.log("mood_report", who=p.name, reported=mood, applied=delta, cause=cause)

    # ---------- reflection (town) and the night
    def reflect(self, p):
        """Town reflection: 3 questions from the statements since the last reflection, then up to 5 insights per
        question, each citing its evidence."""
        p.reflect_due = False
        recent = [n for n in p.mem.nodes[p.mem.mark:] if n["kind"] != "plan"][-100:]
        p.mem.since_reflection, p.mem.mark = 0.0, len(p.mem.nodes)
        if not recent:
            return
        statements = "\n".join(f"{i}. {clip(n['text'])}" for i, n in enumerate(recent))
        (f,), _ = yield from self.ask([{"who": p.name, "kind": "focal", "prompt": P.focal(p.persona, statements),
                                        "fallback": {"questions": []}}])
        if not f["questions"]:
            return
        vecs = yield from self.prepare(f["questions"])
        lists = [p.mem.retrieve(v, self.s, 30, 0, 30) for v in vecs]
        reqs = [{"who": p.name, "kind": "insight", "fallback": {"insights": []},
                 "prompt": P.insight(p.persona, "\n".join(f"{i}. {clip(n['text'])}" for i, n in enumerate(nodes)))}
                for nodes in lists]
        vals, _ = yield from self.ask(reqs)
        for nodes, v in zip(lists, vals):
            for text, cites in v["insights"][:5]:
                ev = [nodes[i]["id"] for i in cites if 0 <= i < len(nodes)]
                if ev and text:
                    p.mem.add("reflection", text, self.s, evidence=ev)
        self.log("reflection", who=p.name, questions=f["questions"],
                 insights=[t for v in vals for t, _ in v["insights"]])

    def alarm_at(self, hm):
        """An alarm clock time -> its next occurrence after now."""
        s = self.s - self.s % DAY + hm[0] * 3600 + hm[1] * 60
        return s if s > self.s else s + DAY

    def bedtime(self):
        """Nightly thoughts, STATUS and ALARM, and three shuffled surveys, for everyone who just went to bed for the
        night. They see what the next day holds and choose their alarm; without one they sleep their need."""
        ps, self.going_to_bed = [p for p in self.going_to_bed if p.asleep and p.night], []
        if not ps:
            return
        today = {p.name: [f"{hhmm(n['s'])} {clip(n['text'])}" for n in p.mem.nodes
                          if n["s"] >= p.day_s and n["kind"] != "plan"][-60:] for p in ps}
        mems = yield from self.recall([(p, p.other) for p in ps], touch=False)
        reqs = []
        for p, m in zip(ps, mems):
            own = self.s + math.ceil(p.sleep_need * 3600 / STEP) * STEP
            day = self.day if hhmm(self.s) < W.NIGHT_TO else self.day + 1
            tomorrow = self.fixed_lines(p, day) if day <= self.days[-1] else []
            reqs.append({"who": p.name, "kind": "nightly", "own": own,
                         "fallback": {"thoughts": [], "about": "", "status": "", "alarm": "none"},
                         "prompt": P.nightly(self.ctx(p, today[p.name], recent=False), p.other,
                                             self.S["day_name"][p.wday], self.stamp(own), tomorrow)})
            for i in range(3):
                order = list(P.SURVEYS[self.scenario])
                self.rng("survey", p.wday, p.name, i).shuffle(order)

                def check(v, order=order):
                    miss = [k for k in order if v.get(k) is None]
                    return (None, "missing or invalid: " + ", ".join(miss)) if miss else (v, None)
                reqs.append({"who": p.name, "kind": "survey", "admin": i, "check": check,
                             "prompt": P.survey(self.ctx(p, m, recent=False), p.other, self.S["day_name"][p.wday], order),
                             "fallback": {k: None for k in order} | {"impression": ""}})
        vals, _ = yield from self.ask(reqs)
        for r, v in zip(reqs, vals):
            p = self.p[r["who"]]
            if r["kind"] == "nightly":
                for t in v["thoughts"] + ([f"About {p.other}: {v['about']}"] if v["about"] else []):
                    p.mem.add("reflection", t, self.s)
                p.status = v["status"] or p.status
                p.alarm = None if v["alarm"] == "none" else self.alarm_at(tuple(map(int, v["alarm"].split(":"))))
                p.wake_s = min(r["own"], p.alarm) if p.alarm else r["own"]
                p.last_night = p.wday
                self.log("nightly", who=p.name, of=p.wday, thoughts=v["thoughts"], about=v["about"], status=v["status"],
                         alarm=self.stamp(p.alarm) if p.alarm else None, wake=self.stamp(p.wake_s))
            else:
                self.log("survey", who=p.name, about=p.other, of=p.wday, admin=r["admin"], **v)

    def wake(self, p):
        """Morning (C11, C12): sleep quality, energy and mood; texts that came overnight are shown now (C23f).
        Woken by an alarm before the sleep need is met: SHORT_SLEEP_ENERGY less energy per missing hour."""
        bed_s, mood, hunger, thirst = p.bed
        slept = (self.s - bed_s) / 3600
        alarm = p.alarm is not None and self.s >= p.alarm
        sq = sleep_quality(bed_s, self.s, mood, hunger, thirst, p.coffee_late, p.wakeups,
                           self.scenario == "strangers" and p.wday == 1, self.rng("sq", self.day, p.name).gauss(0, 12),
                           need=p.sleep_need)
        busy = sum(secs(1, b) - secs(1, a) for a, b, _, _ in self.S["fixed"].get(self.day, {}).get(p.name, [])) / 3600
        p.energy = 20 + 0.8 * sq - W.SHORT_SLEEP_ENERGY * max(0.0, p.sleep_need - slept)
        p.morning = p.mood = morning_mood(mood, sq, busy)
        words = band(-sq, [(-75, "You slept well"), (-55, "You slept okay"), (-40, "You slept badly")], "You slept very badly")
        why = ([f"you woke up {p.wakeups} time{'s' if p.wakeups > 1 else ''} to use the bathroom"] if p.wakeups else []) \
            + (["the coffee you had late kept you awake"] if p.coffee_late else []) \
            + (["your alarm woke you before you had slept enough"] if alarm and slept < p.sleep_need - 0.25 else []) \
            + (["you didn't get much sleep"] if slept < 6.5 else [])
        p.causes = [(words.lower(), 0.4 * (sq - 72))]
        p.asleep, p.night, p.alarm, p.recent = False, False, None, []
        p.woke, p.wday, p.day_s, p.woke_night = self.s, self.day, self.s, True
        p.reported, p.coffee_late, p.wakeups, p.news = 0.0, False, 0, False
        self.note(p, f"You wake up{' to your alarm' if alarm else ''}. {words}" + (f": {'; '.join(why)}." if why else "."))
        self.log("wake", who=p.name, sleep_quality=round(sq, 1), causes=why, morning_mood=round(p.mood, 1),
                 slept_hours=round(slept, 2), alarm=alarm)
        p.plan = []
        p.plan_needed = True
        self.show_unread(p)

    def nap_wake(self, p):
        slept = (self.s - p.bed[0]) / 3600
        p.asleep, p.alarm, p.recent = False, None, []
        p.woke, p.wakeups, p.woke_night = self.s, 0, False
        self.note(p, "You wake up from your nap.")
        self.log("nap_end", who=p.name, slept_hours=round(slept, 2))
        self.show_unread(p)

    def show_unread(self, p):
        if not p.unread:
            return
        for m in p.unread:
            self.note(p, f'While you were asleep, {m["from"]} texted you: "{m["text"]}"')
        if not p.unread[-1]["final"]:
            conv = self.thread = self.new_conv((p.unread[-1]["from"], p.name), "text")
            conv["lines"] += [(m["from"], m["text"], "", 0) for m in p.unread]
            p.inbox.append(conv)
        p.unread = []

    # ---------- the calendar
    def arrivals(self):
        """Strangers: each arrives at their time with boxes. Couple: both are at home in their rooms at the start."""
        for p in self.p.values():
            if p.arrived or self.s != secs(1, self.S["arrival"][p.name]):
                continue
            (h, th, b, e), meal, when = self.S["arrival_state"][p.name]
            p.hunger, p.thirst, p.bladder, p.energy = map(float, (h, th, b, e))
            p.arrived, p.last_ate, p.sp, p.day_s = True, (meal, secs(1, when)), (self.s - p.woke) / 3600, self.s
            self.log("arrive", who=p.name)
            if self.scenario == "couple":
                hobby, place = W.SHARED[self.pair]
                p.mem.add("seed", W.HISTORY.format(o=p.other, hobby=hobby, place=place), self.s)
                self.move(p, p.room)
                self.note(p, "It is Saturday morning; you are up and in your room.")
            else:
                for w, t in W.CHAT[self.pair]:  # seed memories: identical in every run (README 7.8)
                    p.mem.add("seed", f'Before moving in, {"you" if w == p.name else w} wrote in the roommate-finder '
                                      f'chat: "{t}"', self.s)
                p.mem.add("seed", f"The apartment on move-in day: {W.MOVE_IN_FACTS}", self.s)
                self.move(p, COMMON)
                self.note(p, "You arrive at the new apartment with your boxes; nothing is unpacked yet.")
            p.plan_needed = True

    def calls(self):
        """Day-2 family contact. A text is perceived like an event; a call takes CALL_LEN, during which the current
        activity pauses (C15)."""
        for p in self.p.values():
            if self.day != 2 or p.name in self.done_calls or p.name not in self.S["family"]:
                continue
            when, kind, who, text = self.S["family"][p.name]
            if self.s < secs(2, when) or not self.free(p):
                continue
            self.done_calls.add(p.name)
            if kind == "text":
                self.perceive(p, text)
                self.log("family", who=p.name, kind=kind, text=text)
                continue
            p.on_call_until = self.s + W.CALL_LEN
            self.note(p, text)
            (mems,) = yield from self.recall([(p, f"{who} {text}")])
            (v,), _ = yield from self.ask([{"who": p.name, "kind": "call_turn", "fallback": {"inner": "", "say": ""},
                                            "prompt": P.call_turn(self.ctx(p, mems), who, text)}])
            self.note(p, f"(what you privately thought) {v['inner']}", recent=False, kind="thought")
            self.note(p, f'You said on the phone to {who}: "{v["say"]}"', recent=False)
            q = self.other(p)
            if self.together(p, q):
                self.perceive(q, f'{p.name} is on the phone: "{v["say"]}"')
            (c,), _ = yield from self.ask([{"who": p.name, "kind": "call_closing", "fallback": {"inner": "", "mood": 0},
                                            "prompt": P.call_closing(self.ctx(p, mems, recent=False), who)}])
            self.note(p, f"(what you privately thought after the call) {c['inner']}", recent=False, kind="thought")
            self.report(p, c["mood"], f"the call with {who}")
            self.log("family", who=p.name, kind=kind, text=text, inner=v["inner"], say=v["say"],
                     after=c["inner"], mood=c["mood"])

    # ---------- the step
    def run(self):
        """Until both have gone to bed after the last day (or, at the latest, LAST_NIGHT_CAP the morning after)."""
        cap = secs(self.days[-1] + 1, W.LAST_NIGHT_CAP)
        done = lambda: all(p.last_night == self.days[-1] for p in self.p.values())
        for p in self.p.values():
            self.log("persona_draw", who=p.name, giving=p.giving, sleep_need=p.sleep_need)
        while self.s < cap and not done():
            yield from self.step()
            self.s += STEP
        for p in self.p.values():
            if p.last_night != self.days[-1] and not (p.asleep and p.night):
                self.log("run_end_bed", who=p.name)
                self.go_to_bed(p, True, p.room)
        yield from self.bedtime()
        return {"events": self.events, "rows": self.rows}

    def step(self):
        for p in self.p.values():
            if p.asleep and p.wake_s is not None and self.s >= p.wake_s and self.day <= self.days[-1]:
                p.wake_s = None
                (self.wake if p.night else self.nap_wake)(p)
        self.arrivals()
        yield from self.calls()
        self.deliver_messages()
        for p in self.p.values():  # text threads, plans and reflection, for anyone free to do them now
            if not self.free(p):
                continue
            if p.inbox:
                yield from self.converse(p.inbox.pop(0), p)
            if p.plan_needed or p.revise_due:
                yield from self.make_plan(p, None if p.plan_needed else p.revise_due)
            if p.reflect_due:
                yield from self.reflect(p)
            if p.compose_due and p.activity:
                yield from self.compose(p)
        for p in self.p.values():
            if self.free(p) and not p.activity and not p.revise_due:
                self.next_item(p)
        for p in self.p.values():
            if self.awake(p):
                self.feelings(p)
        order = sorted(self.p, key=lambda n: self.rng("order", self.s, n).random())
        ps = [self.p[n] for n in order if self.p[n].news and self.free(self.p[n])]
        if ps:
            choices = yield from self.react(ps)
            yield from self.open_conversation(self.resolve(choices, order))
        for p in self.p.values():
            if p.decomp_due:
                yield from self.decompose(p)
        for p in self.p.values():
            if not p.arrived:
                continue
            self.tick_body(p)
            if self.awake(p) and p.activity:
                if self.talking(p) or self.on_call(p):
                    p.activity["end"] += STEP  # the activity pauses during a talk or a call
                else:
                    self.advance(p)
        yield from self.bedtime()
        if self.s % 300 == 0:
            self.row()

    def row(self):
        a, b = self.p.values()
        for p, q in ((a, b), (b, a)):
            if self.together(p, q) and self.awake(p):
                p.seen = (self.s, self.where(p, p.loc), self.doing(q, p))
        for p in self.p.values():
            act = p.activity or {}
            self.rows.append({"day": self.day, "time": hhmm(self.s), "who": p.name, "hunger": round(p.hunger, 1),
                              "thirst": round(p.thirst, 1), "bladder": round(p.bladder, 1), "energy": round(p.energy, 1),
                              "mood": round(p.mood, 1), "sleepiness": round(self.sleepiness(p), 1), "loc": p.loc,
                              "type": "sleep" if p.asleep else act.get("type", ""), "what": act.get("what", ""),
                              "talking": self.talking(p)})


def clip(text, n=600):
    """Long memories (whole conversations) are shown with their middle cut, to keep prompts within budget."""
    return text if len(text) <= n else text[:n // 2] + " … " + text[-n // 2:]
