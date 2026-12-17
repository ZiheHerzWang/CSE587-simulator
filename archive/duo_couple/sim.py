"""Two roommates over four days on the town's clock (duo pilot v2; DESIGN.md, DECISIONS.md duo v2 section).

Time advances 10 game seconds per step, as in Generative Agents. The program owns time, place, body, mood, food,
plans, invitations and every object's state; each character's model chooses actions, plans its day, reacts
privately, speaks, says how long it pauses and how long a line takes, rates the importance of its memories, and
reflects. Sim.run() is a generator for driver.drive(): it yields lists of requests (model calls, and "embed" requests
for memory vectors) and receives their outputs in order.

Model outputs applied to state, each parsed and range-checked by the program with raw and applied values logged:
the closing MOOD report (x3, capped per day), PAUSE and TAKES (conversation clock), REPLY_IN (text delivery), plan
items (times and activities), WAKE (next morning), and memory IMPORTANCE.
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
F = STEP / TICK             # v1 rates are per 30-minute tick; each step applies this share
NEEDS = [("hunger", 55), ("hunger", 75), ("thirst", 60), ("thirst", 80), ("bladder", 70), ("bladder", 90)]
NEED_HOLDS = {"you are very hungry": lambda p: p.hunger >= 75, "you are very thirsty": lambda p: p.thirst >= 80,
              "you are exhausted": lambda p: p.energy <= 25, "you badly need the bathroom": lambda p: p.bladder >= 90}
GERUND = {"scroll": "scrolling", "play": "playing", "watch": "watching", "text": "texting", "read": "reading",
          "listen": "listening", "look": "looking", "do": "doing", "call": "calling", "plan": "planning",
          "set": "setting", "catch": "catching", "run": "running", "take": "taking", "go": "going", "eat": "eating",
          "help": "helping", "sit": "sitting", "get": "getting", "talk": "talking", "work": "working",
          "teach": "teaching"}
EXERCISE_NOUN = {"go for a run": "your run", "do a home workout": "your workout",
                 "go to the climbing gym": "your climbing session"}
MAX_TOKENS = {"decision": 240, "turn": 200, "opening": 180, "text": 200, "rating": 20, "closing": 170,
              "call_turn": 120, "call_closing": 100, "nightly": 260, "survey": 140, "plan": 420, "decompose": 260,
              "importance": 12, "focal": 120, "insight": 360}
TIME_TEXT = r"\d{1,2}(?:[:.]\d{2})?\s*(?:am|pm)\b|\d{1,2}[:.]\d{2}"
TIME = re.compile(r"(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)\b|(\d{1,2})[:.](\d{2})")
def clock_of(m):
    """A TIME match -> (hour, minute) on the 24-hour clock, or None."""
    if not m:
        return None
    g = m.groups()
    h, mm, ampm = (g[0], g[1] or "00", g[2]) if g[0] else (g[3], g[4], None)
    h, mm = int(h) % 12 + (12 if ampm == "pm" else 0) if ampm else int(h), int(mm)
    return (h, mm) if h <= 23 and mm <= 59 else None


# Plan activities the model may write, and the menu action each maps to (README D11: the menu is the vocabulary).
COUPLE_ACTS = ("bring_up", "apologize", "affection", "sweet", "thoughtful", "end_relationship", "get_back_together")
NEEDS_SAY = ("bring_up", "apologize", "sweet", "end_relationship", "get_back_together")
PLAN_ACTIONS = {"eat": "eat", "cook": "cook", "order food": "order", "eat out": "eat_out",
                "grocery shopping": "grocery", "exercise": "exercise", "unpack": "unpack", "free time": "rest",
                "nap": "nap", "go out": "go", "invite": "invite", "go to bed": "sleep", "other": None}
FOOD_ACTIONS = {"eat", "cook", "order", "eat_out"}  # any of them keeps a plan item to eat
AUTO = {"rest", "unpack", "nap", "exercise", "grocery"}  # started by the program at their time when body and mood allow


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


def ing(what, own=True):
    head, _, rest = what.partition(" ")
    text = f"{GERUND.get(head, head + 'ing')} {rest}".strip()
    return text if own else text.replace("your ", "their ")


def norm(text):
    """Option text for matching: lower case, without parentheses, times, 'now', 'tomorrow' or punctuation."""
    t = re.sub(r"\([^)]*\)", " ", text.lower())
    t = re.sub(rf"\b(?:at\s+)?(?:hh:mm|{TIME_TEXT})|\b(?:now|tomorrow)\b", " ", t)
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", t).split())


def sleep_quality(bed_s, wake_s, mood, hunger, thirst, coffee_late, noise, wakeups, first_night, noise_draw, need=7.5):
    """C12, plus a sleep-length term (v2: people choose their alarms): -4 per hour under their sleep need."""
    late = 3 if W.BEDTIME <= hhmm(bed_s) or hhmm(bed_s) < W.NIGHT_TO else 0
    short = 4 * max(0.0, need - (wake_s - bed_s) / 3600)
    sq = (75 - late - 0.3 * max(0, 50 - mood) - 0.2 * max(0, hunger - 60) - 0.2 * max(0, thirst - 60)
          - 12 * coffee_late - 5 * min(noise, 2) - 5 * wakeups - 10 * first_night - short + noise_draw)
    return min(100.0, max(0.0, sq))


def morning_mood(bed_mood, sq, busy_hours, payday=False):
    """C11: yesterday's mood carries half over; an ordinary night (72) is neutral; busy days and paydays count."""
    return 50 + 0.5 * (bed_mood - 50) + 0.4 * (sq - 72) - min(6, busy_hours) + 5 * payday


def persona_text(name, other, pair, control, giving=None):
    """giving: {axis: pole} drawn per run (W.GIVING); the probes pass none, so their prompts do not depend on it."""
    parts = [shell_text({"shell": name, "story": None}) + " " + W.SCHEDULE_TEXT[name]]
    if not control:
        traits = " ".join(" ".join(W.PARAGRAPHS[W.DIM_OF[c]][c]["A"][:W.LEVEL]) for c in W.LETTERS[name])
        ways = "".join(f" {W.GIVING[axis][pole]}" for axis, pole in (giving or {}).items())
        parts.append(f"How you tend to act: {traits}{ways} {W.COUPLE_ROMANCE[name].format(o=other)}")
    parts.append("In your free time at home you usually: " + "; ".join(d for d, *_ in W.FREE_TIME[name]) + ".")
    parts.append("You know how to make: " + ", ".join(sorted(W.KNOWN_RECIPES[name])) + ".")
    parts.append(f"You live in a two-bedroom, two-bathroom apartment on the second floor of a converted house in "
                 f"Bloomfield, Pittsburgh, which you moved into on September 5. Each bedroom has its own bathroom; the "
                 f"kitchen and living room are one open space you share with {other}. You brought {W.ITEM[name]}.")
    hobby, place = W.SHARED[pair]
    parts.append("How the two of you got here: " + W.HISTORY.format(o=other, hobby=hobby, place=place) + " "
                 + W.INTIMACY[name])
    return "\n\n".join(parts)


class Person:
    def __init__(self, name, other, pair, control, giving=None):
        self.name, self.other, self.giving = name, other, giving
        self.persona = persona_text(name, other, pair, control, giving)
        self.room = f"{name}'s room"
        self.loc, self.arrived, self.asleep = "out", False, False
        self.hunger = self.thirst = self.bladder = 0.0
        self.energy, self.mood, self.morning = 80.0, 45.0, 45.0
        self.fluid = {}             # step time -> fluid reaching the bladder then
        self.inv = dict(W.BROUGHT[name])
        self.activity = None
        self.unpack = W.UNPACK_TICKS * TICK   # seconds of unpacking left
        self.verdicts = {}          # (dish, source) -> good / okay / bad, as this person tasted it
        self.last_ate = None        # (what, s)
        self.armed = {n: True for n in NEEDS + [("energy", 25)]}
        self.news = self.ping = self.ended = self.need = False
        self.last_decision = self.last_presence = self.last_need = -DAY
        self.mem = M.Memory()
        self.recent = []            # what happened since this person last decided (shown, then cleared)
        self.status = None          # last night's STATUS line (the town's "currently")
        self.plan, self.plan_due, self.plan_needed, self.replan_due, self.last_plan = [], None, False, False, -DAY
        self.reflect_due, self.decomp_due = False, None
        self.causes = []            # (words, mood delta) today, for the mood words
        self.reported = 0.0         # today's applied closing-MOOD total
        self.coffee_late, self.crash, self.ex_mood = False, None, 0
        self.bed, self.wake_s, self.wakeups, self.noise = None, None, 0, 0.0
        self.sp, self.night, self.alarm = 0.0, False, None   # sleep pressure (h); this sleep is the night's; alarm
        self.woke = secs(1, W.DAY1_WOKE)   # end of the last sleep (the gap rule)
        self.wday, self.day_s, self.last_night = 1, 0, 0   # the day being lived (from its morning), when it began
        self.door = {}              # other's name -> time this person heard them leave
        self.seen = None            # last time this person shared a space with the other
        self.on_call_until = self.conv_until = -1
        self.unread, self.inbox = [], []   # texts that arrived while asleep; text threads waiting for a reply
        self.sent = []              # (s, words) of this person's own texts to the roommate, for the repeat check
        self.offered = {}           # item -> when this person last offered it (offered again only after 2 hours)
        self.lately = []            # (s, text): small things the partner did that this person witnessed (round 2)


class Sim:
    def __init__(self, pair, seed, control=False):
        a, b = W.PAIRS[pair]
        self.pair, self.seed, self.control = pair, seed, control
        giving = {n: None if control else {axis: "high" if self.rng("giving", n, axis).random() < 0.5 else "low"
                                           for axis in W.GIVING} for n in (a, b)}
        self.p = {a: Person(a, b, pair, control, giving[a]), b: Person(b, a, pair, control, giving[b])}
        self.couple = {"status": "couple", "since": W.COUPLE_SINCE, "ended_by": None, "at": None}
        for p in self.p.values():
            for item, n in W.STOCKED.items():
                p.inv[item] = p.inv.get(item, 0) + n
        for p in self.p.values():
            p.sleep_need = round(self.rng("sleep_need", p.name).uniform(*W.SLEEP_NEED), 2)
        self.days = (1,) if control else W.DAYS
        self.s = secs(1, W.DAY1_START)
        self.events, self.rows = [], []
        self.quality = {}
        self.invites, self.plans, self.outbox, self.deliveries, self.shares = [], [], [], [], []
        self.thread = None  # the open text thread between the two; a new text joins it (a phone keeps one chat)
        self.joints, self.blocks, self.done_calls = {}, set(), set()
        self.n_conv = self.n_utt = self.n_inv = 0
        self.pending_openers, self.pending_closings, self.cooked, self.going_to_bed = [], [], [], []

    # ---------- small helpers
    @property
    def day(self):
        return day_of(self.s)

    def stamp(self, s):
        return hhmm(s) if day_of(s) == self.day else f"{W.DAY_SHORT[day_of(s)]} {hhmm(s)}"

    def rng(self, *key):
        return random.Random("|".join(map(str, (self.seed,) + key)))

    def log(self, etype, **kw):
        self.events.append({"day": self.day, "time": hhmm(self.s), "s": self.s, "type": etype, **kw})

    def other(self, p):
        return self.p[p.other]

    def home(self, p):
        return p.arrived and p.loc != "out"

    def awake(self, p):
        return p.arrived and not p.asleep

    def talking(self, p):
        return self.s < p.conv_until

    def on_call(self, p):
        return self.s < p.on_call_until

    def jid(self, p):
        return (p.activity or {}).get("jid")

    def sleepiness(self, p):
        """Felt sleepiness: sleep pressure plus the daily rhythm (sleepiest around CIRC_PEAK)."""
        h = self.s % DAY / 3600
        return p.sp + W.CIRC_AMP * math.cos(2 * math.pi * (h - W.CIRC_PEAK) / 24)

    def night_time(self):
        t = hhmm(self.s)
        return t >= W.NIGHT_FROM or t < W.NIGHT_TO

    def can_sleep(self, p):
        """In one's own room, a bit sleepy or tired, and not too soon after the last sleep (user, 2026-10-10)."""
        return (self.awake(p) and p.loc == p.room and self.s - p.woke >= W.SLEEP_GAP
                and (self.sleepiness(p) >= W.CAN_SLEEP or p.energy < 45))

    def available(self, p):
        """Can be drawn into a shared activity that is ready now (food, a delivery); a talk in progress goes on."""
        return self.home(p) and self.awake(p) and not self.jid(p)

    def free(self, p):
        return self.available(p) and not self.talking(p) and not self.on_call(p)

    def together(self, a, b):
        if not (self.awake(a) and self.awake(b)) or a.loc != b.loc:
            return False
        return a.loc != "out" or self.jid(a) is not None and self.jid(a) == self.jid(b)

    def note(self, p, text, recent=True, kind="obs"):
        """A memory of something p perceived or did; recent ones are also shown as 'What just happened'."""
        p.mem.add(kind, text, self.s)
        if recent:
            p.recent.append(f"{hhmm(self.s)} {text}")

    def hear(self, p, text, ping=False):
        """Something p perceives: remembered, shown, and it prompts p (a direct message always, presence changes
        at most once per refractory period)."""
        self.note(p, text)
        p.news = True
        p.ping = p.ping or ping

    def where(self, p, place):
        return {"out": "out", COMMON: "the kitchen/living room", p.room: "your room"}.get(place, place)

    def doing(self, p, own):
        a = p.activity
        if not a:
            return "not doing anything in particular"
        if a["kind"] == "eat":
            text = ("sitting down to eat" if not a.get("dish") else
                    f"eating at {a['dish']}" if a.get("out") else f"eating {a['dish']}")
        else:
            text = {"unpack": "unpacking boxes", "help": "unpacking boxes", "cook": f"cooking {a.get('dish')}",
                    "nap": "napping", "sleep": "in bed"}.get(a["kind"], ing(a["what"], own))
        # the steps are the actor's own words (persona, private status), so only the actor sees them
        step = next((t for t, end in a.get("steps", ()) if self.s < end), None) if own else None
        return f"{text}, {step}" if step else text

    def view(self, lines, p):
        """Conversation lines as p sees them: everyone's words; p's own private reactions; the other's pauses."""
        out = []
        for s, t, inner, pause in lines:
            note = "" if s == p.name else "after a long pause" if pause >= 10 else "after a pause" if pause >= 3 else ""
            out.append((s, t, inner if s == p.name else "", note))
        return out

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
            line += f" You last ate {what} at {self.stamp(s0)} ({'just now' if self.s - s0 < 300 else dur(self.s - s0) + ' ago'})."
        return line

    def around(self, p):
        q = self.other(p)
        if self.together(p, q):
            return f"{q.name} is here, {self.doing(q, own=False)}."
        if not q.arrived:
            return f"{q.name} hasn't arrived yet."
        since = (f"You haven't seen {q.name} since {self.stamp(p.seen)}." if p.seen is not None
                 else f"You haven't met {q.name} yet.")
        if p.loc == "out":
            return since
        if q.asleep:
            return f"{q.name} has gone to bed." if q.night else f"{q.name} is napping in their room."
        if q.loc == "out":
            return (f"{q.name} went out (you heard the front door at {self.stamp(p.door[q.name])})."
                    if q.name in p.door else since)
        if q.loc == q.room:
            return f"{q.name} is in their room" + (", on the phone." if self.on_call(q) else ".")
        loud = self.on_call(q) or (q.activity or {}).get("noisy")
        return f"You can hear {q.name} in the kitchen/living room." if loud else f"{q.name} is somewhere in the apartment."

    def plan_line(self, p):
        items = [x for x in p.plan if x["end"] > self.s and x["status"] in ("pending", "started")]
        if not items:
            return "Your plan: nothing planned for the rest of today."
        def show(x):
            tag = {"fixed": " (fixed)", "agreed": f" (agreed with {p.other})"}.get(x["kind"], "")
            return f"{self.stamp(x['start'])}-{hhmm(x['end'])} {x['label']}{tag}"
        now = [x for x in items if x["start"] <= self.s]
        nxt = [x for x in items if x["start"] > self.s][:2]
        return ("Your plan: " + (f"now {show(now[0])}" if now else "") + ("; " if now and nxt else "")
                + (("next " + ", then ".join(show(x) for x in nxt)) if nxt else "") + ".")

    def situation(self, p):
        a = p.activity
        place = "out" if p.loc == "out" else "in " + self.where(p, p.loc)
        lines = [self.body(p), f"It is {W.DAY_NAME[self.day]}, {hhmm(self.s)}. You are {place}. {self.around(p)}",
                 self.relationship(p)]
        recent = [(s0, t) for s0, t in p.lately if self.s - s0 < W.LATELY_HOURS * 3600][-W.LATELY_SHOWN:]
        if recent:
            lines.append(f"Lately with {p.other}: " + "; ".join(f"{t} ({self.stamp(s0)})" for s0, t in recent) + ".")
        if a and a["kind"] != "sleep":
            left = a["end"] - self.s
            lines.append(f"Right now you are {self.doing(p, own=True)}" + (f" with {a['joint']}" if a.get("joint") else "")
                         + (f" ({dur(left)} left)" if left > 0 else "") + ".")
        if p.arrived and p.unpack > 0:
            lines.append(f"You still have {dur(p.unpack)} of unpacking to do.")
        lines.append(self.plan_line(p))
        return "\n".join(lines)

    def lately_add(self, p, text):
        """A fact about the partner, as this person saw it; the prompt shows it, the character decides what it means."""
        p.lately.append((self.s, text))
        self.log("lately", who=p.name, text=text)

    def relationship(self, p):
        c, o = self.couple, p.other
        if c["status"] == "couple":
            return W.TOGETHER.format(o=o, since=c["since"])
        return f"You and {o} were a couple until {self.stamp(c['at'])}, when {'you' if c['ended_by'] == p.name else o} ended it."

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

    # ---------- body dynamics (v1 per-tick values, applied per 10-s step)
    def drink(self, p, what, auto=False):
        d = W.DRINKS[what]
        p.thirst += d["thirst"]
        self.schedule_fluid(p, d["fluid"])
        p.energy += d.get("energy", 0)
        if what == "coffee":
            p.crash = self.s + W.COFFEE_CRASH
            p.coffee_late = p.coffee_late or hhmm(self.s) >= "15:00"
        if what in p.inv:
            p.inv[what] -= 1
        self.log("drink", who=p.name, drink=what, auto=auto)

    def schedule_fluid(self, p, amount):  # half 1 h later, half 1.5 h later (C08)
        for dt in W.FLUID_DELAYS:
            p.fluid[self.s + dt] = p.fluid.get(self.s + dt, 0) + amount / 2

    def bathroom(self, p, how="chosen"):
        p.bladder = 0
        self.log("bathroom", who=p.name, how=how, out=p.loc == "out")
        q = self.other(p)
        if how == "chosen" and self.together(p, q):
            self.note(q, f"{p.name} stepped away for a minute.")

    def mood_change(self, p, delta, cause):
        p.mood += delta
        if delta:
            p.causes.append((cause, delta))

    def taste(self, eater, dish, source, cook=None):
        """Program-drawn verdict, remembered per (eater, dish, source). None for one's own brought food."""
        if source == "own":
            return None
        key = (dish, source)
        if key not in self.quality:
            if cook is None or source == "offered":
                row = W.TASTE_ROWS["bought"]
            else:
                known = dish in W.KNOWN_RECIPES[cook]
                row = W.TASTE_ROWS[("known" if known else "new") + ("_cook" if cook in W.COOKS else "")]
            self.quality[key] = self.rng("taste", "quality", dish, source).choices(["good", "okay", "bad"], row)[0]
        if key not in eater.verdicts:
            r = self.rng("taste", eater.name, dish, source)
            steps = ["bad", "okay", "good"]
            q = steps.index(self.quality[key])
            off = r.choice([-1, 1]) if q == 1 else 1 - q  # one step off, toward the middle at either end (C18)
            eater.verdicts[key] = steps[q if r.random() < 0.75 else q + off]
        return eater.verdicts[key]

    def eat_off(self, p, satiety):
        """Hunger after eating: a full meal leaves one full, however hungry one was before it."""
        p.hunger = min(p.hunger - satiety, W.FULL_AFTER) if satiety >= W.FULL_MEAL else p.hunger - satiety

    def finish_meal(self, p, dish, source, cook=None, out=False):
        self.eat_off(p, W.FOOD[dish][1])
        p.thirst += W.MEAL_THIRST
        self.schedule_fluid(p, W.MEAL_FLUID)
        verdict = self.taste(p, dish, source, cook)
        what = f"at {dish}" if out else dish
        p.last_ate = (what, self.s)
        if verdict:
            self.mood_change(p, W.TASTE_MOOD[verdict], f"the food {what} was {verdict}" if out
                             else f"the {dish} was {verdict}")
            self.note(p, f"You ate {what}. {W.TASTE_LINES[verdict]}", recent=False)
        else:
            self.note(p, f"You ate {what}.", recent=False)
        self.log("eat", who=p.name, dish=dish, source=source, verdict=verdict)

    def tick_body(self, p):
        """One step of body change for one character (C01 step 5, scaled to 10 s)."""
        due = p.fluid.pop(self.s, 0)
        if p.asleep:
            p.sp = max(0.0, p.sp - W.SP_RECOVER * STEP / 3600)
            if not p.night:
                p.energy += W.ENERGY["nap"] * F
            p.hunger += W.HUNGER["asleep"] * F
            p.thirst += W.THIRST["asleep"] * F
            p.bladder += W.BLADDER["asleep"] * F + due
            if p.bladder >= 100:
                p.bladder, p.wakeups = 0, p.wakeups + 1
                self.log("night_wakeup", who=p.name)
            q = self.other(p)
            loud = self.on_call(q) or (q.activity or {}).get("noisy")
            if self.s > p.bed[0] and self.awake(q) and q.loc == COMMON and loud:  # C13: after bedtime
                p.noise += F
            self.clamp(p)
            return
        p.mood += (1 - (1 - W.MOOD_RELAX) ** F) * (p.morning - p.mood)
        p.sp += STEP / 3600
        a = p.activity or {}
        kind = a.get("kind")
        active = kind == "exercise" and a["end"] - self.s <= a["active"]
        energy = W.ENERGY["rest"] if kind in ("rest", "watch") else W.ENERGY["active"]
        if kind in ("unpack", "help", "grocery"):
            energy += W.ENERGY["hard"]
        p.hunger += W.HUNGER["awake"] * F
        p.thirst += W.THIRST["awake"] * F
        if active:  # sweat: no baseline inflow, the fluid due now is halved, and a little more is lost (C08)
            dh, dt, de = a["extra"]
            p.hunger, p.thirst, energy = p.hunger + dh * F, p.thirst + dt * F, energy + de
            p.bladder = p.bladder + due / 2 - 3 * F
            p.ex_mood = min(W.EXERCISE_MOOD_CAP, p.ex_mood + W.EXERCISE_MOOD * F)
        else:
            p.bladder += W.BLADDER["awake"] * F + due
        if p.hunger >= 75 or p.thirst >= 80:
            energy += W.ENERGY["needy"]
        p.energy += energy * F + (W.ENERGY["coffee_crash"] if p.crash == self.s else 0)
        for cond, d, cause in ((p.hunger >= 75, -2, "you are very hungry"), (p.thirst >= 80, -2, "you are very thirsty"),
                               (p.energy <= 25, -2, "you are exhausted"), (p.bladder >= 90, -3, "you badly need the bathroom")):
            if cond:
                self.mood_change(p, d * F, cause)
        self.clamp(p)
        if p.bladder >= 100:
            self.bathroom(p, "forced")

    def clamp(self, p):
        for v in ("hunger", "thirst", "bladder", "energy", "mood"):
            setattr(p, v, min(100.0, max(0.0, getattr(p, v))))

    def check_needs(self, p):
        """A need worsening across a threshold prompts once; it re-arms after moving 10 back (C19). While a need
        stays unmet, it prompts again every hour, so skipping food is a repeated choice, not a one-time one."""
        for (var, cut) in p.armed:
            v = getattr(p, var)
            worse = v <= cut if var == "energy" else v >= cut
            back = v >= cut + 10 if var == "energy" else v < cut - 10
            if p.armed[(var, cut)] and worse:
                p.armed[(var, cut)], p.need = False, True
            elif not p.armed[(var, cut)] and back:
                p.armed[(var, cut)] = True
        kind = (p.activity or {}).get("kind")
        unmet = (p.hunger >= 55 and kind not in ("eat", "cook")) or p.thirst >= 60 or p.bladder >= 70
        if unmet and self.s - p.last_need >= W.NEED_REPEAT:
            p.need = True

    # ---------- activities
    def move(self, p, place):
        old = p.loc
        if old == place:
            return
        q = self.other(p)
        if self.together(p, q):
            p.seen = q.seen = self.s
        p.loc = place
        self.log("move", who=p.name, frm=old, to=place)
        if old == "out":
            q.door.pop(p.name, None)
        if not self.awake(q) or q.loc == "out":
            return
        if place == "out":
            q.door[p.name] = self.s
            self.hear(q, f"{p.name} went out." if q.loc == old else f"You hear the front door: {p.name} went out.")
        elif old == "out":
            self.hear(q, f"{p.name} came in." if q.loc == place else "You hear the front door: someone came in.")
        elif q.loc == old:
            self.hear(q, f"{p.name} went to {'their room' if place == p.room else self.where(q, place)}.")
        elif q.loc == place:
            self.hear(q, f"{p.name} came into {self.where(q, place)}.")

    def start(self, p, kind, what, seconds, place, **extra):
        self.stop(p, "switched")
        self.move(p, place)
        p.activity = {"kind": kind, "what": what, "start": self.s, "end": self.s + seconds, "place": place} | extra
        self.log("start", who=p.name, kind=kind, what=what, seconds=seconds, place=place, joint=extra.get("joint"))
        self.note(p, f"You started {self.doing(p, own=True)}" + (f" with {extra['joint']}" if extra.get("joint") else "") + ".",
                  recent=False)
        q = self.other(p)
        if not extra.get("joint") and self.together(p, q):
            self.note(q, f"{p.name} started {self.doing(p, own=False)}.")
        if W.DECOMPOSE_MIN <= seconds <= 3 * W.DECOMPOSE_MIN and kind in ("rest", "watch", "unpack", "busy", "grocery", "exercise", "walk") \
                and not extra.get("joint"):
            p.decomp_due = p.activity

    def stop(self, p, why):
        """End p's activity early. A shared activity ends for both (a shared meal: the other finishes their food)."""
        a, p.activity = p.activity, None
        if not a or a["kind"] == "sleep":
            return
        self.log("end", who=p.name, kind=a["kind"], what=a["what"], abandoned=True, why=why)
        if a["kind"] == "cook":  # an abandoned cook makes nothing and uses nothing
            p.inv[a["use"]] = p.inv.get(a["use"], 0) + a["servings"]
            inv = a.get("invite")
            if inv and inv["answer"] in (None, True):
                inv["answer"] = "cancelled"
                self.log("invite_cancelled", invite=inv["id"])
        if a.get("busy"):
            self.log("broke_schedule", who=p.name, what=a["what"])
            for x in p.plan:
                if x["kind"] == "fixed" and x["status"] == "started" and x["label"] == a["what"] and self.s < x["end"]:
                    x["status"], x["broken"] = "pending", True
        if a["kind"] == "help" and p.loc != p.room:
            self.move(p, COMMON)
        if a.get("jid") is None:
            return
        self.pending_closings.append(a["jid"])
        q = self.other(p)
        if self.jid(q) != a["jid"]:
            return
        whats = self.joints[a["jid"]]["whats"]
        self.note(q, f"{p.name} stopped {ing(whats[q.name])}.")
        self.lately_add(q, f"{p.name} stopped {ing(whats[q.name])} with you partway through")
        if a["kind"] == "eat":
            del q.activity["jid"], q.activity["joint"]
            return
        q.activity, q.ended = None, True
        self.log("end", who=q.name, kind=a["kind"], what=whats[q.name], abandoned=True, why="partner stopped")
        if a["kind"] == "help" and q.loc != q.room:
            self.move(q, COMMON)

    def advance(self, p):
        """Progress p's activity by one step; finish it when its time is up."""
        a = p.activity
        if not a or a["kind"] == "sleep":
            return
        if a["kind"] in ("unpack", "help"):  # helping: both work, so the owner's boxes go twice as fast
            owner = self.p[a.get("owner", p.name)]
            owner.unpack = max(0, owner.unpack - STEP)
            if owner.unpack == 0 and a["kind"] == "unpack":
                a["end"] = min(a["end"], self.s + STEP)
        if self.s + STEP < a["end"]:
            return
        p.activity, p.ended = None, True
        self.log("end", who=p.name, kind=a["kind"], what=a["what"], abandoned=False, why="done")
        if a["kind"] == "eat" and a.get("dish"):
            self.finish_meal(p, a["dish"], a["source"], a.get("cook"), out=a.get("out", False))
        elif a["kind"] == "grocery":
            for item, n in W.GROCERY.items():
                p.inv[item] = p.inv.get(item, 0) + n
            self.note(p, "You bought groceries: enough for about six home-cooked servings, plus some fruit.", recent=False)
        elif a["kind"] == "cook":
            self.cooked.append((p, a))  # the meal starts after everyone's step (logic-3)
        elif a["kind"] == "exercise" and p.ex_mood:
            self.mood_change(p, p.ex_mood, EXERCISE_NOUN[a["what"]])
            p.ex_mood = 0
        elif a.get("busy") and a["place"] == "out":
            self.note(p, f"You finished: {a['what']}.", recent=False)
        if a["place"] == "out" or a["kind"] == "help" and p.loc != p.room:
            self.move(p, COMMON)
        if a.get("jid") is not None:
            self.pending_closings.append(a["jid"])

    def after_cooking(self, p, a):
        """The food is ready: a shared meal if the invitation was accepted, otherwise the cook eats (C17)."""
        q, inv, dish = self.other(p), a.get("invite"), a["dish"]
        own = a["use"] != "servings"
        if inv and inv["answer"] is None:
            inv["answer"] = "no_response"
            self.log("reply", invite=inv["id"], who=q.name, accepted=None)
        if inv and inv["answer"] is True:
            if self.available(q):
                self.joint(p, q, "eat", {p.name: f"eat the {dish} you made", q.name: f"eat the {dish} {p.name} made"},
                           TICK, COMMON, dish=dish, cook=p.name,
                           sources={p.name: "own" if own else p.name, q.name: "offered" if own else p.name})
                return
            self.log("shared_meal_missed", who=p.name, dish=dish, why=f"{q.name} not home and free")
        if a["servings"] == 2:
            p.inv[f"leftover {dish}"] = p.inv.get(f"leftover {dish}", 0) + 1
        self.start(p, "eat", f"eat {dish}", TICK, COMMON, dish=dish, source="own" if own else p.name, cook=p.name)

    def joint(self, a, b, kind, whats, seconds, place, sources=None, **extra):
        self.n_conv += 1
        jid = f"j{self.n_conv}"
        for p in (a, b):
            self.stop(p, "switched")
        for p in (a, b):  # they go together, so neither hears the other leave or come in
            if p.loc != place:
                self.log("move", who=p.name, frm=p.loc, to=place)
                p.loc = place
        self.joints[jid] = {"people": (a.name, b.name), "whats": whats, "lines": [], "talked": False, "chance": self.s}
        for p, q in ((a, b), (b, a)):
            self.start(p, kind, whats[p.name], seconds, place, joint=q.name, jid=jid, **extra)
            if sources:
                p.activity["source"] = sources[p.name]
        self.log("joint", jid=jid, kind=kind, what=whats[a.name], people=[a.name, b.name])
        return jid

    def joint_conv(self, jid):
        j = self.joints[jid]
        return {"id": jid, "people": j["people"], "kind": "joint", "lines": j["lines"], "count": 0, "empty": 0,
                "invite": None, "whats": j["whats"], "clock": 0.0}

    # ---------- menus and decisions
    def menu(self, p, allow_go=True):
        opts = []

        def add(action_, label_, **data):
            opts.append((action_, label_, data))
        q = self.other(p)
        if p.activity and p.activity["kind"] != "sleep":
            add("continue", f"keep {self.doing(p, own=True)}")
        if p.loc == "out":
            return opts or [("continue", "keep doing what you are doing", {})]
        free = self.free(q)
        share = lambda ticks: free and (self.together(p, q) or ticks >= 2)  # a text answer needs prep time (C17)
        for item, n in sorted(p.inv.items()):
            if n <= 0:
                continue
            if item.startswith("leftover "):
                dish = item[9:]
                src = "own" if dish in W.BROUGHT[p.name] else p.name
                add("eat", f"{item}{self.memo(p, dish, src)}", dish=dish, source=src, ticks=1, item=item, cook=p.name)
            elif item.endswith(" (delivered)"):
                dish = item[:-12]
                add("eat", f"the {dish} that was delivered{self.memo(p, dish, 'delivery')}", dish=dish,
                    source="delivery", ticks=1, item=item)
            elif " from " in item:  # offered by the other: tastes as it did to them, or like bought food (C18)
                dish, giver = item.split(" from ")
                kind = W.FOOD[dish][0]
                src = {"delivery": "delivery", "cook": giver}.get(kind, "offered")
                add("eat", f"the {item}{self.memo(p, dish, src)}", dish=dish, source=src, ticks=1, item=item,
                    cook=giver if kind == "cook" else None)
            elif W.FOOD.get(item, ("",))[0] == "own":
                ticks = W.FOOD[item][2]
                add("eat", f"{item} (which you brought)", dish=item, source="own", ticks=ticks)
                if n >= 2 and share(ticks):
                    add("cook", f"{item} for you and {q.name} (which you brought)", dish=item, ticks=ticks, both=True,
                        use=item)
        servings = p.inv.get("servings", 0)
        for dish, (kind, _, ticks) in W.FOOD.items():
            if kind == "cook" and servings >= 1:
                note = (" (a recipe you know)" if dish in W.KNOWN_RECIPES[p.name] else " (you have never made it)") \
                    + self.memo(p, dish, p.name)
                add("cook", f"{dish} for yourself{note}", dish=dish, ticks=ticks, both=False, use="servings")
                if servings >= 2 and share(ticks):
                    add("cook", f"{dish} for you and {q.name}{note}", dish=dish, ticks=ticks, both=True, use="servings")
            elif kind == "delivery":
                add("order", f"{dish} for yourself ({W.PRICES['delivery']}){self.memo(p, dish, 'delivery')}",
                    dish=dish, both=False)
                if free:
                    add("order", f"{dish} for you and {q.name}", dish=dish, both=True)
            elif kind == "out":
                add("eat_out", f"{dish} ({dur(ticks * TICK)}, {W.PRICES['out']}){self.memo(p, dish, dish)}",
                    dish=dish, ticks=ticks)
        add("grocery", f"the store ten minutes away (about 1.5 hours, {W.PRICES['grocery']})")
        for ex, (ticks, _, _, place) in W.EXERCISE.items():
            if ex != "go to the climbing gym" or p.name in W.CLIMBERS:
                add("exercise", f"{ex} ({dur(ticks * TICK)})", what=ex)
        if p.unpack > 0:
            add("unpack", f"your boxes in your room ({dur(p.unpack)} left)")
        for desc, place, ticks, noisy in W.FREE_TIME[p.name]:
            if (place == COMMON) == (p.loc == COMMON) and p.loc in (COMMON, p.room):
                add("rest", desc, what=desc, ticks=ticks, noisy=noisy, place=p.loc)
        if self.can_sleep(p) and not self.night_time():
            add("nap", "until you wake up on your own")
            add("nap", "with an alarm at HH:MM (write the time)", when="alarm")
        if allow_go:
            for place in (p.room, COMMON):
                if p.loc != place:
                    add("go", f"to {self.where(p, place)}", place=place)
            add("go", "out for a walk alone (about an hour)", place="out")
        if q.arrived and not q.asleep:
            couple = self.couple["status"] == "couple"
            acts = [("eat together at home", "eat", 1, COMMON, None),
                    ("go grocery shopping together", "grocery", 3, "out", None),
                    ("take a walk together", "walk", 2, "out", None),
                    ("cuddle on the couch and watch something" if couple else "watch something together on the TV",
                     "watch", 3, COMMON, None)]
            acts += [(f"go out on a date at {place}" if couple else f"eat together at {place}", "eat_out",
                      W.FOOD[place][2], "out", place) for place, (kind, _, _) in W.FOOD.items() if kind == "out"]
            if couple:
                acts.append(("spend the evening together in your room", "hang", 3, p.room, None))
            if q.unpack > 0:
                acts.append((f"help {q.name} unpack", "help", 2, q.room, None))
            hint = "write the time" + ("; add 'tomorrow' for tomorrow" if self.day < self.days[-1] else "")
            for label, kind, ticks, place, dish in acts:
                if self.asked_lately(p, kind, label):
                    continue
                ask = f"offer to {label}" if kind == "help" else f"{q.name} to {label}"
                data = dict(kind=kind, label=label, ticks=ticks, place=place, dish=dish)
                if free:
                    add("invite", f"{ask} now", when=None, **data)
                add("invite", f"{ask} at HH:MM ({hint})", when="later", **data)
        if self.can_sleep(p) and self.night_time():
            add("sleep", "go to bed now")
        if q.arrived:  # face to face when together, otherwise by text
            if self.couple["status"] == "couple":
                add("sweet", f"say something sweet to {q.name} (write it in SAY)")
                add("thoughtful", f"leave {q.name} a sweet note")
                if self.together(p, q):
                    add("thoughtful", f"make {q.name} a cup of tea")
                add("bring_up", f"tell {q.name} something that bothers you (write it in SAY)")
                add("apologize", f"apologize to {q.name} (write it in SAY)")
                if self.together(p, q):
                    add("affection", f"show {q.name} some affection, like a hug or a kiss")
                add("end_relationship", f"end the relationship with {q.name} (write what you tell them in SAY)")
            else:
                add("get_back_together", f"ask {q.name} to get back together (write it in SAY)")
        return opts

    def asked_lately(self, p, kind, label):
        """p already made this invitation: it is still unanswered, was made in the last hour, or was accepted in the
        last two hours (couple pilot round 1: 46% of invitations repeated one from the last three hours)."""
        return any(i["from"] == p.name and i["kind"] == kind and i["label"] == label and
                   (i["answer"] is None or self.s - i["sent"] < 3600 or i["answer"] is True and self.s - i["sent"] < 7200)
                   for i in self.invites)

    def memo(self, p, dish, source):
        v = p.verdicts.get((dish, source))
        return {"good": " (you liked it before)", "bad": " (you didn't like it before)", "okay": " (it was okay before)"}.get(v, "")

    def quick(self, p):
        if not self.home(p):
            return []
        q = self.other(p)
        out = ["drink water"] + [f"drink {d}" for d in ("coffee", "tea") if p.inv.get(d, 0) > 0] + ["use the bathroom"]
        out += [f"eat a snack: {s}" for s in ("crackers", "granola bar", "fruit") if p.inv.get(s, 0) > 0]
        if self.together(p, q):
            out += [f"offer {i} to {q.name}" for i, n in sorted(p.inv.items())
                    if n > 0 and i != "servings" and " from " not in i and self.s - p.offered.get(i, -DAY) >= 2 * 3600]
        return out

    def pick(self, text, labels):
        t, low = norm(text), [norm(lab) for lab in labels]
        if not t:
            return None
        for i, lab in enumerate(low):
            if t == lab:
                return i
        for i, lab in enumerate(low):
            if len(t) > 3 and (lab.startswith(t) or t.startswith(lab)):
                return i
        close = difflib.get_close_matches(t, low, n=1, cutoff=0.6)
        return low.index(close[0]) if close else None

    def pick_quick(self, text, quick):
        """ALSO must name an option, or its last words ('water'); anything else is dropped (C26)."""
        t = norm(text)
        return next((q for q in quick if t and (norm(q) == t or norm(q).endswith(" " + t))), None)

    def later(self, m, detail):
        """A written time -> an absolute time later than now, today or (with 'tomorrow') tomorrow; else None."""
        hm = clock_of(m)
        if hm is None:
            return None
        h, mm = hm
        day = self.day + ("tomorrow" in detail.lower())
        s = secs(day, f"{h:02d}:{mm:02d}")
        return s if "06:00" <= f"{h:02d}:{mm:02d}" <= "23:00" and day <= self.days[-1] and s > self.s else None

    def alarm_at(self, hm):
        """An alarm clock time -> its next occurrence after now."""
        if hm is None:
            return None
        s = self.s - self.s % DAY + hm[0] * 3600 + hm[1] * 60
        return s if s > self.s else s + DAY

    def decision_check(self, p, opts, quick):
        def check(v):
            acts = [o for o in opts if o[0] == v["action"]]
            if not acts:
                return None, f"ACTION must be one of: {', '.join(dict.fromkeys(o[0] for o in opts))}"
            timed = TIME.search(v["detail"].lower())
            if v["action"] in ("invite", "nap"):  # a written time means a later invitation or an alarm (logic-2)
                acts = [o for o in acts if (o[2].get("when") is not None) == bool(timed)] or acts
            i = self.pick(v["detail"], [o[1] for o in acts]) if v["detail"] or len(acts) > 1 else 0
            if i is None:
                return None, f"DETAIL must be one of the options listed for {v['action']}"
            v["option"] = acts[i]
            if v["action"] in NEEDS_SAY and not v["say"]:
                return None, "write what you say to them in SAY"
            if acts[i][2].get("when") == "alarm":
                v["alarm"] = self.alarm_at(clock_of(timed))
                if v["alarm"] is None:
                    return None, "write the alarm time as HH:MM"
            if acts[i][2].get("when") == "later":
                v["when"] = self.later(timed, v["detail"])
                if v["when"] is None:
                    days = ", today or tomorrow (write 'tomorrow')" if self.day < self.days[-1] else ", today"
                    return None, f"write a time as HH:MM later than now, between 06:00 and 23:00{days}"
            also = v["also"] or ""
            none = norm(also) in ("", "none", "nothing")  # also '(nothing right now)', copied from an empty list
            v["also"] = None if none else self.pick_quick(also, quick)
            if not none and v["also"] is None:
                self.log("also_invalid", who=p.name, text=also)
            return v, None
        return check

    def query(self, p):
        """What a decision retrieves on: the latest things that happened, the current plan item, the body."""
        item = next((x["label"] for x in p.plan if x["start"] <= self.s < x["end"]), "")
        return " ".join(p.recent[-3:] + [item, self.body(p)])

    def decide(self, ps, allow_go=True):
        """Decision prompts for ps (same snapshot); returns [(person, choice)] with choice = parsed + option."""
        mems = yield from self.recall([(p, self.query(p)) for p in ps])
        reqs = []
        for p, m in zip(ps, mems):
            opts, quick = self.menu(p, allow_go), self.quick(p)
            grouped = {}
            for action, label, _ in opts:
                grouped.setdefault(action, []).append(label)
            rng = self.rng("menu", self.s, p.name)  # options within an action and the ALSO list: a fresh order
            for labels in grouped.values():
                rng.shuffle(labels)
            quick = rng.sample(quick, len(quick))
            fallback = {"thought": "", "action": "continue" if p.activity else "rest", "detail": "", "say": "",
                        "takes": None, "also": None, "message": "",
                        "option": next((o for o in opts if o[0] == "continue"),
                                       ("rest", "sit for a while", {"what": "sit for a while", "ticks": 1}))}
            reqs.append({"who": p.name, "kind": "decision", "check": self.decision_check(p, opts, quick),
                         "fallback": fallback,
                         "prompt": P.decision(self.ctx(p, m), list(grouped.items()), quick,
                                              [p.other, W.FAMILY.get(p.name, ("", "", "your family"))[2]],
                                              speech=not self.control)})
            if p.need:  # the hourly repeat counts from any prompt that showed the need, busy or not
                p.last_need = self.s
            p.last_decision, p.news, p.ping, p.ended, p.need = self.s, False, False, False, False
            p.recent = []
        results, _ = yield from self.ask(reqs)
        for p, v in zip(ps, results):
            if v["thought"]:
                self.note(p, f"(what you privately thought) {v['thought']}", recent=False, kind="thought")
            self.log("decision", who=p.name, thought=v["thought"], action=v["option"][0], detail=v["option"][1],
                     say=v["say"], takes=v["takes"], also=v["also"], message=v["message"])
            self.follow_plan(p, v["option"])
        return list(zip(ps, results))

    def follow_plan(self, p, option):
        """A choice made while a plan item is due: following it marks it done; anything else is a deviation. Moving
        within the apartment is not yet a choice (the item may need another room), so the decision after the move
        judges it."""
        action, item, p.plan_due = option[0], p.plan_due, None
        if not item:
            return
        if action == "go" and option[2]["place"] != "out":
            p.plan_due = item
            return
        planned = PLAN_ACTIONS.get(item["activity"])
        kept = (planned in (action, None) or planned == "eat" and action in FOOD_ACTIONS) and action != "continue"
        item["status"] = "started" if kept else "missed"
        self.log("plan_item", who=p.name, label=item["label"], kept=kept, chose=action)
        if not kept:
            p.replan_due = True

    def wants_prompt(self, p):
        """C19: at most one decision a step; C04: someone out is prompted only by a message or invitation; presence
        changes wake at most once per refractory period; an idle character is asked again after a while."""
        if not self.awake(p) or self.talking(p) or self.on_call(p) or p.last_decision == self.s:
            return False
        a = p.activity or {}
        if p.loc == "out":
            return p.ping
        if p.plan_due:
            return True
        if a.get("busy") or a.get("jid"):
            return p.ping or p.need
        if p.ping or p.ended or p.need:
            return True
        if p.news and self.s - p.last_presence >= W.PRESENCE_REFRACTORY and self.s - p.last_decision >= W.DECISION_GAP:
            p.last_presence = self.s
            return True
        return not a and self.s - p.last_decision >= W.IDLE_REPROMPT

    # ---------- resolving actions
    def resolve(self, choices, order):
        """ALSO first, then main actions, in the seeded order (C01). Returns conversation openers and the characters
        who moved within the apartment (asked once more what they do there)."""
        openers, goers = [], []
        by = {p.name: (p, v) for p, v in choices}
        for name in order:
            if name in by and by[name][1]["also"]:
                self.also(*by[name])
        for name in order:
            if name not in by:
                continue
            p, v = by[name]
            action, _, data = v["option"]
            was = self.together(p, self.other(p))
            text = self.roommate_text(p, v["message"])
            if action == "invite" and text and not was and not v["say"]:
                v = v | {"say": text}  # an invitation and a text about it to the same person are one text (v1 s2)
            else:
                self.send(p, v["message"])
            if action == "invite":
                self.invite(p, v, data, openers)
                continue
            if action in COUPLE_ACTS:
                self.couple_act(p, action, v, openers)
                continue
            if action == "go":
                self.stop(p, "left")
                if data["place"] == "out":
                    self.start(p, "walk", "take a walk alone", 2 * TICK, "out")
                else:
                    self.move(p, data["place"])
                    self.note(p, f"You went to {self.where(p, data['place'])}.", recent=False)
                    goers.append(p)
            elif self.same_activity(p, action, data):  # choosing what one is already doing goes on with it
                self.log("same_as_current", who=p.name, action=action)
            else:
                self.act(p, action, data, v)
            self.speak(p, v, was, openers)
        return openers, goers

    def couple_act(self, p, action, v, openers):
        """The couple's own steps (couple pilot). The words go face to face or by text; the body and mood at the
        moment are logged, to see whether a bad moment makes friction more likely (user, 2026-10-10)."""
        q = self.other(p)
        together = self.together(p, q)
        self.log("couple_act", who=p.name, act=action, say=v["say"], together=together, mood=round(p.mood, 1),
                 energy=round(p.energy, 1), hunger=round(max(0.0, p.hunger), 1), sleepiness=round(self.sleepiness(p), 1),
                 other_mood=round(q.mood, 1))
        inv = None
        if action == "affection":
            self.note(p, f"You showed {q.name} some affection.", recent=False)
            self.hear(q, f"{p.name} gave you a hug and a kiss.")
        elif action == "thoughtful":
            tea = "tea" in v["option"][1]
            self.note(p, f"You {'made' if tea else 'left'} {q.name} {'a cup of tea' if tea else 'a sweet note'}.", recent=False)
            self.hear(q, f"{p.name} {'made you a cup of tea' if tea else 'left you a sweet note'}.")
        elif action == "end_relationship":
            self.couple.update(status="ex", ended_by=p.name, at=self.s)
            self.log("breakup", who=p.name)
            self.note(p, f"You ended the relationship with {q.name}.", recent=False)
        elif action == "get_back_together":
            inv = self.make_invite(p, "couple", f"get back together", f"get back together with {p.name}", 0, COMMON, None)
        if not v["say"]:
            return
        if together:
            openers.append((p, v["say"], inv, self.takes(p, v["say"], v.get("takes"))))
        else:
            self.send(p, f"{q.name}, {v['say']}", inv)
        if action == "end_relationship" and not together:
            self.hear(q, f"{p.name} ended the relationship with you by text.")

    def same_activity(self, p, action, data):
        """The option names the activity p is already doing (couple pilot: 'cook chili' chosen six times in two hours
        restarted the pot and re-sent the invitation each time)."""
        a = p.activity or {}
        if action in ("cook", "eat"):
            return a.get("kind") == action and a.get("dish") == data.get("dish")
        if action in ("rest", "exercise"):
            return a.get("kind") in ("rest", "watch", "exercise") and a.get("what") == data.get("what")
        return action in ("unpack", "grocery") and a.get("kind") == action

    def speak(self, p, v, was, openers):
        """A SAY that goes with an action (C23a, e): it opens a conversation if the other is still here, is a
        parting line if the speaker has just left them, and is unheard otherwise."""
        say = v["say"]
        if not say:
            return
        q = self.other(p)
        takes = self.takes(p, say, v.get("takes"))
        if self.together(p, q):
            openers.append((p, say, None, takes))
        elif was:
            self.note(p, f'You said "{say}" as you left.', recent=False)
            self.hear(q, f'{p.name}, as they left: "{say}"')
            self.log("utterance", who=p.name, to=q.name, conv=None, kind="parting", inner="", say=say, cont=False,
                     takes=takes)
        else:
            self.note(p, f'You said "{say}", but {q.name} wasn\'t there to hear it.', recent=False)
            self.log("unheard", who=p.name, say=say)

    def takes(self, p, say, raw):
        """Speaking time: the character's own estimate, kept within 0.5x-2x of the word-count time (170 wpm)."""
        base = max(0.6, len(say.split()) / W.SPEECH_WPS)
        lo, hi = W.TAKES_BOUNDS
        applied = base if raw is None else min(hi * base, max(lo * base, raw))
        self.log("takes", who=p.name, raw=raw, words=len(say.split()), applied=round(applied, 2))
        return applied

    def also(self, p, v):
        a, q = v["also"], self.other(p)
        if a.startswith("drink "):
            self.drink(p, a[6:])
        elif a == "use the bathroom":
            self.bathroom(p)
        elif a.startswith("eat a snack: "):
            item = a[13:]
            p.inv[item] -= 1
            p.hunger -= W.FOOD[item][1]
            p.last_ate = (item, self.s)
            self.log("snack", who=p.name, item=item)
        elif a.startswith("offer "):
            item = a[6:].rsplit(" to ", 1)[0]
            p.inv[item] -= 1
            base = item.removeprefix("leftover ").removesuffix(" (delivered)")
            gift = item if item in W.DRINKS or W.FOOD.get(item, ("",))[0] == "snack" else f"{base} from {p.name}"
            q.inv[gift] = q.inv.get(gift, 0) + 1
            self.log("offer", who=p.name, to=q.name, item=item)
            p.offered[item] = self.s
            self.note(p, f"You offered {q.name} some of your {base}.", recent=False)
            self.hear(q, f"{p.name} offered you some {base}; it's yours now if you want it.")

    def act(self, p, action, data, v, seconds=None):
        """seconds: a plan item's own length, used only for activities whose length is a choice (free time,
        unpacking, a nap); cooking, meals, shopping and exercise keep their program durations."""
        if action == "continue":
            return
        if action in ("eat", "cook"):  # this step's ALSO may have given the food away (C01: blocked at resolution)
            item, n = (data.get("item", data["dish"]), 1) if action == "eat" else (data["use"], 2 if data["both"] else 1)
            if p.inv.get(item, 0) < n:
                self.log("blocked", who=p.name, action=action, reason=f"no {item} left")
                return
        if action == "eat":  # home meals are eaten at the table (C02)
            p.inv[data.get("item", data["dish"])] -= 1
            self.start(p, "eat", f"eat {data['dish']}", data["ticks"] * TICK, COMMON, dish=data["dish"],
                       source=data["source"], cook=data.get("cook"))
        elif action == "cook":
            n = 2 if data["both"] else 1
            p.inv[data["use"]] -= n
            self.start(p, "cook", f"cook {data['dish']}", data["ticks"] * TICK, COMMON, dish=data["dish"], servings=n,
                       use=data["use"], noisy=True)
            if data["both"]:
                d = data["dish"]
                inv = self.make_invite(p, "eat", f"share the {d} you are making", f"have some of the {d} {p.name} is making",
                                       TICK, COMMON, None, expires=self.s + data["ticks"] * TICK, dish=d, cooked=True)
                p.activity["invite"] = inv
                self.deliver_invite(p, inv, v["say"] or f"I'm making {d}, want some?")
                v["say"] = ""
        elif action == "order":
            n = 2 if data["both"] else 1
            d, inv = data["dish"], None
            if data["both"]:
                inv = self.make_invite(p, "eat", f"share the {d} you ordered", f"share the {d} {p.name} ordered", TICK,
                                       COMMON, None, expires=self.s + W.INVITE_EXPIRY, dish=d, delivered=True)
            self.deliveries.append({"who": p.name, "dish": d, "n": n, "s": self.s + W.DELIVERY, "invite": inv and inv["id"]})
            self.log("order", who=p.name, dish=d, n=n)
            self.note(p, f"You ordered {d}{' for both of you' if n == 2 else ''}; it should arrive in about half an hour.",
                      recent=False)
            if inv:
                self.deliver_invite(p, inv, v["say"] or f"I'm ordering {d} for both of us, want some?")
                v["say"] = ""
        elif action == "eat_out":
            self.start(p, "eat", f"eat at {data['dish']}", data["ticks"] * TICK, "out", dish=data["dish"],
                       source=data["dish"], out=True)
        elif action == "grocery":
            self.start(p, "grocery", "go grocery shopping", 3 * TICK, "out")
        elif action == "exercise":
            ticks, active, extra, place = W.EXERCISE[data["what"]]
            self.start(p, "exercise", data["what"], ticks * TICK, p.room if place == "room" else "out",
                       active=active * TICK, extra=extra)
        elif action == "unpack":
            self.start(p, "unpack", "unpack", min(p.unpack, seconds or 2 * TICK), p.room)
        elif action == "rest":
            self.start(p, "watch" if "TV" in data["what"] or "show" in data["what"] else "rest", data["what"],
                       seconds or data["ticks"] * TICK, data.get("place", p.loc), noisy=data.get("noisy", False))
        elif action == "nap":  # a planned nap ends with its plan item, as if an alarm were set for then
            self.go_to_bed(p, night=False, alarm=v.get("alarm") or (self.s + seconds if seconds else None))
        elif action == "sleep":
            self.go_to_bed(p, night=True)

    def go_to_bed(self, p, night, alarm=None):
        """Night sleep lasts the person's sleep need (the alarm is set in the nightly call); a nap lasts until the
        sleep pressure is gone, or until its alarm."""
        self.stop(p, "bed")
        self.move(p, p.room)
        p.asleep, p.night, p.alarm = True, night, alarm
        p.activity = {"kind": "sleep", "what": "sleep", "start": self.s, "end": self.s, "place": p.room}
        p.bed = (self.s, p.mood, p.hunger, p.thirst)
        if not night:
            own = self.s + min(W.NAP_MAX, max(1800, math.ceil(p.sp / W.SP_RECOVER * 3600 / STEP) * STEP))
            p.wake_s = min(own, alarm) if alarm else own
        self.log("sleep", who=p.name, night=night, sleepiness=round(self.sleepiness(p), 1),
                 alarm=self.stamp(alarm) if alarm else None)
        q = self.other(p)
        if self.awake(q) and self.home(q):
            self.hear(q, f"{p.name} has gone to bed." if night else f"{p.name} went to take a nap.")
        self.going_to_bed.append(p)

    # ---------- invitations, messages, plans
    def make_invite(self, p, kind, label, their, seconds, place, when, expires=None, **extra):
        """label is the inviter's wording; their is the invitee's (prompts.turn ACCEPT line, plan line)."""
        self.n_inv += 1
        inv = {"id": self.n_inv, "from": p.name, "to": p.other, "kind": kind, "label": label, "their": their,
               "seconds": seconds, "place": place, "when": when, "answer": None,
               "expires": expires or self.s + W.INVITE_EXPIRY, "sent": self.s} | extra
        self.invites.append(inv)
        self.log("invite", **{k: v for k, v in inv.items() if k != "answer"})
        return inv

    def invite(self, p, v, data, openers):
        q = self.other(p)
        when = v.get("when")
        if when is None and not self.free(q):
            self.log("blocked", who=p.name, action="invite", reason=f"{q.name} is no longer home and free")
            return
        if when is not None and any(i["from"] == p.name and i["kind"] == data["kind"] and i["when"] == when
                                    and i["answer"] in (None, True) for i in self.invites):
            self.log("repeat_invite", who=p.name, kind=data["kind"], when=self.stamp(when))
            self.note(p, f"You had already asked {q.name} to {data['label']} at {self.stamp(when)}.")
            return
        crossed = next((i for i in self.invites if i["from"] == q.name and i["answer"] is None and i["sent"] == self.s
                        and not i.get("cooked") and not i.get("delivered")), None)
        their = (f"let {p.name} help you unpack" if data["kind"] == "help" else
                 f"spend the evening together in {p.name}'s room" if data["kind"] == "hang" else data["label"])
        inv = self.make_invite(p, data["kind"], data["label"], their, data["ticks"] * TICK, data["place"], when,
                               dish=data["dish"])
        if crossed:  # both invited in the same step; q came first in the order
            if (crossed["kind"], crossed["label"], crossed["when"]) == (inv["kind"], inv["label"], inv["when"]):
                inv["answer"] = "merged"
                self.answer(crossed, True, p.name)
                self.note(p, f"You and {q.name} suggested the same thing at the same moment, so it's agreed.")
            else:
                inv["answer"] = "crossed"
                self.log("crossed", who=p.name, invite=inv["id"])
                self.note(p, f"You were about to ask {q.name} to {inv['label']}, but {q.name} asked you something first.")
            return
        at_ = f" at {self.stamp(when)}" if when is not None else ""
        text = v["say"] or (f"Want a hand unpacking{at_}?" if data["kind"] == "help"
                            else f"Do you want to {data['label']}{at_}?")
        if self.together(p, q):
            openers.append((p, text, inv, self.takes(p, text, v.get("takes") if v["say"] else None)))
        else:
            self.send(p, f"{q.name}, {text}", inv)

    def deliver_invite(self, p, inv, text):
        if self.together(p, self.other(p)):
            self.pending_openers.append((p, text, inv, self.takes(p, text, None)))
        else:
            self.send(p, f"{p.other}, {text}", inv)

    def answer(self, inv, yes, who):
        inv["answer"] = bool(yes)
        self.log("reply", invite=inv["id"], who=who, accepted=bool(yes))
        if not yes:
            self.lately_add(self.p[inv["from"]], f"{who} turned down your invitation to {inv['label']}")
        if inv["kind"] == "couple":  # getting back together needs both
            if yes and self.couple["status"] == "ex":
                self.couple.update(status="couple", since=f"{W.DAY_NAME[self.day]}, {hhmm(self.s)}", ended_by=None, at=None)
                self.log("reunited", who=who, asked=inv["from"])
            return
        if not yes or inv.get("cooked"):
            return  # cook-for-both: the shared meal starts when the cooking ends
        if inv.get("delivered"):
            if inv.get("arrived"):
                self.shares.append(inv)  # the food came before the answer: share it at the next step (C17)
            return
        s = max(inv["when"], self.s + STEP) if inv["when"] is not None else self.s + STEP
        labels = {inv["from"]: inv["label"], inv["to"]: inv["their"]}
        if hhmm(s) > "23:00" or day_of(s) != day_of(self.s) and inv["when"] is None:
            self.log("plan_missed", invite=inv["id"], label=inv["label"], why="too late in the day")
            return
        plan = {"t": s, "people": (inv["from"], inv["to"]), "labels": labels, "kind": inv["kind"],
                "seconds": inv["seconds"], "place": inv["place"], "dish": inv.get("dish"), "invite": inv["id"],
                "fired": False}
        self.plans.append(plan)
        for name in plan["people"]:  # the agreed item enters both plans; model items overlapping it are cut
            p = self.p[name]
            self.fit(p, [{"start": s, "end": s + inv["seconds"], "activity": inv["kind"], "label": labels[name],
                          "kind": "agreed", "status": "pending"}])

    def roommate_text(self, p, message):
        """The text of a MESSAGE line addressed to the roommate ('<name>, <text>', or ':' or '-'), else None."""
        if not message or message.lower().strip(" .") in ("none", "no", "n/a"):
            return None
        m = re.match(rf"\s*(?:to\s+)?{re.escape(p.other)}\b\s*[,:\-–]?\s*(.+)", message, re.I | re.S)
        return m.group(1).strip().strip('"') if m else None

    def send(self, p, message, inv=None):
        """MESSAGE line: '<name>, <text>' (or ':' or '-'). Texts to the roommate are answered in a text thread. A text
        that repeats one this person sent the roommate in the last 12 hours is not sent again (v1 s2 sent the same
        text twice an hour apart); invitations are exempt, their wording is the program's."""
        if not message or message.lower().strip(" .") in ("none", "no", "n/a"):
            return
        text = self.roommate_text(p, message)
        if text is not None:
            words = re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()
            if inv is None and any(self.s - s0 < 12 * 3600 and difflib.SequenceMatcher(None, w0, words).ratio() >= 0.9
                                   for s0, w0 in p.sent):
                self.log("repeat_message", who=p.name, text=text)
                return
            p.sent.append((self.s, words))
            conv = self.thread
            if conv:  # it prompts the reader only if it carries an invitation (deliver_messages)
                conv["lines"].append((p.name, text, "", 0))
                conv["count"] += 1
            self.outbox.append({"from": p.name, "to": p.other, "text": text, "invite": inv, "conv": conv,
                                "final": False, "at": self.s, "accept": None})
            self.note(p, f'You texted {p.other}: "{text}"', recent=False)
            return
        fam = re.match(r"\s*(?:to\s+)?([^,:\-–]+?)\s*[,:\-–]\s*(.+)", message, re.S)
        to, text = (fam.group(1).strip(), fam.group(2).strip()) if fam else ("your family", message.strip())
        self.log("message_family", who=p.name, to=to, text=text)
        self.note(p, f'You texted {to}: "{text}"', recent=False)

    def deliver_messages(self):
        """Texts whose send time has come. A reply's ACCEPT takes effect when it arrives (code review); a final text
        (its sender said CONTINUE: no) opens no thread."""
        due, self.outbox = [m for m in self.outbox if m["at"] <= self.s], [m for m in self.outbox if m["at"] > self.s]
        for m in due:
            q = self.p[m["to"]]
            self.log("message", who=m["from"], to=m["to"], text=m["text"], invite=m["invite"]["id"] if m["invite"] else None,
                     final=m["final"])
            if m["accept"] is not None:
                inv = m["accept"][0]
                if inv["answer"] is None:
                    self.answer(inv, m["accept"][1], m["from"])
                else:
                    self.log("reply_too_late", invite=inv["id"], who=m["from"])
            if not self.awake(q):
                q.unread.append(m)
                continue
            # a text that starts a thread or carries an invitation prompts the reader; replies in a thread are
            # answered in the thread, so they do not also prompt a decision each time
            if m.get("wait", 0) >= 60:
                self.lately_add(q, f"{m['from']} took {dur(m['wait'] * 60)} to text you back")
            self.hear(q, f'{m["from"]} texted you: "{m["text"]}"',
                      ping=not m["final"] and (m["conv"] is None or m["invite"] is not None))
            if m["final"]:
                continue
            conv = m["conv"]
            if conv is None:
                conv = self.thread = self.new_conv((m["from"], m["to"]), "text")
                conv["lines"].append((m["from"], m["text"], "", 0))
            conv["invite"] = m["invite"] or conv["invite"]
            q.inbox.append(conv)

    def new_conv(self, people, kind):
        self.n_conv += 1
        return {"id": f"c{self.n_conv}", "people": people, "kind": kind, "lines": [], "count": 0, "empty": 0,
                "invite": None, "clock": 0.0}

    # ---------- conversations (generated as a whole, as in the town; the clock comes from the characters)
    def converse(self, conv, first, opening=False):
        """Run turns until the conversation ends. Face to face, each turn adds the speaker's PAUSE and TAKES to the
        conversation's clock; a text turn sends its reply REPLY_IN minutes later."""
        speaker = first
        while True:
            listener = self.other(speaker)
            inv = conv["invite"]
            ask_accept = inv is not None and inv["to"] == speaker.name and inv["answer"] is None
            invite_text = (inv["their"] + (f" at {self.stamp(inv['when'])}" if inv["when"] is not None else "")
                           if ask_accept else None)
            last = " ".join(t for _, t, _, _ in conv["lines"][-2:])
            (mems,) = yield from self.recall([(speaker, f"{listener.name} {last}")])
            mode = "text" if conv["kind"] == "text" else "opening" if opening else "turn"
            prompt = P.turn(self.ctx(speaker, mems), listener.name, self.view(conv["lines"], speaker),
                            "face" if mode == "turn" else mode, speech=not self.control, invite=invite_text,
                            opening=ing(conv["whats"][speaker.name]) if opening else None)

            def check(v, ask_accept=ask_accept):
                return (None, "ACCEPT must be yes or no") if ask_accept and v["accept"] not in ("y", "n") else (v, None)
            (v,), _ = yield from self.ask([{"who": speaker.name, "kind": mode, "prompt": prompt, "check": check,
                                            "fallback": {"inner": "", "say": "", "accept": "", "continue": False,
                                                         "pause": None, "takes": None, "reply_in": None}}])
            opening = False
            say = "" if v["say"].lower().strip(" .()") in ("", "nothing", "none", "says nothing") else v["say"]
            pause = 0.0 if mode != "turn" else min(W.PAUSE_MAX, max(0.0, v["pause"] if v["pause"] is not None else 0.3))
            takes = self.takes(speaker, say, v["takes"]) if say and mode != "text" else 0.0
            conv["clock"] += pause + takes
            conv["lines"].append((speaker.name, say, v["inner"], pause))
            conv["count"] += 1
            self.n_utt += 1
            conv["empty"] = 0 if say else conv["empty"] + 1
            accepted = v["accept"] in ("y", "n") and ask_accept
            if say and mode == "text":
                wait = min(W.REPLY_MAX_MIN, max(0.0, v["reply_in"] or 0.0))
                self.note(speaker, f'You texted {listener.name}: "{say}"')
                last = not v["continue"] or conv["count"] >= W.CAP_TALK
                if last and self.thread is conv:
                    self.thread = None
                self.outbox.append({"from": speaker.name, "to": listener.name, "text": say, "invite": None, "wait": wait,
                                    "conv": None if last else conv, "final": last,
                                    "at": self.s + math.ceil(wait * 60 / STEP) * STEP,
                                    "accept": (inv, v["accept"] == "y") if accepted else None})
                self.log("reply_in", who=speaker.name, raw=v["reply_in"], minutes=wait)
            elif accepted and mode != "text":  # an empty text is no reply, whatever its ACCEPT says
                self.answer(inv, v["accept"] == "y", speaker.name)
            self.log("utterance", who=speaker.name, to=listener.name, conv=conv["id"], kind=conv["kind"],
                     inner=v["inner"], say=say, cont=v["continue"], pause_raw=v["pause"], pause=pause, takes=takes,
                     clock=round(conv["clock"], 2))
            yield from self.rate(speaker, listener, conv)
            if mode == "text":
                return
            if not v["continue"] or conv["empty"] >= 2 or conv["count"] >= W.CAP_TALK:
                return
            speaker = listener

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

    def finish_conversation(self, conv):
        """After a face-to-face talk: both are busy talking for its length; each remembers it as one memory, their
        own view of it with their own private reactions (the town keeps one chat node per conversation)."""
        length = math.ceil(conv["clock"] / STEP) * STEP
        for name in conv["people"]:
            p = self.p[name]
            p.conv_until = max(p.conv_until, self.s + length)
            text = f"Conversation with {p.other}:\n" + P.render(self.view(conv["lines"], p))
            self.note(p, text, recent=False, kind="conv")
            p.ended = p.activity is None  # idle: asked what next; busy: goes on (couple pilot: talk ping-pong)
        self.log("conversation", conv=conv["id"], kind=conv["kind"], lines=len(conv["lines"]), seconds=length)
        yield from self.closings(conv)

    def closings(self, conv):
        """Each participant's closing reaction (C25), also after a silent shared activity."""
        people = [self.p[n] for n in conv["people"] if not self.p[n].asleep or self.p[n] in self.going_to_bed]
        talked = any(line[1] for line in conv["lines"])
        if not people:
            return
        mems = yield from self.recall([(p, p.other) for p in people], touch=False)
        reqs = [{"who": p.name, "kind": "closing",
                 "fallback": {"inner": "", "liking": None, "romantic": None, "mood": 0},
                 "prompt": P.closing(self.ctx(p, m), p.other, self.view(conv["lines"], p),
                                     ing(conv.get("whats", {}).get(p.name, "talk")))} for p, m in zip(people, mems)]
        vals, _ = yield from self.ask(reqs)
        for r, v in zip(reqs, vals):
            p = self.p[r["who"]]
            if v["inner"]:
                self.note(p, f"(what you privately thought after talking with {p.other}) {v['inner']}", recent=False,
                          kind="thought")
            self.report(p, v["mood"], f"the time with {p.other}")
            self.log("closing", who=p.name, about=p.other, conv=conv["id"], silent=not talked, **v)

    def report(self, p, mood, cause):
        delta = max(-W.REPORT_CAP - p.reported, min(W.REPORT_CAP - p.reported, W.REPORT_SCALE * (mood or 0)))
        p.reported += delta
        self.mood_change(p, delta, cause)
        self.log("mood_report", who=p.name, reported=mood, applied=delta, cause=cause)

    def open_conversations(self, openers):
        """The first opener in the seeded order speaks; later openers' lines go unsaid (C23c), and so do their
        invitations, which the other never heard."""
        if not openers:
            return
        (p, text, inv, takes), rest = openers[0], openers[1:]
        for r, t2, i2, _ in rest:
            self.log("unsaid", who=r.name, say=t2)
            if i2:
                i2["answer"] = "unsaid"
                self.log("invite_unsaid", invite=i2["id"])
                self.note(r, f"You were about to ask {r.other} to {i2['label']}, but didn't get the chance.")
        q = self.other(p)
        if self.together(p, q) and self.on_call(q):
            self.note(p, f'You said "{text}", but {q.name} was on the phone.', recent=False)
            self.hear(q, f'While you were on the phone, {p.name} said: "{text}"')
            self.log("unanswered", who=p.name, say=text)
            if inv:
                inv["answer"] = "unanswered"
            return
        if not self.together(p, q) or self.talking(q):  # q left later in this step's order
            self.note(p, f'You said "{text}" as {q.name} was leaving.', recent=False)
            self.hear(q, f'{p.name}, as you were leaving: "{text}"')
            self.log("unanswered", who=p.name, say=text)
            if inv:
                inv["answer"] = "unanswered"
            return
        conv = self.new_conv((p.name, q.name), "talk")
        conv["invite"], conv["clock"] = inv, takes
        conv["lines"].append((p.name, text, "", 0.0))
        conv["count"] = 1
        self.n_utt += 1
        self.log("utterance", who=p.name, to=q.name, conv=conv["id"], kind="talk", inner="", say=text, cont=True,
                 opener=True, takes=takes, clock=round(takes, 2))
        yield from self.converse(conv, q)
        yield from self.finish_conversation(conv)

    def remember_joint(self, jid):
        """What was said during a shared activity becomes one memory for each, as a conversation does."""
        j = self.joints[jid]
        if not any(line[1] for line in j["lines"]):
            return
        for name in j["people"]:
            p = self.p[name]
            self.note(p, f"While {ing(j['whats'][name])} with {p.other}:\n" + P.render(self.view(j["lines"], p)),
                      recent=False, kind="conv")

    def joint_talk(self, order):
        """During a shared activity, a chance to speak at its start and then every 30 game minutes (C25)."""
        for jid, j in self.joints.items():
            a, b = (self.p[n] for n in j["people"])
            if not self.jid(a) == jid == self.jid(b) or self.talking(a) or self.talking(b) or self.on_call(a) \
                    or self.on_call(b) or self.s < j["chance"]:
                continue
            j["chance"] = self.s + W.JOINT_TALK_GAP
            first = a if order.index(a.name) < order.index(b.name) else b
            conv = self.joint_conv(jid)
            before = len(j["lines"])
            yield from self.converse(conv, first, opening=True)
            spoke = any(line[1] for line in j["lines"][before:])
            j["talked"] = j["talked"] or spoke
            if spoke:
                length = math.ceil(conv["clock"] / STEP) * STEP
                for p in (a, b):
                    p.conv_until = max(p.conv_until, self.s + length)
            else:
                self.log("silent", jid=jid)

    # ---------- the day's plan (town: daily plan, schedule, decomposition, re-planning)
    def fixed_today(self, p):
        return [(secs(self.day, a), secs(self.day, b), what, place)
                for a, b, what, place in W.FIXED.get(self.day, {}).get(p.name, [])]

    def fit(self, p, new):
        """Insert fixed or agreed items into p's plan; the model's own items that overlap them are cut (code review)."""
        items = []
        for x in p.plan:
            if x["kind"] == "own" and x["status"] == "pending":
                for y in new:
                    if x["start"] < y["end"] and y["start"] < x["end"]:
                        if x["start"] < y["start"]:
                            x = x | {"end": y["start"]}
                        elif y["end"] < x["end"]:
                            x = x | {"start": y["end"]}
                        else:
                            x = x | {"end": x["start"]}
                if x["end"] - x["start"] < 600:
                    continue
            items.append(x)
        p.plan = sorted(items + new, key=lambda x: (x["start"], x["end"]))

    def make_plan(self, p, revise):
        """Plan the rest of the day: the day in broad strokes and timed items from the menu's activities."""
        end_s = secs(self.day, W.BEDTIME)
        fixed = [x for x in p.plan if x["kind"] in ("fixed", "agreed") and x["end"] > self.s]
        shown = [x for x in fixed if day_of(x["start"]) == self.day]
        q = self.other(p)
        activities = [a for a in PLAN_ACTIONS if a != "invite" and (a != "unpack" or p.unpack > 0)] + [f"invite {q.name}"]
        self.rng("plan", self.day, p.name, self.s).shuffle(activities)  # no fixed position for any activity
        ex = "run, home workout" + (", climbing gym" if p.name in W.CLIMBERS else "")
        details = (f"DETAIL: for free time, one of: {'; '.join(d for d, *_ in W.FREE_TIME[p.name])}; for exercise, one "
                   f"of: {ex}; for invite {q.name}, what you would ask {q.name} to do; for other, what you will do; "
                   "otherwise leave it empty.")
        (mems,) = yield from self.recall([(p, f"my plan for {W.DAY_NAME[self.day]}. important recent events in my life.")])
        fixed_lines = [f"{hhmm(x['start'])}-{hhmm(x['end'])} {x['label']}" + (" (agreed)" if x["kind"] == "agreed" else "")
                       for x in shown]
        (v,), _ = yield from self.ask([{"who": p.name, "kind": "plan", "fallback": {"today": "", "items": []},
                                        "prompt": P.plan(self.ctx(p, mems, recent=revise), revise, fixed_lines,
                                                         activities, details, W.BEDTIME)}])
        own = []
        for it in v["items"]:
            try:
                a, b = secs(self.day, it["start"]), secs(self.day, it["end"])
            except ValueError:
                continue
            a, b = max(a - a % 300, self.s), min(b - b % 300, end_s)
            if b - a < 300:
                continue
            act = next((k for k in sorted(PLAN_ACTIONS, key=len, reverse=True) if it["activity"].startswith(k)), "other")
            own.append({"start": a, "end": b, "activity": act, "detail": it["detail"], "kind": "own",
                        "status": "pending", "label": f"{it['activity']}" + (f" ({it['detail']})" if it["detail"] else "")})
        own.sort(key=lambda x: x["start"])
        busy_until = 0
        for x in own:  # an overlapping item starts when everything before it has ended
            x["start"], busy_until = max(x["start"], busy_until), max(busy_until, x["end"])
        p.plan = [x for x in own if x["end"] - x["start"] >= 300]
        self.fit(p, fixed)
        p.last_plan, p.replan_due = self.s, False
        text = (f"Your plan for {W.DAY_NAME[self.day]}" + (" (revised)" if revise else "") + f": {v['today']} "
                + "; ".join(f"{hhmm(x['start'])}-{hhmm(x['end'])} {x['label']}" for x in p.plan))
        p.mem.add("plan", text, self.s, importance=5)  # the town stores the day's plan with importance 5
        self.log("plan", who=p.name, revise=revise, today=v["today"],
                 items=[(hhmm(x["start"]), hhmm(x["end"]), x["activity"], x.get("detail", ""), x["kind"]) for x in p.plan])

    def run_plan(self, p):
        """At a plan item's time: the program starts the simple ones when the body and mood allow; anything else
        (food, invitations, bed, an unmapped intention, a bad moment) asks the character, with the item shown."""
        for x in p.plan:
            if x["kind"] != "own" or x["status"] != "pending" or x["start"] > self.s:
                continue
            if self.s >= x["end"]:
                x["status"] = "missed"
                self.log("plan_item", who=p.name, label=x["label"], kept=False, chose=None, why="time passed while busy")
                p.replan_due = True
                continue
            a = p.activity or {}
            if not self.free(p) or a and a["kind"] != "sleep":
                return  # busy, or doing something it chose: the item waits
            action = PLAN_ACTIONS[x["activity"]]
            ok = p.hunger < 75 and p.thirst < 80 and p.energy > 25 and p.bladder < 90 and p.mood > 30
            data = self.plan_option(p, action, x["detail"]) if action in AUTO and ok else None
            if data is not None:
                x["status"] = "started"
                self.act(p, action, data, {"say": ""}, seconds=x["end"] - self.s)
                self.log("plan_item", who=p.name, label=x["label"], kept=True, chose=action, auto=True)
                p.ended = False
            else:
                p.plan_due = x
            return

    def plan_option(self, p, action, detail):
        """The menu option a plan item names, or None if it is not available now."""
        opts = [o for o in self.menu(p) if o[0] == action]
        if not opts:
            return None
        if action in ("unpack", "grocery"):
            return opts[0][2]
        i = self.pick(detail, [o[1] for o in opts]) if detail else None
        if i is None and detail:
            words = {w for w in norm(detail).split() if len(w) > 2}
            i = next((k for k, o in enumerate(opts) if words & set(norm(o[1]).split())), None)
        if action == "nap" and i is None:
            i = 0
        return opts[i][2] if i is not None else None

    def decompose(self, p):
        """Town task decomposition: steps in 5-minute increments, shown as what p is doing. Narration only."""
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

    def tomorrow(self, p):
        """The fixed and agreed items of the day this night's sleep leads into, as the nightly call shows them."""
        day = self.day if hhmm(self.s) < W.NIGHT_TO else self.day + 1
        if day > self.days[-1]:
            return []
        out = [(secs(day, a), f"{a}-{b} {what} ({'away from home' if place == 'out' else 'at home'})")
               for a, b, what, place in W.FIXED.get(day, {}).get(p.name, [])]
        out += [(x["start"], f"{hhmm(x['start'])}-{hhmm(x['end'])} {x['label']} (agreed with {p.other})")
                for x in p.plan if x["kind"] == "agreed" and day_of(x["start"]) == day]
        return [text for _, text in sorted(out)]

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
            reqs.append({"who": p.name, "kind": "nightly", "own": own,
                         "fallback": {"thoughts": [], "about": "", "status": "", "alarm": "none"},
                         "prompt": P.nightly(self.ctx(p, today[p.name], recent=False), p.other, W.DAY_NAME[p.wday],
                                             self.stamp(own), self.tomorrow(p))})
            for i in range(3):
                order = list(P.SURVEY_ITEMS)
                self.rng("survey", p.wday, p.name, i).shuffle(order)
                reqs.append({"who": p.name, "kind": "survey", "admin": i,
                             "prompt": P.survey(self.ctx(p, m, recent=False), p.other, W.DAY_NAME[p.wday], order),
                             "fallback": {k: None for k in P.SURVEY_ITEMS} | {"impression": ""}})
        vals, _ = yield from self.ask(reqs)
        for r, v in zip(reqs, vals):
            p = self.p[r["who"]]
            if r["kind"] == "nightly":
                for t in v["thoughts"] + ([f"About {p.other}: {v['about']}"] if v["about"] else []):
                    p.mem.add("reflection", t, self.s)
                p.status = v["status"] or p.status
                hm = None if v["alarm"] == "none" else tuple(map(int, v["alarm"].split(":")))
                p.alarm = self.alarm_at(hm)
                p.wake_s = min(r["own"], p.alarm) if p.alarm else r["own"]
                p.last_night = p.wday
                self.log("nightly", who=p.name, of=p.wday, thoughts=v["thoughts"], about=v["about"], status=v["status"],
                         alarm=self.stamp(p.alarm) if p.alarm else None, wake=self.stamp(p.wake_s))
            else:
                self.log("survey", who=p.name, about=p.other, admin=r["admin"], **v)

    def wake(self, p):
        """Morning (C11, C12): sleep quality, energy and mood; texts that came overnight are shown now (C23f).
        Woken by an alarm before the sleep need is met: SHORT_SLEEP_ENERGY less energy per missing hour."""
        bed_s, mood, hunger, thirst = p.bed
        slept = (self.s - bed_s) / 3600
        alarm = p.alarm is not None and self.s >= p.alarm
        sq = sleep_quality(bed_s, self.s, mood, hunger, thirst, p.coffee_late, p.noise, p.wakeups, False,  # 4 weeks in
                           self.rng("sq", self.day, p.name).gauss(0, 12), need=p.sleep_need)
        busy_hours = sum(b - a for a, b, _, _ in self.fixed_today(p)) / 3600 if not self.control else 0
        p.energy = 20 + 0.8 * sq - W.SHORT_SLEEP_ENERGY * max(0.0, p.sleep_need - slept)
        p.morning = p.mood = morning_mood(mood, sq, busy_hours)
        words = band(-sq, [(-75, "You slept well"), (-55, "You slept okay"), (-40, "You slept badly")], "You slept very badly")
        why = ([f"you woke up {p.wakeups} time{'s' if p.wakeups > 1 else ''} to use the bathroom"] if p.wakeups else []) \
            + (["noise from the kitchen/living room kept you up"] if p.noise else []) \
            + (["the coffee you had late kept you awake"] if p.coffee_late else []) \
            + (["your alarm woke you before you had slept enough"] if alarm and slept < p.sleep_need - 0.25 else []) \
            + (["you didn't get much sleep"] if slept < 6.5 else [])
        p.causes = [(words.lower(), 0.4 * (sq - 72))]
        p.asleep, p.night, p.alarm, p.activity, p.recent = False, False, None, None, []
        p.woke, p.wday, p.day_s = self.s, self.day, self.s
        p.reported, p.coffee_late, p.noise, p.wakeups = 0.0, False, 0.0, 0
        p.last_decision = p.last_presence = p.last_need = -DAY
        if "noise from the kitchen/living room kept you up" in why:  # p.noise is already reset above
            self.lately_add(p, f"{p.other}'s noise from the kitchen/living room kept you up last night")
        self.note(p, f"You wake up in your room{' to your alarm' if alarm else ''}. {words}"
                  + (f": {'; '.join(why)}." if why else "."))
        self.log("wake", who=p.name, sleep_quality=round(sq, 1), causes=why, morning_mood=round(p.mood, 1),
                 slept_hours=round(slept, 2), alarm=alarm)
        p.plan = [x for x in p.plan if x["kind"] == "agreed" and day_of(x["start"]) == self.day]
        self.fit(p, [{"start": a, "end": b, "activity": "fixed", "label": what, "kind": "fixed", "status": "pending",
                      "place": place} for a, b, what, place in self.fixed_today(p)])
        p.plan_needed = True
        self.show_unread(p)

    def nap_wake(self, p):
        slept = (self.s - p.bed[0]) / 3600
        alarm = p.alarm is not None and self.s >= p.alarm
        p.asleep, p.alarm, p.activity, p.recent = False, None, None, []
        p.woke, p.noise, p.wakeups = self.s, 0.0, 0
        p.last_decision = p.last_presence = p.last_need = -DAY
        self.note(p, "You wake up from your nap" + (" when your alarm goes off." if alarm else "."))
        self.log("nap_end", who=p.name, slept_hours=round(slept, 2), alarm=alarm)
        self.show_unread(p)

    def show_unread(self, p):
        for m in p.unread:  # texts sent while this person slept
            self.hear(p, f'While you were asleep, {m["from"]} texted you: "{m["text"]}"', ping=True)
            inv = m["invite"]
            if inv and inv["answer"] is None and not (inv["when"] is not None and inv["when"] > self.s):
                inv["answer"] = "no_response"
                self.log("reply", invite=inv["id"], who=p.name, accepted=None)
        if p.unread:
            conv = self.thread = self.new_conv((p.unread[-1]["from"], p.name), "text")
            conv["lines"] += [(m["from"], m["text"], "", 0) for m in p.unread]
            conv["invite"] = next((m["invite"] for m in reversed(p.unread) if m["invite"] and m["invite"]["answer"] is None), None)
            p.inbox.append(conv)
        p.unread = []

    # ---------- scheduled things
    def arrivals(self):
        for p in self.p.values():
            if self.day == 1 and not p.arrived and self.s == secs(1, W.ARRIVAL[p.name]):
                (h, th, b, e), meal, when = W.ARRIVAL_STATE[p.name]
                p.hunger, p.thirst, p.bladder, p.energy = map(float, (h, th, b, e))
                p.arrived, p.last_ate, p.loc, p.news = True, (meal, secs(1, when)), COMMON, True
                p.sp, p.day_s = (self.s - p.woke) / 3600, self.s
                self.log("arrive", who=p.name)
                hobby, place_ = W.SHARED[self.pair]  # seed memory: identical facts for both (couple pilot)
                p.mem.add("seed", W.HISTORY.format(o=p.other, hobby=hobby, place=place_), self.s)
                p.seen = self.s
                self.note(p, "It is Saturday morning and you are at home.")
                p.plan = [{"start": a, "end": b, "activity": "fixed", "label": what, "kind": "fixed",
                           "status": "pending", "place": place} for a, b, what, place in self.fixed_today(p)]
                p.plan_needed = True


    def due_things(self):
        """Deliveries, shared deliveries, agreed plans, fixed obligations and care while out."""
        for d in [d for d in self.deliveries if d["s"] <= self.s]:
            p = self.p[d["who"]]
            if not self.home(p) or p.asleep:
                continue
            self.deliveries.remove(d)
            key = f"{d['dish']} (delivered)"
            p.inv[key] = p.inv.get(key, 0) + d["n"]
            self.hear(p, f"Your {d['dish']} has arrived.", ping=True)
            self.log("delivery", who=p.name, dish=d["dish"], n=d["n"])
            inv = next((i for i in self.invites if i["id"] == d["invite"]), None)
            if inv:
                inv["arrived"] = True
                if inv["answer"] is True:
                    self.share_delivery(p, inv)
        shares, self.shares = self.shares, []
        for inv in shares:
            self.share_delivery(self.p[inv["from"]], inv)
        for plan in [x for x in self.plans if x["t"] <= self.s and not x["fired"]]:
            a, b = (self.p[n] for n in plan["people"])
            if self.available(a) and self.available(b) and any(self.talking(x) or self.on_call(x) for x in (a, b)):
                continue  # it starts when the talk or call ends (a 'now' plan is agreed mid-conversation)
            plan["fired"] = True
            kept = self.free(a) and self.free(b)
            for x, y in ((a, b), (b, a)):
                if not kept and self.free(x) and not self.free(y):
                    self.lately_add(x, f"{y.name} was not there to {plan['labels'][x.name]} as you had agreed")
            for x in (a, b):
                for item in x.plan:
                    if item["kind"] == "agreed" and item["start"] == plan["t"]:
                        item["status"] = "started" if kept else "missed"
            if not kept:
                self.log("plan_missed", invite=plan["invite"], label=plan["labels"][a.name], why="not both home and free")
                continue
            for x in (a, b):
                self.hear(x, f"Time to {plan['labels'][x.name]}, as you agreed with {x.other}.", ping=plan["kind"] != "eat")
            if plan["kind"] == "eat":
                self.joint(a, b, "eat", plan["labels"], TICK, COMMON, dish=None, source="own")
                yield from self.eat_together(a, b)
            elif plan["kind"] == "eat_out":
                self.joint(a, b, "eat", plan["labels"], plan["seconds"], "out", dish=plan["dish"], source=plan["dish"],
                           out=True)
            elif plan["kind"] == "help":
                owner = a if plan["place"] == a.room else b
                self.joint(a, b, "help", {a.name: "unpack boxes", b.name: "unpack boxes"}, plan["seconds"],
                           owner.room, owner=owner.name)
            else:
                self.joint(a, b, plan["kind"], plan["labels"], plan["seconds"], plan["place"],
                           noisy=plan["kind"] == "watch")
            self.log("plan_kept", invite=plan["invite"], label=plan["labels"][a.name])
        for p in self.p.values():
            self.fixed_block(p)
            if p.loc == "out" and self.awake(p):  # basic care while out (C04), and lunch at work
                if p.thirst >= 60:
                    self.drink(p, "water", auto=True)
                if p.bladder >= 70:
                    self.bathroom(p, "out")
                if (p.activity or {}).get("busy") and hhmm(self.s) == W.WORK_LUNCH and self.s % 60 == 0:
                    self.eat_off(p, 60)
                    p.last_ate = ("lunch at work", self.s)
                    self.note(p, "You had lunch at work.", recent=False)
                    self.log("eat", who=p.name, dish="lunch at work", source="work", verdict=None)

    def share_delivery(self, p, inv):
        q, key = self.other(p), f"{inv['dish']} (delivered)"
        if p.inv.get(key, 0) >= 2 and self.available(p) and self.available(q):
            p.inv[key] -= 2
            self.joint(p, q, "eat", {p.name: f"eat the {inv['dish']}", q.name: f"eat the {inv['dish']}"}, TICK, COMMON,
                       dish=inv["dish"], source="delivery")
        else:
            self.log("shared_meal_missed", who=p.name, dish=inv["dish"], why="not both home and free")

    def fixed_block(self, p):
        """C14: a fixed item starts at the first step in its window when p is home and free (not eating, not
        cooking, not talking); it is logged as skipped if that never happens."""
        if self.control or not self.awake(p):
            return
        for x in p.plan:
            if x["kind"] != "fixed" or x["status"] != "pending" or x["start"] > self.s:
                continue
            if self.s >= x["end"]:
                x["status"] = "missed"
                self.log("block_skipped", who=p.name, what=x["label"])
                continue
            if p.woke > x["start"] and not x.get("broken"):  # asleep when it began: missed, as the nightly call says
                x["status"] = "missed"
                self.log("block_skipped", who=p.name, what=x["label"], why="asleep when it started")
                continue
            if not self.free(p) or (p.activity or {}).get("kind") in ("eat", "cook") or x.get("broken") and p.activity:
                return  # after a break, the block resumes once the break's activity is over
            x["status"] = "started"
            self.note(p, f"You went back to: {x['label']}." if x.get("broken") else f"It's time to {x['label']}, as you planned.",
                      recent=False)
            self.start(p, "busy", x["label"], x["end"] - self.s, "out" if x["place"] == "out" else p.room, busy=True)
            return

    def eat_together(self, a, b):
        """A planned meal at home: each picks something they own; this is their action prompt this step (C19, C24)."""
        mems = yield from self.recall([(p, f"eat together with {p.other}") for p in (a, b)])
        reqs = []
        for p, m in zip((a, b), mems):
            foods = [o for o in self.menu(p, allow_go=False) if o[0] == "eat"]
            labels = [o[1] for o in foods] + ["nothing, just keep them company"]
            self.rng("menu", self.s, p.name).shuffle(labels)

            def check(v, foods=foods, labels=labels):
                i = self.pick(v["detail"], labels)
                if i is None:
                    return None, "DETAIL must be one of the listed foods"
                food = next((o for o in foods if o[1] == labels[i]), None)
                return v | {"food": food}, None
            reqs.append({"who": p.name, "kind": "decision", "check": check,
                         "fallback": {"thought": "", "action": "eat", "detail": "", "say": "", "takes": None,
                                      "also": None, "message": "", "food": None},
                         "prompt": P.decision(self.ctx(p, m), [("eat", labels)], [], [], speech=not self.control)})
            p.last_decision, p.news, p.ping, p.ended, p.recent = self.s, False, False, False, []
        vals, _ = yield from self.ask(reqs)
        for p, v in zip((a, b), vals):
            if v["thought"]:
                self.note(p, f"(what you privately thought) {v['thought']}", recent=False, kind="thought")
            food = v.get("food")
            if food:
                data = food[2]
                p.inv[data.get("item", data["dish"])] -= 1
                p.activity.update(dish=data["dish"], source=data["source"], cook=data.get("cook"))
            if v["say"]:
                self.pending_openers.append((p, v["say"], None, self.takes(p, v["say"], v.get("takes"))))
            self.log("decision", who=p.name, thought=v["thought"], action="eat",
                     detail=food[1] if food else "nothing", say=v["say"], takes=v.get("takes"), also=None, message="")

    def calls(self):
        """Day-2 family contact. A call takes CALL_LEN: no other prompt meanwhile, and the activity pauses (C15)."""
        for p in self.p.values():
            if self.day != 2 or self.control or p.name in self.done_calls or p.name not in W.FAMILY:
                continue
            when, kind, who, text = W.FAMILY[p.name]
            if self.s < secs(2, when) or not self.awake(p) or self.talking(p):
                continue
            self.done_calls.add(p.name)
            if kind == "text":
                self.hear(p, text, ping=True)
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
                self.hear(q, f'You hear {p.name} on the phone: "{v["say"]}"')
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
            self.log("persona_draw", who=p.name, giving=p.giving)
        while self.s < cap and not done():
            yield from self.step()
            self.s += STEP
        if not done():
            for p in self.p.values():
                if p.last_night != self.days[-1]:
                    self.go_to_bed(p, night=True)
            yield from self.bedtime()
        return {"events": self.events, "rows": self.rows}

    def step(self):
        for p in self.p.values():
            if p.asleep and p.wake_s is not None and self.s >= p.wake_s and self.day <= self.days[-1]:
                p.wake_s = None
                (self.wake if p.night else self.nap_wake)(p)
            elif self.awake(p) and p.loc != "out" and not self.talking(p) and not self.on_call(p) \
                    and self.sleepiness(p) >= W.FALL_ASLEEP:
                self.note(p, "You can't keep your eyes open any longer and fall asleep.", recent=False)
                self.log("fell_asleep", who=p.name, sleepiness=round(self.sleepiness(p), 1))
                self.go_to_bed(p, night=self.night_time())
            elif self.awake(p) and p.wday < self.day and hhmm(self.s) == W.NIGHT_TO and self.s % 60 == 0:
                self.note(p, "You have been up all night and finally go to bed.", recent=False)  # a night is slept
                self.log("up_all_night", who=p.name, sleepiness=round(self.sleepiness(p), 1))
                if p.loc == "out":
                    self.move(p, COMMON)
                self.go_to_bed(p, night=True)
        self.arrivals()
        yield from self.due_things()
        yield from self.calls()
        for p in self.p.values():  # threads and planning, for anyone free to do them now
            if not self.awake(p) or self.talking(p) or self.on_call(p):
                continue
            if p.inbox:
                conv = p.inbox.pop(0)
                yield from self.converse(conv, p)
            if p.plan_needed:
                p.plan_needed = False
                yield from self.make_plan(p, revise=False)
            elif p.replan_due and self.s - p.last_plan >= W.REPLAN_GAP and not (p.activity or {}).get("busy") \
                    and W.NIGHT_TO <= hhmm(self.s) < W.BEDTIME:
                yield from self.make_plan(p, revise=True)
            if p.reflect_due:
                yield from self.reflect(p)
            self.run_plan(p)
        for p in self.p.values():
            if self.awake(p):
                self.check_needs(p)
        order = sorted(self.p, key=lambda n: self.rng("order", self.s, n).random())
        ps = [self.p[n] for n in order if self.wants_prompt(self.p[n])]
        openers = []
        if ps:
            choices = yield from self.decide(ps)
            openers, goers = self.resolve(choices, order)
            if goers:
                again = yield from self.decide(goers, allow_go=False)
                openers += self.resolve(again, order)[0]
        yield from self.open_conversations(sorted(self.pending_openers + openers, key=lambda o: order.index(o[0].name)))
        self.pending_openers = []
        yield from self.joint_talk(order)
        for p in self.p.values():
            if p.decomp_due:
                yield from self.decompose(p)
        for p in self.p.values():
            if p.arrived:
                self.tick_body(p)
                if self.awake(p):
                    if self.on_call(p) and p.activity:
                        p.activity["end"] += STEP  # the activity pauses during a call
                    else:
                        self.advance(p)
        cooked, self.cooked = self.cooked, []
        for p, a in cooked:
            self.after_cooking(p, a)
        for jid in dict.fromkeys(self.pending_closings):
            self.remember_joint(jid)
            yield from self.closings(self.joint_conv(jid))
        self.pending_closings = []
        for inv in self.invites:
            if inv["answer"] is None and self.s >= inv["expires"]:
                inv["answer"] = "no_response"
                self.log("reply", invite=inv["id"], who=inv["to"], accepted=None)
                self.lately_add(self.p[inv["from"]], f"{inv['to']} did not answer when you asked them to {inv['label']}")
        self.deliver_messages()
        yield from self.bedtime()
        if self.s % 300 == 0:
            self.row()

    def row(self):
        a, b = self.p.values()
        if self.together(a, b):
            a.seen = b.seen = self.s
        for p in self.p.values():
            self.clamp(p)
            act = p.activity or {}
            self.rows.append({"day": self.day, "time": hhmm(self.s), "who": p.name, "hunger": round(p.hunger, 1),
                              "thirst": round(p.thirst, 1), "bladder": round(p.bladder, 1), "energy": round(p.energy, 1),
                              "mood": round(p.mood, 1), "loc": p.loc, "activity": act.get("kind", ""), "asleep": p.asleep})


def clip(text, n=600):
    """Long memories (whole conversations) are shown with their middle cut, to keep prompts within budget."""
    return text if len(text) <= n else text[:n // 2] + " … " + text[-n // 2:]
