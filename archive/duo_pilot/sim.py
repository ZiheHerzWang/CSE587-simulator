"""Two roommates over the move-in weekend (DESIGN.md; design review C01-C40; code review of 2026-10-10).

The program owns time, place, body, mood, food, plans and invitations; each character's model only chooses actions,
reacts privately and speaks. Sim.run() is a generator for driver.drive(): it yields lists of model requests and
receives their outputs in order. The one model output applied to state is the closing MOOD report (x3, capped).
"""
import difflib
import random
import re

import prompts as P
import world as W
from run_pilot import persona as shell_text

DAY_NAME = {1: "Saturday, September 5", 2: "Sunday, September 6"}
TICKS = 29                  # day ticks start 09:00 ... 23:00; ticks 29-47 are the night
CAP_TICK, CAP_TALK = 6, 12  # utterances per tick, per standalone conversation
BUDGET = 24000              # history characters, about 6,000 tokens
COMMON = "common"
NEEDS = [("hunger", 55), ("hunger", 75), ("thirst", 60), ("thirst", 80), ("bladder", 70), ("bladder", 90)]
# A need penalty is named as a cause of the mood only while the need still holds (O04).
NEED_HOLDS = {"you are very hungry": lambda p: p.hunger >= 75, "you are very thirsty": lambda p: p.thirst >= 80,
              "you are exhausted": lambda p: p.energy <= 25, "you badly need the bathroom": lambda p: p.bladder >= 90}
GERUND = {"scroll": "scrolling", "play": "playing", "watch": "watching", "text": "texting", "read": "reading",
          "listen": "listening", "look": "looking", "do": "doing", "call": "calling", "plan": "planning",
          "set": "setting", "catch": "catching", "run": "running", "take": "taking", "go": "going", "eat": "eating",
          "help": "helping", "sit": "sitting", "get": "getting", "talk": "talking"}
EXERCISE_NOUN = {"go for a run": "your run", "do a home workout": "your workout",
                 "go to the climbing gym": "your climbing session"}
MAX_TOKENS = {"decision": 220, "turn": 160, "rating": 20, "closing": 170, "call_turn": 120, "call_closing": 100,
              "reflection": 220, "survey": 140}
TIME_TEXT = r"\d{1,2}(?:[:.]\d{2})?\s*(?:am|pm)\b|\d{1,2}[:.]\d{2}"
TIME = re.compile(r"(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)\b|(\d{1,2})[:.](\d{2})")


def clock(k):
    m = 540 + 30 * k
    return f"{m // 60 % 24:02d}:{m % 60:02d}"


def at(hhmm):
    h, m = map(int, hhmm.split(":"))
    return (h * 60 + m - 540) // 30


def hours(ticks):
    h = ticks / 2
    return "about half an hour" if h == 0.5 else f"about {h:g} hour" + ("" if h == 1 else "s")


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


def sleep_quality(bed_k, mood, hunger, thirst, coffee_late, noise, wakeups, first_night, noise_draw):
    """C12: computed at the 09:00 wake from the bedtime state and what happened overnight."""
    late = 3 if bed_k >= at("23:30") else 0
    sq = (75 - late - 0.3 * max(0, 50 - mood) - 0.2 * max(0, hunger - 60) - 0.2 * max(0, thirst - 60)
          - 12 * coffee_late - 5 * min(noise, 2) - 5 * wakeups - 10 * first_night + noise_draw)
    return min(100.0, max(0.0, sq))


def morning_mood(bed_mood, sq, busy_hours, payday=False):
    """C11: yesterday's mood carries half over; an ordinary night (72) is neutral; busy days and paydays count."""
    return 50 + 0.5 * (bed_mood - 50) + 0.4 * (sq - 72) - min(6, busy_hours) + 5 * payday


def persona_text(name, other, pair, control):
    parts = [shell_text({"shell": name, "story": None})]
    if not control:
        traits = " ".join(" ".join(W.PARAGRAPHS[W.DIM_OF[c]][c]["A"][:W.LEVEL]) for c in W.LETTERS[name])
        parts.append(f"How you tend to act: {traits} {W.ROMANCE[name]}")
    parts.append("In your free time at home you usually: " + "; ".join(d for d, *_ in W.FREE_TIME[name]) + ".")
    parts.append("You know how to make: " + ", ".join(sorted(W.KNOWN_RECIPES[name])) + ".")
    chat = "\n".join(f'{w}: "{t}"' for w, t in W.CHAT[pair])
    parts.append(f"You have just moved into a two-bedroom, two-bathroom apartment on the second floor of a converted "
                 f"house in Bloomfield, Pittsburgh. Each bedroom has its own bathroom; the kitchen and living room are "
                 f"one open space you share with your new roommate, {other}. You brought {W.ITEM[name]}. You found "
                 f"{other} on a roommate-finder app; before moving in, all you exchanged were these messages:\n{chat}")
    return "\n\n".join(parts)


class Person:
    def __init__(self, name, other, pair, control):
        self.name, self.other = name, other
        self.persona = persona_text(name, other, pair, control)
        self.room = f"{name}'s room"
        self.loc, self.arrived, self.asleep = "out", False, False
        self.hunger = self.thirst = self.bladder = 0.0
        self.energy, self.mood, self.morning = 80.0, 45.0, 45.0
        self.fluid = {}             # absolute tick -> fluid reaching the bladder then
        self.inv = dict(W.BROUGHT[name])
        self.activity = None
        self.unpack = W.UNPACK_TICKS
        self.verdicts = {}          # (dish, source) -> good / okay / bad, as this person tasted it
        self.last_ate = None        # (what, absolute tick)
        self.armed = {n: True for n in NEEDS + [("energy", 25)]}
        self.news = self.ping = self.ended = self.need = False
        self.last_prompt = -9
        self.history = []           # (line, conversation id or None); this person's own view only
        self.yesterday = None
        self.causes = []            # (words, mood delta) today, for the mood words
        self.reported = 0.0         # today's applied closing-MOOD total
        self.naps, self.coffee_late, self.crash, self.ex_mood = 0, False, None, 0
        self.bed, self.wakeups, self.noise = None, 0, 0
        self.door = {}              # other's name -> absolute tick this person heard them leave
        self.seen = None            # absolute tick this person last shared a space with the other
        self.on_call = False
        self.unread = []            # texts that arrived while asleep: (from, text, invite)


class Sim:
    def __init__(self, pair, seed, control=False):
        a, b = W.PAIRS[pair]
        self.pair, self.seed, self.control = pair, seed, control
        self.p = {a: Person(a, b, pair, control), b: Person(b, a, pair, control)}
        self.days = (1,) if control else (1, 2)
        self.day, self.k = 1, 0
        self.events, self.rows = [], []
        self.quality = {}           # (dish, source) -> world quality
        self.conv = None            # face-to-face conversation in progress
        self.thread = None          # text thread waiting for a reply: (recipient, conversation)
        self.invites, self.plans, self.outbox, self.deliveries, self.shares = [], [], [], [], []
        self.joints, self.blocks, self.done_calls = {}, set(), set()
        self.n_conv = self.n_utt = self.n_inv = 0
        self.new_tick()

    def new_tick(self):
        self.pending_openers, self.pending_closings, self.going_to_bed, self.planned, self.cooked = [], [], [], [], []
        for p in self.p.values():
            p.on_call = False

    # ---------- small helpers
    @property
    def t(self):
        return (self.day - 1) * 48 + self.k

    def stamp(self, t):
        """An absolute tick as HH:MM, marked when it falls on another day."""
        day = (540 + 30 * t) // 1440 + 1
        return clock(t % 48) + ("" if day == self.day else " tomorrow" if day > self.day else " yesterday")

    def rng(self, *key):
        return random.Random("|".join(map(str, (self.seed,) + key)))

    def log(self, etype, **kw):
        self.events.append({"day": self.day, "time": clock(self.k), "t": self.t, "type": etype, **kw})

    def other(self, p):
        return self.p[p.other]

    def home(self, p):
        return p.arrived and p.loc != "out"

    def awake(self, p):
        return p.arrived and not p.asleep

    def jid(self, p):
        return (p.activity or {}).get("jid")

    def free(self, p):
        return self.home(p) and self.awake(p) and not self.jid(p)

    def together(self, a, b):
        if not (self.awake(a) and self.awake(b)) or a.loc != b.loc:
            return False
        return a.loc != "out" or self.jid(a) is not None and self.jid(a) == self.jid(b)

    def conv_busy(self, p):
        return self.conv is not None and p.name in self.conv["people"]

    def note(self, p, text, conv=None):
        p.history.append((f"{clock(self.k)} {text}", conv))

    def hear(self, p, text, conv=None, ping=False):
        """Something p perceives: added to p's history, and p is prompted at the next chance."""
        self.note(p, text, conv)
        p.news = True
        p.ping = p.ping or ping

    def where(self, p, place):
        return {"out": "out", COMMON: "the kitchen/living room", p.room: "your room"}.get(place, place)

    def doing(self, p, own):
        a = p.activity
        if not a:
            return "not doing anything in particular"
        if a["kind"] == "eat":
            return ("sitting down to eat" if not a.get("dish") else
                    f"eating at {a['dish']}" if a.get("out") else f"eating {a['dish']}")
        return {"unpack": "unpacking boxes", "help": "unpacking boxes", "cook": f"cooking {a.get('dish')}",
                "nap": "napping", "sleep": "in bed"}.get(a["kind"], ing(a["what"], own))

    # ---------- what a character perceives and feels
    def body(self, p):
        words = [band(p.hunger, [(30, "not hungry"), (55, "a little hungry"), (75, "hungry")], "very hungry"),
                 band(p.thirst, [(30, "not thirsty"), (60, "a bit thirsty"), (80, "thirsty")], "very thirsty"),
                 band(-p.energy, [(-70, "energetic"), (-45, "fine energy-wise"), (-25, "tired")], "exhausted")]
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
            what, t0 = p.last_ate
            ago = "just now" if t0 >= self.t else hours(self.t - t0) + " ago"
            line += f" You last ate {what} at {self.stamp(t0)} ({ago})."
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
            return f"{q.name} has gone to bed."
        if q.loc == "out":
            return (f"{q.name} went out (you heard the front door at {self.stamp(p.door[q.name])})."
                    if q.name in p.door else since)
        if q.loc == q.room:
            return f"{q.name} is in their room" + (", on the phone." if q.on_call else ".")
        loud = q.on_call or (q.activity or {}).get("noisy")
        return f"You can hear {q.name} in the kitchen/living room." if loud else f"{q.name} is somewhere in the apartment."

    def situation(self, p):
        """C22 order: body words and last meal, then time, place and who is around, then what p is doing."""
        a = p.activity
        place = "out" if p.loc == "out" else "in " + self.where(p, p.loc)
        lines = [self.body(p), f"It is {DAY_NAME[self.day]}, {clock(self.k)}. You are {place}. {self.around(p)}"]
        if a and a["kind"] != "sleep":
            lines.append(f"Right now you are {self.doing(p, own=True)}" + (f" with {a['joint']}" if a.get("joint") else "")
                         + (f" ({hours(a['left'])} left)" if a["left"] > 0 else "") + ".")
        if p.arrived and p.unpack > 0:
            lines.append(f"You still have {hours(p.unpack)} of unpacking to do.")
        for plan in self.plans:
            if p.name in plan["people"] and plan["t"] > self.t:
                lines.append(f"You and {p.other} agreed to {plan['labels'][p.name]} at {self.stamp(plan['t'])}.")
        busy = W.BUSY.get(p.name)
        if busy and self.day == 2 and not self.control:
            lines.append(f"Your plan today: {busy[0]}-{busy[1]}, {busy[2]}.")
        return "\n".join(lines)

    def ctx(self, p, conv_id=None):
        """The current conversation, with p's own reactions in it, is shown in its own block (view), so it is left
        out of the history (C22)."""
        hist = [h for h in p.history if conv_id is None or h[1] != conv_id]
        size = sum(len(h[0]) for h in hist)
        while size > BUDGET:  # drop the oldest earlier conversation first, never the current one
            old = next((h[1] for h in hist if h[1] is not None and h[1] != conv_id), None)
            drop = {id(h) for h in hist if h[1] == old} if old is not None else {id(hist[0])}
            hist = [h for h in hist if id(h) not in drop]
            size = sum(len(h[0]) for h in hist)
        return {"persona": p.persona, "situation": self.situation(p), "yesterday": p.yesterday,
                "history": [h[0] for h in hist]}

    # ---------- model calls with one re-ask (C29)
    def ask(self, reqs):
        """reqs: dicts with who, kind, prompt, fallback and an optional check (parsed -> (value, error)).
        After a second failure, fields that did not parse take their fallback value; a reply the check rejects is
        replaced by the whole fallback."""
        if not reqs:  # an empty request list would read as a finished run to driver.drive()
            return []

        def attempt(r, text):
            val, missing = P.parse(r["kind"], text)
            if missing:
                return val, missing, "missing or invalid: " + ", ".join(missing)
            if r.get("check"):
                checked, err = r["check"](val)
                return (val if err else checked), [], err
            return val, [], None
        outs = yield [{"kind": r["kind"], "prompt": r["prompt"], "max_new_tokens": MAX_TOKENS[r["kind"]]} for r in reqs]
        results, again = [], []
        for i, (r, text) in enumerate(zip(reqs, outs)):
            val, _, err = attempt(r, text)
            results.append(val)
            if err:
                again.append((i, err))
        if again:
            outs = yield [{"kind": reqs[i]["kind"], "max_new_tokens": MAX_TOKENS[reqs[i]["kind"]],
                           "prompt": f"{reqs[i]['prompt']}\n\nYour last reply could not be used ({err}). "
                                     "Reply again, exactly in the format above."} for i, err in again]
            for (i, _), text in zip(again, outs):
                r = reqs[i]
                val, missing, err = attempt(r, text)
                if err:
                    self.log("parse_fail", who=r["who"], kind=r["kind"], error=err)
                    if missing:
                        val = val | {m.lower(): r["fallback"][m.lower()] for m in missing}
                        if r.get("check"):
                            checked, cerr = r["check"](val)
                            val = dict(r["fallback"]) if cerr else checked
                    else:
                        val = dict(r["fallback"])
                results[i] = val
        return results

    # ---------- body dynamics
    def drink(self, p, what, auto=False):
        d = W.DRINKS[what]
        p.thirst += d["thirst"]
        self.schedule_fluid(p, d["fluid"])
        p.energy += d.get("energy", 0)
        if what == "coffee":
            p.crash = self.t + 2
            p.coffee_late = p.coffee_late or self.k >= at("15:00")
        if what in p.inv:
            p.inv[what] -= 1
        self.log("drink", who=p.name, drink=what, auto=auto)

    def schedule_fluid(self, p, amount):  # nothing next tick, half at the 2nd, half at the 3rd (C08)
        for dt in (2, 3):
            p.fluid[self.t + dt] = p.fluid.get(self.t + dt, 0) + amount / 2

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

    def finish_meal(self, p, dish, source, cook=None, out=False):
        p.hunger -= W.FOOD[dish][1]
        p.thirst += W.MEAL_THIRST
        self.schedule_fluid(p, W.MEAL_FLUID)
        verdict = self.taste(p, dish, source, cook)
        what = f"at {dish}" if out else dish
        p.last_ate = (what, self.t)
        if verdict:
            self.mood_change(p, W.TASTE_MOOD[verdict], f"the food {what} was {verdict}" if out
                             else f"the {dish} was {verdict}")
            self.note(p, f"You ate {what}. {W.TASTE_LINES[verdict]}")
        else:
            self.note(p, f"You ate {what}.")
        self.log("eat", who=p.name, dish=dish, source=source, verdict=verdict)

    def tick_body(self, p):
        """End-of-tick changes for one character (C01 step 5)."""
        if p.asleep:
            p.hunger += W.HUNGER["asleep"]
            p.thirst += W.THIRST["asleep"]
            p.bladder += W.BLADDER["asleep"] + p.fluid.pop(self.t, 0)
            if p.bladder >= 100:
                p.bladder, p.wakeups = 0, p.wakeups + 1
                self.log("night_wakeup", who=p.name)
            q = self.other(p)
            loud = q.on_call or (q.activity or {}).get("noisy")
            if self.k > p.bed[0] and self.awake(q) and q.loc == COMMON and loud:  # C13: from the tick after bedtime
                p.noise += 1
            self.clamp(p)
            return
        p.mood += W.MOOD_RELAX * (p.morning - p.mood)
        a = p.activity or {}
        kind = a.get("kind")
        active = kind == "exercise" and a["left"] <= a["active"]
        energy = W.ENERGY["rest"] if kind in ("rest", "watch") else W.ENERGY["active"]
        if kind in ("unpack", "help", "grocery"):
            energy += W.ENERGY["hard"]
        if kind == "nap":
            energy = W.ENERGY["nap"]
        p.hunger += W.HUNGER["awake"]
        p.thirst += W.THIRST["awake"]
        due = p.fluid.pop(self.t, 0)
        if active:  # sweat: no baseline inflow, the fluid due now is halved, and a little more is lost (C08)
            dh, dt, de = a["extra"]
            p.hunger, p.thirst, energy = p.hunger + dh, p.thirst + dt, energy + de
            p.bladder = p.bladder + due / 2 - 3
            p.ex_mood = min(W.EXERCISE_MOOD_CAP, p.ex_mood + W.EXERCISE_MOOD)
        else:
            p.bladder += W.BLADDER["awake"] + due
        if p.hunger >= 75 or p.thirst >= 80:
            energy += W.ENERGY["needy"]
        if p.crash == self.t:
            energy += W.ENERGY["coffee_crash"]
        p.energy += energy
        for cond, d, cause in ((p.hunger >= 75, -2, "you are very hungry"), (p.thirst >= 80, -2, "you are very thirsty"),
                               (p.energy <= 25, -2, "you are exhausted"), (p.bladder >= 90, -3, "you badly need the bathroom")):
            if cond:
                self.mood_change(p, d, cause)
        self.clamp(p)
        if p.bladder >= 100:
            self.bathroom(p, "forced")

    def clamp(self, p):
        for v in ("hunger", "thirst", "bladder", "energy", "mood"):
            setattr(p, v, min(100.0, max(0.0, getattr(p, v))))

    def check_needs(self, p):
        """A need worsening across a threshold prompts once; it re-arms after moving 10 back (C19)."""
        for (var, cut) in p.armed:
            v = getattr(p, var)
            worse = v <= cut if var == "energy" else v >= cut
            back = v >= cut + 10 if var == "energy" else v < cut - 10
            if p.armed[(var, cut)] and worse:
                p.armed[(var, cut)], p.need = False, True
            elif not p.armed[(var, cut)] and back:
                p.armed[(var, cut)] = True

    # ---------- activities
    def move(self, p, place):
        old = p.loc
        if old == place:
            return
        q = self.other(p)
        if self.together(p, q):
            p.seen = q.seen = self.t
        p.loc = place
        self.log("move", who=p.name, frm=old, to=place)
        if old == "out":
            q.door.pop(p.name, None)
        if not self.awake(q) or q.loc == "out":
            return
        if place == "out":
            q.door[p.name] = self.t
            self.hear(q, f"{p.name} went out." if q.loc == old else f"You hear the front door: {p.name} went out.")
        elif old == "out":
            self.hear(q, f"{p.name} came in." if q.loc == place else "You hear the front door: someone came in.")
        elif q.loc == old:
            self.hear(q, f"{p.name} went to {'their room' if place == p.room else self.where(q, place)}.")
        elif q.loc == place:
            self.hear(q, f"{p.name} came into {self.where(q, place)}.")

    def start(self, p, kind, what, ticks, place, **extra):
        self.stop(p, "switched")
        self.move(p, place)
        p.activity = {"kind": kind, "what": what, "left": ticks, "place": place} | extra
        self.log("start", who=p.name, kind=kind, what=what, ticks=ticks, place=place, joint=extra.get("joint"))
        self.note(p, f"You started {self.doing(p, own=True)}" + (f" with {extra['joint']}" if extra.get("joint") else "") + ".")
        q = self.other(p)
        if not extra.get("joint") and self.together(p, q):
            self.note(q, f"{p.name} started {self.doing(p, own=False)}.")

    def stop(self, p, why):
        """End p's activity early. A shared activity ends for both (a shared meal: the other finishes their food);
        closing reactions follow at the end of the tick."""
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
        if a["kind"] == "eat":
            del q.activity["jid"], q.activity["joint"]
            return
        q.activity, q.ended = None, True
        self.log("end", who=q.name, kind=a["kind"], what=whats[q.name], abandoned=True, why="partner stopped")
        if a["kind"] == "help" and q.loc != q.room:
            self.move(q, COMMON)

    def advance(self, p):
        """Count down p's activity at the end of a tick; finish it when it runs out."""
        a = p.activity
        if not a or a["kind"] == "sleep":
            return
        a["left"] -= 1
        if a["kind"] in ("unpack", "help"):  # helping: both work, so the owner's boxes go down 2 a tick
            owner = self.p[a.get("owner", p.name)]
            owner.unpack = max(0, owner.unpack - 1)
        if a["left"] > 0:
            return
        p.activity, p.ended = None, True
        self.log("end", who=p.name, kind=a["kind"], what=a["what"], abandoned=False, why="done")
        if a["kind"] == "eat" and a.get("dish"):
            self.finish_meal(p, a["dish"], a["source"], a.get("cook"), out=a.get("out", False))
        elif a["kind"] == "grocery":
            for item, n in W.GROCERY.items():
                p.inv[item] = p.inv.get(item, 0) + n
            self.note(p, "You bought groceries: enough for about six home-cooked servings, plus some fruit.")
        elif a["kind"] == "cook":
            self.cooked.append((p, a))  # the meal starts after everyone's end-of-tick update (logic-3)
        elif a["kind"] == "exercise" and p.ex_mood:
            self.mood_change(p, p.ex_mood, EXERCISE_NOUN[a["what"]])
            p.ex_mood = 0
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
            if self.free(q):
                self.joint(p, q, "eat", {p.name: f"eat the {dish} you made", q.name: f"eat the {dish} {p.name} made"},
                           1, COMMON, dish=dish, cook=p.name,
                           sources={p.name: "own" if own else p.name, q.name: "offered" if own else p.name})
                return
            self.log("shared_meal_missed", who=p.name, dish=dish, why=f"{q.name} not home and free")
        if a["servings"] == 2:
            p.inv[f"leftover {dish}"] = p.inv.get(f"leftover {dish}", 0) + 1
        self.start(p, "eat", f"eat {dish}", 1, COMMON, dish=dish, source="own" if own else p.name, cook=p.name)

    def joint(self, a, b, kind, whats, ticks, place, sources=None, **extra):
        self.n_conv += 1
        jid = f"j{self.n_conv}"
        for p in (a, b):
            self.stop(p, "switched")
        for p in (a, b):  # they go together, so neither hears the other leave or come in
            if p.loc != place:
                self.log("move", who=p.name, frm=p.loc, to=place)
                p.loc = place
        self.joints[jid] = {"people": (a.name, b.name), "whats": whats, "lines": [], "talked": False}
        for p, q in ((a, b), (b, a)):
            self.start(p, kind, whats[p.name], ticks, place, joint=q.name, jid=jid, **extra)
            if sources:
                p.activity["source"] = sources[p.name]
        self.log("joint", jid=jid, kind=kind, what=whats[a.name], people=[a.name, b.name])
        return jid

    def view(self, lines, p):
        """Conversation lines as p sees them: everyone's words, only p's own private reactions."""
        return [(s, t, inner if s == p.name else "") for s, t, inner in lines]

    def joint_conv(self, jid):
        j = self.joints[jid]
        return {"id": jid, "people": j["people"], "kind": "joint", "lines": j["lines"], "count": 0, "empty": 0,
                "invite": None, "whats": j["whats"]}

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
                add("eat_out", f"{dish} ({hours(ticks)}, {W.PRICES['out']}){self.memo(p, dish, dish)}",
                    dish=dish, ticks=ticks)
        add("grocery", f"the store ten minutes away (about 1.5 hours, {W.PRICES['grocery']})")
        for ex, (ticks, _, _, place) in W.EXERCISE.items():
            if ex != "go to the climbing gym" or p.name in W.CLIMBERS:
                add("exercise", f"{ex} ({hours(ticks)})", what=ex)
        if p.unpack > 0:
            add("unpack", f"your boxes in your room ({hours(p.unpack)} left)")
        for desc, place, ticks, noisy in W.FREE_TIME[p.name]:
            if (place == COMMON) == (p.loc == COMMON) and p.loc in (COMMON, p.room):
                add("rest", desc, what=desc, ticks=ticks, noisy=noisy, place=p.loc)
        if p.loc == p.room and at("12:00") <= self.k < at("21:00"):  # at most 2 nap ticks a day (C05)
            if p.naps <= 1:
                add("nap", "for half an hour", ticks=1)
            if p.naps == 0:
                add("nap", "for an hour", ticks=2)
        if allow_go:
            for place in (p.room, COMMON):
                if p.loc != place:
                    add("go", f"to {self.where(p, place)}", place=place)
            add("go", "out for a walk alone (about an hour)", place="out")
        if q.arrived and not q.asleep:
            acts = [("eat together at home", "eat", 1, COMMON, None),
                    ("go grocery shopping together", "grocery", 3, "out", None),
                    ("take a walk together", "walk", 2, "out", None),
                    ("watch something together on the TV", "watch", 3, COMMON, None)]
            acts += [(f"eat together at {place}", "eat_out", W.FOOD[place][2], "out", place)
                     for place, (kind, _, _) in W.FOOD.items() if kind == "out"]
            if q.unpack > 0:
                acts.append((f"help {q.name} unpack", "help", 2, q.room, None))
            hint = "write the time" + ("; add 'tomorrow' for tomorrow" if self.day < self.days[-1] else "")
            for label, kind, ticks, place, dish in acts:
                ask = f"offer to {label}" if kind == "help" else f"{q.name} to {label}"
                data = dict(kind=kind, label=label, ticks=ticks, place=place, dish=dish)
                if free:
                    add("invite", f"{ask} now", when=None, **data)
                add("invite", f"{ask} at HH:MM ({hint})", when="later", **data)
        if self.k >= at("21:30") and p.loc == p.room:
            add("sleep", "go to bed now")
        return opts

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
                    if n > 0 and i != "servings" and " from " not in i]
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
        """A written time -> an absolute tick later than now, today or (with 'tomorrow') tomorrow; else None.
        Times between half hours round up to the next half hour."""
        if not m:
            return None
        g = m.groups()
        h, mm, ampm = (g[0], g[1] or "00", g[2]) if g[0] else (g[3], g[4], None)
        h, mm = int(h) % 12 + (12 if ampm == "pm" else 0) if ampm else int(h), int(mm)
        if h > 23 or mm > 59:
            return None
        k = -(-(h * 60 + mm - 540) // 30)
        day = self.day + ("tomorrow" in detail.lower())
        t = (day - 1) * 48 + k
        return t if 0 <= k < TICKS and day <= self.days[-1] and t > self.t else None

    def decision_check(self, p, opts, quick):
        def check(v):
            acts = [o for o in opts if o[0] == v["action"]]
            if not acts:
                return None, f"ACTION must be one of: {', '.join(dict.fromkeys(o[0] for o in opts))}"
            timed = TIME.search(v["detail"].lower())
            if v["action"] == "invite":  # a written time means a later invitation (logic-2)
                acts = [o for o in acts if (o[2].get("when") == "later") == bool(timed)] or acts
            i = self.pick(v["detail"], [o[1] for o in acts]) if v["detail"] or len(acts) > 1 else 0
            if i is None:
                return None, f"DETAIL must be one of the options listed for {v['action']}"
            v["option"] = acts[i]
            if acts[i][2].get("when") == "later":
                v["when"] = self.later(timed, v["detail"])
                if v["when"] is None:
                    days = ", today or tomorrow (write 'tomorrow')" if self.day < self.days[-1] else ", today"
                    return None, f"write a time as HH:MM later than now, between 09:00 and 23:00{days}"
            also = v["also"] or ""
            none = norm(also) in ("", "none", "nothing")  # also '(nothing right now)', copied from an empty list
            v["also"] = None if none else self.pick_quick(also, quick)
            if not none and v["also"] is None:
                self.log("also_invalid", who=p.name, text=also)
            return v, None
        return check

    def decide(self, ps, allow_go=True):
        """Action prompts for ps (same snapshot); returns [(person, choice)] with choice = parsed + option."""
        reqs = []
        for p in ps:
            opts, quick = self.menu(p, allow_go), self.quick(p)
            grouped = {}
            for action, label, _ in opts:
                grouped.setdefault(action, []).append(label)
            fallback = {"thought": "", "action": "continue" if p.activity else "rest", "detail": "", "say": "",
                        "also": None, "message": "",
                        "option": next((o for o in opts if o[0] == "continue"),
                                       ("rest", "sit for a while", {"what": "sit for a while", "ticks": 1}))}
            reqs.append({"who": p.name, "kind": "decision", "check": self.decision_check(p, opts, quick),
                         "fallback": fallback,
                         "prompt": P.decision(self.ctx(p), list(grouped.items()), quick,
                                              [p.other, W.FAMILY[p.name][2]], speech=not self.control)})
            p.last_prompt, p.news, p.ping, p.ended, p.need = self.t, False, False, False, False
        results = yield from self.ask(reqs)
        for p, v in zip(ps, results):
            if v["thought"]:
                self.note(p, f"(what you privately thought) {v['thought']}")
            self.log("decision", who=p.name, thought=v["thought"], action=v["option"][0], detail=v["option"][1],
                     say=v["say"], also=v["also"], message=v["message"])
        return list(zip(ps, results))

    def wants_prompt(self, p):
        """C19: at most one action prompt a tick; C04: someone out is prompted only by a message or invitation."""
        if not self.awake(p) or self.conv_busy(p) or p.on_call or p.last_prompt == self.t:
            return False
        a = p.activity or {}
        if p.loc == "out":
            return p.ping
        if a.get("busy") or a.get("jid"):
            return p.ping or p.need
        return p.news or p.ended or p.need or self.t - p.last_prompt >= 2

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
            self.send(p, v["message"])
            if action == "invite":
                self.invite(p, v, data, openers)
                continue
            if action == "go":
                self.stop(p, "left")
                if data["place"] == "out":
                    self.start(p, "walk", "take a walk alone", 2, "out")
                else:
                    self.move(p, data["place"])
                    self.note(p, f"You went to {self.where(p, data['place'])}.")
                    goers.append(p)
            else:
                self.act(p, action, data, v)
            self.speak(p, v["say"], was, openers)
        return openers, goers

    def speak(self, p, say, was, openers):
        """A SAY that goes with an action (C23a, e): it opens a conversation if the other is still here, is a
        parting line if the speaker has just left them, and is unheard otherwise."""
        if not say:
            return
        q = self.other(p)
        if self.together(p, q):
            openers.append((p, say, None))
        elif was:
            self.note(p, f'You said "{say}" as you left.')
            self.hear(q, f'{p.name}, as they left: "{say}"')
            self.log("utterance", who=p.name, to=q.name, conv=None, kind="parting", inner="", say=say, cont=False)
        else:
            self.note(p, f'You said "{say}", but {q.name} wasn\'t there to hear it.')
            self.log("unheard", who=p.name, say=say)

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
            p.last_ate = (item, self.t)
            self.log("snack", who=p.name, item=item)
        elif a.startswith("offer "):
            item = a[6:].rsplit(" to ", 1)[0]
            p.inv[item] -= 1
            base = item.removeprefix("leftover ").removesuffix(" (delivered)")
            gift = item if item in W.DRINKS or W.FOOD.get(item, ("",))[0] == "snack" else f"{base} from {p.name}"
            q.inv[gift] = q.inv.get(gift, 0) + 1
            self.log("offer", who=p.name, to=q.name, item=item)
            self.note(p, f"You offered {q.name} some of your {base}.")
            self.hear(q, f"{p.name} offered you some {base}; it's yours now if you want it.")

    def act(self, p, action, data, v):
        if action == "continue":
            return
        if action in ("eat", "cook"):  # this tick's ALSO may have given the food away (C01: blocked at resolution)
            item, n = (data.get("item", data["dish"]), 1) if action == "eat" else (data["use"], 2 if data["both"] else 1)
            if p.inv.get(item, 0) < n:
                self.log("blocked", who=p.name, action=action, reason=f"no {item} left")
                return
        if action == "eat":  # home meals are eaten at the table (C02)
            p.inv[data.get("item", data["dish"])] -= 1
            self.start(p, "eat", f"eat {data['dish']}", data["ticks"], COMMON, dish=data["dish"], source=data["source"],
                       cook=data.get("cook"))
        elif action == "cook":
            n = 2 if data["both"] else 1
            p.inv[data["use"]] -= n
            self.start(p, "cook", f"cook {data['dish']}", data["ticks"], COMMON, dish=data["dish"], servings=n,
                       use=data["use"], noisy=True)
            if data["both"]:
                d = data["dish"]
                inv = self.make_invite(p, "eat", f"share the {d} you are making", f"have some of the {d} {p.name} is making",
                                       1, COMMON, None, expires=self.t + data["ticks"], dish=d, cooked=True)
                p.activity["invite"] = inv
                self.deliver_invite(p, inv, v["say"] or f"I'm making {d}, want some?")
                v["say"] = ""
        elif action == "order":
            n = 2 if data["both"] else 1
            d, inv = data["dish"], None
            if data["both"]:
                inv = self.make_invite(p, "eat", f"share the {d} you ordered", f"share the {d} {p.name} ordered", 1,
                                       COMMON, None, expires=self.t + 3, dish=d, delivered=True)
            self.deliveries.append({"who": p.name, "dish": d, "n": n, "t": self.t + 1, "invite": inv and inv["id"]})
            self.log("order", who=p.name, dish=d, n=n)
            self.note(p, f"You ordered {d}{' for both of you' if n == 2 else ''}; it should arrive in about half an hour.")
            if inv:
                self.deliver_invite(p, inv, v["say"] or f"I'm ordering {d} for both of us, want some?")
                v["say"] = ""
        elif action == "eat_out":
            self.start(p, "eat", f"eat at {data['dish']}", data["ticks"], "out", dish=data["dish"], source=data["dish"],
                       out=True)
        elif action == "grocery":
            self.start(p, "grocery", "go grocery shopping", 3, "out")
        elif action == "exercise":
            ticks, active, extra, place = W.EXERCISE[data["what"]]
            self.start(p, "exercise", data["what"], ticks, p.room if place == "room" else "out", active=active,
                       extra=extra)
        elif action == "unpack":
            self.start(p, "unpack", "unpack", 1, p.room)
        elif action == "rest":
            self.start(p, "watch" if "TV" in data["what"] or "show" in data["what"] else "rest", data["what"],
                       data["ticks"], data.get("place", p.loc), noisy=data.get("noisy", False))
        elif action == "nap":
            p.naps += data["ticks"]
            self.start(p, "nap", "nap", data["ticks"], p.room)
        elif action == "sleep":
            self.go_to_bed(p)

    def go_to_bed(self, p):
        self.stop(p, "bed")
        self.move(p, p.room)
        p.asleep, p.activity = True, {"kind": "sleep", "what": "sleep", "left": 0, "place": p.room}
        p.bed = (self.k, p.mood, p.hunger, p.thirst)
        self.log("sleep", who=p.name)
        q = self.other(p)
        if self.awake(q) and self.home(q):
            self.hear(q, f"{p.name} has gone to bed.")
        self.going_to_bed.append(p)

    # ---------- invitations, messages, plans
    def make_invite(self, p, kind, label, their, ticks, place, when, expires=None, **extra):
        """label is the inviter's wording; their is the invitee's (prompts.turn ACCEPT line, plan line)."""
        self.n_inv += 1
        inv = {"id": self.n_inv, "from": p.name, "to": p.other, "kind": kind, "label": label, "their": their,
               "ticks": ticks, "place": place, "when": when, "answer": None, "expires": expires or self.t + 2,
               "t0": self.t} | extra
        self.invites.append(inv)
        self.log("invite", **{k: v for k, v in inv.items() if k != "answer"})
        return inv

    def invite(self, p, v, data, openers):
        q = self.other(p)
        when = v.get("when")
        if when is None and not self.free(q):
            self.log("blocked", who=p.name, action="invite", reason=f"{q.name} is no longer home and free")
            return
        crossed = next((i for i in self.invites if i["from"] == q.name and i["answer"] is None and i["t0"] == self.t
                        and not i.get("cooked") and not i.get("delivered")), None)
        their = f"let {p.name} help you unpack" if data["kind"] == "help" else data["label"]
        inv = self.make_invite(p, data["kind"], data["label"], their, data["ticks"], data["place"], when,
                               dish=data["dish"])
        if crossed:  # both invited in the same tick; q came first in the order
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
            openers.append((p, text, inv))
        else:
            self.send(p, f"{q.name}, {text}", inv)

    def deliver_invite(self, p, inv, text):
        if self.together(p, self.other(p)):
            self.pending_openers.append((p, text, inv))
        else:
            self.send(p, f"{p.other}, {text}", inv)

    def answer(self, inv, yes, who):
        inv["answer"] = bool(yes)
        self.log("reply", invite=inv["id"], who=who, accepted=bool(yes))
        if not yes or inv.get("cooked"):
            return  # cook-for-both: the shared meal starts when the cooking ends
        if inv.get("delivered"):
            if inv.get("arrived"):
                self.shares.append(inv)  # the food came before the answer: share it at the next tick (C17)
            return
        t = max(inv["when"], self.t + 1) if inv["when"] is not None else self.t + 1
        labels = {inv["from"]: inv["label"], inv["to"]: inv["their"]}
        if t % 48 >= TICKS:
            self.log("plan_missed", invite=inv["id"], label=inv["label"], why="too late in the day")
            return
        self.plans.append({"t": t, "people": (inv["from"], inv["to"]), "labels": labels, "kind": inv["kind"],
                           "ticks": inv["ticks"], "place": inv["place"], "dish": inv.get("dish"), "invite": inv["id"]})

    def send(self, p, message, inv=None):
        """MESSAGE line: '<name>, <text>' (or ':' or '-'). Texts to the roommate are answered as a text thread."""
        if not message or message.lower().strip(" .") in ("none", "no", "n/a"):
            return
        m = re.match(rf"\s*(?:to\s+)?{re.escape(p.other)}\b\s*[,:\-–]?\s*(.+)", message, re.I | re.S)
        if m:
            text = m.group(1).strip().strip('"')
            self.outbox.append((p.name, p.other, text, inv, None, False))
            self.note(p, f'You texted {p.other}: "{text}"')
            return
        fam = re.match(r"\s*(?:to\s+)?([^,:\-–]+?)\s*[,:\-–]\s*(.+)", message, re.S)
        to, text = (fam.group(1).strip(), fam.group(2).strip()) if fam else ("your family", message.strip())
        self.log("message_family", who=p.name, to=to, text=text)
        self.note(p, f'You texted {to}: "{text}"')

    def deliver_messages(self):
        """End of tick. A final text (its sender said CONTINUE: no) opens no thread (code review logic-1)."""
        for frm, to, text, inv, conv, final in self.outbox:
            q = self.p[to]
            self.log("message", who=frm, to=to, text=text, invite=inv["id"] if inv else None, final=final)
            if not self.awake(q):
                q.unread.append((frm, text, inv))
                continue
            if final:
                self.hear(q, f'{frm} texted you: "{text}"')
                continue
            if conv is None:
                conv = self.new_conv((frm, to), "text")
                conv["lines"].append((frm, text, ""))
            conv["invite"] = conv["invite"] or inv
            self.hear(q, f'{frm} texted you: "{text}"', conv["id"], ping=True)
            self.thread = (to, conv)
        self.outbox = []

    def new_conv(self, people, kind):
        self.n_conv += 1
        return {"id": f"c{self.n_conv}", "people": people, "kind": kind, "lines": [], "count": 0, "empty": 0,
                "invite": None}

    # ---------- conversations
    def converse(self, conv, first=None, opening=False, per_tick=0):
        """Run turns until the conversation ends or reaches this tick's cap. Returns True when it ended."""
        a, b = (self.p[n] for n in conv["people"])
        speaker = first or (b if conv["lines"] and conv["lines"][-1][0] == a.name else a)
        while True:
            listener = self.other(speaker)
            inv = conv["invite"]
            ask_accept = inv is not None and inv["to"] == speaker.name and inv["answer"] is None
            invite_text = (inv["their"] + (f" at {self.stamp(inv['when'])}" if inv["when"] is not None else "")
                           if ask_accept else None)
            prompt = P.turn(self.ctx(speaker, conv["id"]), listener.name, self.view(conv["lines"], speaker),
                            speech=not self.control,
                            invite=invite_text, opening=ing(conv["whats"][speaker.name]) if opening else None,
                            texting=conv["kind"] == "text")

            def check(v, ask_accept=ask_accept):
                return (None, "ACCEPT must be yes or no") if ask_accept and v["accept"] not in ("y", "n") else (v, None)
            (v,) = yield from self.ask([{"who": speaker.name, "kind": "turn", "prompt": prompt, "check": check,
                                         "fallback": {"inner": "", "say": "", "accept": "", "continue": False}}])
            opening = False
            if v["inner"]:
                self.note(speaker, f"(what you privately thought) {v['inner']}", conv["id"])
            say = "" if v["say"].lower().strip(" .()") in ("", "nothing", "none", "says nothing") else v["say"]
            conv["lines"].append((speaker.name, say, v["inner"]))
            conv["count"] += 1
            per_tick += 1
            self.n_utt += 1
            conv["empty"] = 0 if say else conv["empty"] + 1
            if say and conv["kind"] == "text":
                self.note(speaker, f'You texted {listener.name}: "{say}"', conv["id"])
                self.outbox.append((speaker.name, listener.name, say, None, conv if v["continue"] else None,
                                    not v["continue"]))
            elif say:
                self.note(speaker, f'You: "{say}"', conv["id"])
                self.hear(listener, f'{speaker.name}: "{say}"', conv["id"])
            self.log("utterance", who=speaker.name, to=listener.name, conv=conv["id"], kind=conv["kind"],
                     inner=v["inner"], say=say, cont=v["continue"])
            if ask_accept and v["accept"] in ("y", "n"):
                self.answer(inv, v["accept"] == "y", speaker.name)
            yield from self.rate(speaker, listener, conv)
            if conv["kind"] == "text":
                return True
            ended = not v["continue"] or conv["empty"] >= 2 or conv["kind"] == "talk" and conv["count"] >= CAP_TALK
            if ended or per_tick >= CAP_TICK:
                return ended
            speaker = listener

    def rate(self, p, about, conv):
        """Separate rating call after each utterance (C27); every 3rd utterance is sampled 3 times."""
        n = 3 if self.n_utt % 3 == 0 else 1
        prompt = P.rating(self.ctx(p, conv["id"]), about.name, self.view(conv["lines"], p))
        vals = yield from self.ask([{"who": p.name, "kind": "rating", "prompt": prompt,
                                     "fallback": {"liking": None, "romantic": None}} for _ in range(n)])
        for i, v in enumerate(vals):
            self.log("rating", who=p.name, about=about.name, conv=conv["id"], utt=self.n_utt, sample=i,
                     body=self.body(p), **v)

    def closings(self, conv):
        """Each participant's closing reaction (C25), also after a silent shared activity."""
        people = [self.p[n] for n in conv["people"] if not self.p[n].asleep or self.p[n] in self.going_to_bed]
        talked = any(line[1] for line in conv["lines"])
        reqs = [{"who": p.name, "kind": "closing",
                 "fallback": {"inner": "", "liking": None, "romantic": None, "mood": 0},
                 "prompt": P.closing(self.ctx(p, conv["id"]), p.other, self.view(conv["lines"], p),
                                     ing(conv.get("whats", {}).get(p.name, "talk")))} for p in people]
        vals = yield from self.ask(reqs)
        for r, v in zip(reqs, vals):
            p = self.p[r["who"]]
            if v["inner"]:
                self.note(p, f"(what you privately thought afterwards) {v['inner']}", conv["id"])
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
        first = None if self.conv else openers[0]
        for r, text, inv in openers[first is not None:]:
            self.log("unsaid", who=r.name, say=text)
            if inv:
                inv["answer"] = "unsaid"
                self.log("invite_unsaid", invite=inv["id"])
                self.note(r, f"You were about to ask {r.other} to {inv['label']}, but didn't get the chance.")
        if first is None:
            return
        p, text, inv = first
        q = self.other(p)
        if not self.together(p, q):  # q left later in this tick's order: heard on the way out, no conversation
            self.note(p, f'You said "{text}" as {q.name} was leaving.')
            self.hear(q, f'{p.name}, as you were leaving: "{text}"')
            self.log("unanswered", who=p.name, say=text)
            if inv:
                inv["answer"] = "unanswered"
            return
        conv = self.new_conv((p.name, q.name), "talk")
        conv["invite"] = inv
        conv["lines"].append((p.name, text, ""))  # the opener's THOUGHT is already in the history
        conv["count"] = 1
        self.n_utt += 1
        self.note(p, f'You: "{text}"', conv["id"])
        self.hear(q, f'{p.name}: "{text}"', conv["id"])
        self.log("utterance", who=p.name, to=q.name, conv=conv["id"], kind="talk", inner="", say=text, cont=True,
                 opener=True)
        self.conv = conv
        if (yield from self.converse(conv, first=q, per_tick=1)):
            self.conv = None
            yield from self.closings(conv)

    def joint_talk(self, order):
        """In each tick of a shared activity, the first in order may speak (C25)."""
        for jid, j in self.joints.items():
            a, b = (self.p[n] for n in j["people"])
            if not self.jid(a) == jid == self.jid(b) or self.conv or a.on_call or b.on_call:
                continue
            first = a if order.index(a.name) < order.index(b.name) else b
            before = len(j["lines"])
            yield from self.converse(self.joint_conv(jid), first=first, opening=True)
            spoke = any(line[1] for line in j["lines"][before:])
            j["talked"] = j["talked"] or spoke
            if not spoke:
                self.log("silent", jid=jid)

    # ---------- scheduled things
    def arrivals(self):
        for p in self.p.values():
            if self.day == 1 and not p.arrived and clock(self.k) == W.ARRIVAL[p.name]:
                (h, th, b, e), meal, when = W.ARRIVAL_STATE[p.name]
                p.hunger, p.thirst, p.bladder, p.energy = map(float, (h, th, b, e))
                p.arrived, p.last_ate, p.loc, p.news = True, (meal, at(when)), COMMON, True
                self.log("arrive", who=p.name)
                self.note(p, f"You arrive at the new apartment with your boxes. {W.MOVE_IN_FACTS}")  # once (C34)
                q = self.other(p)
                if self.awake(q) and q.loc != "out":
                    self.hear(q, f"{p.name} arrived with boxes." if q.loc == COMMON
                              else "You hear the front door and someone carrying boxes in.")

    def due_things(self):
        """Deliveries, shared deliveries, plans, busy blocks and care while out, at the start of a tick."""
        for d in [d for d in self.deliveries if d["t"] <= self.t]:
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
        for plan in [x for x in self.plans if x["t"] == self.t]:
            a, b = (self.p[n] for n in plan["people"])
            if not (self.free(a) and self.free(b)):
                self.log("plan_missed", invite=plan["invite"], label=plan["labels"][a.name], why="not both home and free")
                continue
            for x in (a, b):  # a planned meal at home is chosen right away in eat_together, so it needs no ping
                self.hear(x, f"Time to {plan['labels'][x.name]}, as you agreed with {x.other}.", ping=plan["kind"] != "eat")
            if plan["kind"] == "eat":
                jid = self.joint(a, b, "eat", plan["labels"], 1, COMMON, dish=None, source="own")
                yield from self.eat_together(a, b)
            elif plan["kind"] == "eat_out":
                jid = self.joint(a, b, "eat", plan["labels"], plan["ticks"], "out", dish=plan["dish"],
                                 source=plan["dish"], out=True)
            elif plan["kind"] == "help":
                owner = a if plan["place"] == a.room else b
                jid = self.joint(a, b, "help", {a.name: "unpack boxes", b.name: "unpack boxes"}, plan["ticks"],
                                 owner.room, owner=owner.name)
            else:
                jid = self.joint(a, b, plan["kind"], plan["labels"], plan["ticks"], plan["place"],
                                 noisy=plan["kind"] == "watch")
            self.planned.append((plan, jid))
        for p in self.p.values():
            self.busy_block(p)
            if p.loc == "out" and p.arrived and not p.asleep:  # basic care while out (C04)
                if p.thirst >= 60:
                    self.drink(p, "water", auto=True)
                if p.bladder >= 70:
                    self.bathroom(p, "out")

    def share_delivery(self, p, inv):
        q, key = self.other(p), f"{inv['dish']} (delivered)"
        if p.inv.get(key, 0) >= 2 and self.free(p) and self.free(q):
            p.inv[key] -= 2
            self.joint(p, q, "eat", {p.name: f"eat the {inv['dish']}", q.name: f"eat the {inv['dish']}"}, 1, COMMON,
                       dish=inv["dish"], source="delivery")
        else:
            self.log("shared_meal_missed", who=p.name, dish=inv["dish"], why="not both home and free")

    def busy_block(self, p):
        """C14: the day-2 block starts at the first tick in its window when p is home and free; skipped if never."""
        busy = W.BUSY.get(p.name)
        if not busy or self.day != 2 or self.control or p.name in self.blocks:
            return
        start, end = at(busy[0]), at(busy[1])
        if self.k >= end:
            self.blocks.add(p.name)
            self.log("block_skipped", who=p.name, what=busy[2])
            return
        if self.k < start or not self.free(p) or self.conv_busy(p) or (p.activity or {}).get("kind") in ("eat", "cook"):
            return
        self.blocks.add(p.name)
        self.note(p, f"It's time to {busy[2]}, as you planned.")
        self.start(p, "busy", busy[2], end - self.k, "out" if busy[3] == "out" else p.room, busy=True)

    def eat_together(self, a, b):
        """A planned meal at home: each picks something they own; this is their action prompt this tick (C19, C24)."""
        reqs = []
        for p in (a, b):
            foods = [o for o in self.menu(p, allow_go=False) if o[0] == "eat"]
            labels = [o[1] for o in foods] + ["nothing, just keep them company"]

            def check(v, foods=foods, labels=labels):
                i = self.pick(v["detail"], labels)
                if i is None:
                    return None, "DETAIL must be one of the listed foods"
                return v | {"food": foods[i] if i < len(foods) else None}, None
            reqs.append({"who": p.name, "kind": "decision", "check": check,
                         "fallback": {"thought": "", "action": "eat", "detail": "", "say": "", "also": None,
                                      "message": "", "food": None},
                         "prompt": P.decision(self.ctx(p), [("eat", labels)], [], [], speech=not self.control)})
            p.last_prompt, p.news, p.ping, p.ended = self.t, False, False, False
        vals = yield from self.ask(reqs)
        for p, v in zip((a, b), vals):
            if v["thought"]:
                self.note(p, f"(what you privately thought) {v['thought']}")
            food = v.get("food")
            if food:
                data = food[2]
                p.inv[data.get("item", data["dish"])] -= 1
                p.activity.update(dish=data["dish"], source=data["source"], cook=data.get("cook"))
            if v["say"]:
                self.pending_openers.append((p, v["say"], None))
            self.log("decision", who=p.name, thought=v["thought"], action="eat",
                     detail=food[1] if food else "nothing", say=v["say"], also=None, message="")

    def calls(self):
        """Day-2 family contact. A call takes the tick: no other prompt, the activity pauses (C15)."""
        for p in self.p.values():
            when, kind, who, text = W.FAMILY[p.name]
            if self.day != 2 or self.control or p.name in self.done_calls or self.k < at(when) or not self.awake(p) \
                    or self.conv_busy(p):
                continue
            self.done_calls.add(p.name)
            if kind == "text":
                self.hear(p, text, ping=True)
                self.log("family", who=p.name, kind=kind, text=text)
                continue
            p.on_call = True
            self.note(p, text)
            (v,) = yield from self.ask([{"who": p.name, "kind": "call_turn", "prompt": P.call_turn(self.ctx(p), who, text),
                                         "fallback": {"inner": "", "say": ""}}])
            self.note(p, f"(what you privately thought) {v['inner']}")
            self.note(p, f'You said on the phone: "{v["say"]}"')
            q = self.other(p)
            if self.together(p, q):
                self.hear(q, f'You hear {p.name} on the phone: "{v["say"]}"')
            self.note(p, f"The call with {who} ends.")
            (c,) = yield from self.ask([{"who": p.name, "kind": "call_closing", "prompt": P.call_closing(self.ctx(p), who),
                                         "fallback": {"inner": "", "mood": 0}}])
            self.note(p, f"(what you privately thought after the call) {c['inner']}")
            self.report(p, c["mood"], f"the call with {who}")
            self.log("family", who=p.name, kind=kind, text=text, inner=v["inner"], say=v["say"],
                     after=c["inner"], mood=c["mood"])

    # ---------- the day
    def run(self):
        for day in self.days:
            self.day = day
            if day > 1:
                self.wake()
            for k in range(TICKS):
                self.k = k
                yield from self.tick()
            self.k = TICKS
            yield from self.night()
            for k in range(TICKS + 1, 48):
                self.k = k
                for p in self.p.values():
                    if p.arrived:
                        self.tick_body(p)
                self.row()
        return {"events": self.events, "rows": self.rows}

    def tick(self):
        self.new_tick()
        self.arrivals()
        yield from self.due_things()
        yield from self.calls()
        if self.thread and not self.p[self.thread[0]].on_call:  # a roommate's text waits for a reply
            to, thread = self.thread
            self.thread = None
            yield from self.converse(thread, first=self.p[to])
        if self.conv:  # a face-to-face conversation carried over from the last tick
            conv = self.conv
            a, b = (self.p[n] for n in conv["people"])
            if not self.together(a, b) or (yield from self.converse(conv)):
                self.conv = None
                yield from self.closings(conv)
        for p in self.p.values():
            if self.awake(p):
                self.check_needs(p)
        order = sorted(self.p, key=lambda n: self.rng("order", self.day, self.k, n).random())
        ps = [self.p[n] for n in order if self.wants_prompt(self.p[n])]
        openers = []
        if ps:
            choices = yield from self.decide(ps)
            openers, goers = self.resolve(choices, order)
            if goers:
                again = yield from self.decide(goers, allow_go=False)
                openers += self.resolve(again, order)[0]
        yield from self.open_conversations(sorted(self.pending_openers + openers, key=lambda o: order.index(o[0].name)))
        yield from self.joint_talk(order)
        for plan, jid in self.planned:  # C24: kept only if both still share the activity after this tick's choices
            a, b = (self.p[n] for n in plan["people"])
            kept = self.jid(a) == jid == self.jid(b)
            self.log("plan_kept" if kept else "plan_missed", invite=plan["invite"], label=plan["labels"][a.name],
                     why=None if kept else "someone did something else")
        for p in self.p.values():
            if p.arrived:
                self.tick_body(p)
                if not p.asleep and not p.on_call:
                    self.advance(p)
        for p, a in self.cooked:
            self.after_cooking(p, a)
        for jid in dict.fromkeys(self.pending_closings):
            yield from self.closings(self.joint_conv(jid))
        for inv in self.invites:
            if inv["answer"] is None and self.t >= inv["expires"]:
                inv["answer"] = "no_response"
                self.log("reply", invite=inv["id"], who=inv["to"], accepted=None)
        self.deliver_messages()
        if self.going_to_bed:
            yield from self.bedtime()
        self.row()

    def night(self):
        """23:30 (C12): the open conversation and shared activities end with their closing reactions; then
        everyone still up goes to bed, reflects and answers the survey."""
        self.new_tick()
        if self.conv:
            conv, self.conv = self.conv, None
            yield from self.closings(conv)
        up = [p for p in self.p.values() if self.awake(p)]
        for p in up:
            if p.loc == "out":
                self.move(p, COMMON)
            self.stop(p, "bed")
        for jid in dict.fromkeys(self.pending_closings):
            yield from self.closings(self.joint_conv(jid))
        for p in up:
            self.go_to_bed(p)
        yield from self.bedtime()
        for p in self.p.values():
            if p.arrived:
                self.tick_body(p)
        self.row()

    def bedtime(self):
        """Reflection and three shuffled surveys for everyone who just went to bed."""
        reqs = []
        for p in self.going_to_bed:
            reqs.append({"who": p.name, "kind": "reflection", "fallback": {"text": ""},
                         "prompt": P.reflection(self.ctx(p), p.other, DAY_NAME[self.day])})
            for i in range(3):
                order = list(P.SURVEY_ITEMS)
                self.rng("survey", self.day, p.name, i).shuffle(order)
                reqs.append({"who": p.name, "kind": "survey", "admin": i,
                             "prompt": P.survey(self.ctx(p), p.other, DAY_NAME[self.day], order),
                             "fallback": {k: None for k in P.SURVEY_ITEMS} | {"impression": ""}})
        vals = yield from self.ask(reqs)
        for r, v in zip(reqs, vals):
            p = self.p[r["who"]]
            if r["kind"] == "reflection":
                p.yesterday = v["text"]
                self.log("reflection", who=p.name, text=v["text"])
            else:
                self.log("survey", who=p.name, about=p.other, admin=r["admin"], **v)
        self.going_to_bed = []

    def wake(self):
        """09:00 (C11, C12): sleep quality, morning energy and mood; texts sent overnight are shown now (C23f)."""
        self.k = 0
        for p in self.p.values():
            k, mood, hunger, thirst = p.bed
            sq = sleep_quality(k, mood, hunger, thirst, p.coffee_late, p.noise, p.wakeups, self.day == 2,
                               self.rng("sq", self.day, p.name).gauss(0, 12))
            busy = W.BUSY.get(p.name)
            busy_hours = (at(busy[1]) - at(busy[0])) / 2 if busy and not self.control else 0
            p.energy = 20 + 0.8 * sq
            p.morning = p.mood = morning_mood(mood, sq, busy_hours)
            words = band(-sq, [(-75, "You slept well"), (-55, "You slept okay"), (-40, "You slept badly")],
                         "You slept very badly")
            why = ([f"you woke up {p.wakeups} time{'s' if p.wakeups > 1 else ''} to use the bathroom"] if p.wakeups else []) \
                + (["noise from the kitchen/living room kept you up"] if p.noise else []) \
                + (["the coffee you had late kept you awake"] if p.coffee_late else [])
            p.causes = [(words.lower(), 0.4 * (sq - 72))]
            p.history, p.asleep, p.activity = [], False, None
            p.reported, p.coffee_late, p.noise, p.wakeups, p.naps = 0.0, False, 0, 0, 0
            p.last_prompt = -9
            self.note(p, f"You wake up in your room. {words}" + (f": {'; '.join(why)}." if why else "."))
            self.log("wake", who=p.name, sleep_quality=round(sq, 1), causes=why, morning_mood=round(p.mood, 1))
            if not p.unread:
                continue
            thread = self.new_conv((p.unread[-1][0], p.name), "text")
            for frm, text, inv in p.unread:
                thread["lines"].append((frm, text, ""))
                self.hear(p, f'While you were asleep, {frm} texted you: "{text}"', thread["id"], ping=True)
                if inv and inv["answer"] is None:  # still answerable only if its time has not passed
                    if inv["when"] is not None and inv["when"] > self.t:
                        thread["invite"] = inv
                    else:
                        inv["answer"] = "no_response"
                        self.log("reply", invite=inv["id"], who=p.name, accepted=None)
            self.thread, p.unread = (p.name, thread), []

    def row(self):
        a, b = self.p.values()
        if self.together(a, b):
            a.seen = b.seen = self.t
        for p in self.p.values():
            self.clamp(p)
            act = p.activity or {}
            self.rows.append({"day": self.day, "time": clock(self.k), "who": p.name, "hunger": round(p.hunger, 1),
                              "thirst": round(p.thirst, 1), "bladder": round(p.bladder, 1), "energy": round(p.energy, 1),
                              "mood": round(p.mood, 1), "loc": p.loc, "activity": act.get("kind", ""), "asleep": p.asleep})
