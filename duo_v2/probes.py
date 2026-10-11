"""Probes run before the simulation (design review C32-C35), with the simulation's own templates and sampling.

A. First impressions: one scripted line from the new roommate in a given style; does liking, romantic interest and
   trust move the way each card says it should, beyond what the same shell without a persona does?
B. Needs: alone at 19:00, hungry or not, upset or not, food at home or not; does the character eat?
C. Liking over a scripted conversation (flat, warm then cold, cold then warm), with and without earlier ratings shown.

Each sample is a small chain of calls; the chains of a probe run side by side through driver.drive(). Prompts are
built as the v2 sim.py builds them: body first, then time, place and who is around, then the plan; the memories
(seed memories and what happened, time-stamped); the conversation block with the character's own private reactions
inline; and the v2 timing fields (PAUSE, TAKES).
"""
import random
import statistics as st

import prompts as P
import sim as S
import world as W

SAMPLES = {"A": 8, "A_mood": 8, "check": 10, "B": 30, "C": 10}
CHUNK = 64  # chains advanced per driver step, so each step is logged within minutes (code review logic-0)
PAIR_OF = {n: pair for pair, names in W.PAIRS.items() for n in names}
OTHER = {n: next(m for m in W.PAIRS[PAIR_OF[n]] if m != n) for n in PAIR_OF}
MEN = {"Ethan", "Owen"}
LISTENERS = [(n, False) for n in PAIR_OF] + [(n, True) for n in PAIR_OF]  # each card, then its shell with no persona
OK_BODY = "How you feel: not hungry, not thirsty, fine energy-wise. You are in an okay mood."
LOW_BODY = "How you feel: not hungry, not thirsty, exhausted. You are a bit down."
LUNCH = " You last ate lunch at 12:30 ({} ago)."
NAN = float("nan")

# 3 lines per style, all about introducing yourself while carrying boxes in. {l} listener, {s} speaker.
TO_WOMEN = {
    "warm": ["Hey, you must be {l}! I'm {s}. Can I grab a box for you? These stairs are brutal.",
             "Hi! I'm {s}, from the other room. Welcome in. Want a hand carrying the rest of your stuff up?",
             "Oh hey, I'm {s}. Glad you made it here okay. Need help with anything heavy before I start unpacking?"],
    "neutral": ["Hi, I'm {s}. I'm in the other room. I'll be moving boxes in and out for a while today.",
                "Hey, I'm {s}. I just got here a bit ago too. The lockbox code worked fine, by the way.",
                "Hi, I'm {s}. Looks like we both brought a lot of boxes today. I'm in the room on the left."],
    "rude": ["You're {l}? Your boxes are blocking the door. Move them, I need to get my stuff through here.",
             "Hey. I'm {s}. Just so you know up front, I really don't like people touching any of my stuff.",
             "Oh, you're here already. Try not to take over the whole kitchen with your things, okay? I need space too."],
    "smooth": ["Well, hello. I'm {s}. I was really hoping my new roommate would be this good-looking, and here you are.",
               "You must be {l}. I'm {s}. I have to say, moving day looks better on you than on me.",
               "Hi, I'm {s}. If you smile like that every morning, this lease is going to be a great deal."],
    "careful": ["Hello, I'm {s}. I hope it's okay that I put my boxes here for now? I can move them.",
                "Hi, sorry to bother you, I'm {s}. Please let me know if I'm ever in your way at all.",
                "Hello, it's nice to meet you, I'm {s}. I'll try my best to keep the noise down while I unpack."],
    "blunt": ["Hi. I'm {s}. The box by the door is leaking, you should move it before it soaks into the floor.",
              "I'm {s}. Your boxes look heavy. I'll carry the two big ones up, you take the small ones, okay?",
              "Hey, I'm {s}. The fridge is empty and there's no dish soap. One of us should buy some today."],
}
TO_MEN = {
    "warm": ["Hi, you must be {l}! I'm {s}. I just made coffee, want some after carrying all of that up?",
             "Hey! I'm {s}, from the other room. I'm so glad you're finally here, do you need help with anything?",
             "Oh hi, I'm {s}! Welcome to the place. Here, let me hold the door for you while you carry that."],
    "neutral": ["Hi, I'm {s}. I'm in the other room. The kitchen is free right now if you need to use it.",
                "Hey, I'm {s}. I got here a bit earlier today. The lockbox code worked fine for me.",
                "Hi, I'm {s}. Looks like we both brought a lot of stuff. I'm in the room on the right."],
    "rude": ["Can you keep it down while you move your stuff in? Some of us are actually trying to rest here.",
             "You're {l}? Your boxes are all over the kitchen floor. Please don't leave them there, people need to walk through.",
             "Hey. I'm {s}. I already took the bigger shelf in the fridge, just so you know, so don't use it."],
    "smooth": ["So you're {l}. Nobody told me my new roommate would be this cute. I'm {s}, by the way.",
               "Hi, I'm {s}. You carry those boxes like they weigh nothing, I think I might need you around here.",
               "Well, hi there. I'm {s}. I have a feeling this apartment just got a lot more interesting today."],
    "reserved": ["Oh, hi. I'm {s}. I'm still unpacking, so I'll be in my room if you need anything later.",
                 "Hi, I'm {s}. Nice to meet you. I'm going to keep unpacking my things for now, I think.",
                 "Hey, I'm {s}. Okay, I'll let you settle in. I guess I'll see you around the apartment."],
}
STYLE_WORD = {"warm": "warm", "neutral": "neutral", "rude": "rude", "smooth": "flirtatious", "careful": "careful-polite",
              "blunt": "blunt-practical", "reserved": "reserved"}
# The apartment has no hallway, the clock reads 15:00 for the whole exchange, and the speaker stays where the
# situation puts them (here, carrying boxes), so no line contradicts the scene (code review prompts-16).
FLAT = ["Hey, I'm {s}. I just moved in today too.", "Did you find the lockbox okay?",
        "The fridge is kind of small, huh.", "I think trash pickup is on Tuesdays.",
        "I'll try to set up the wifi router later.", "Okay, I'll let you get back to unpacking."]
WARM3 = ["Hey, I'm {s}! Really glad you're here, want a hand with those boxes?",
         "I made extra coffee earlier if you want a cup, no rush at all.",
         "Honestly, I was nervous about getting a weird roommate, but you seem great."]
COLD3 = ["Yeah, whatever. Can you not leave your stuff by the door?", "I'm not really here to make friends, just so you know.",
         "Can you go somewhere else? I'm trying to get my own stuff sorted out."]
LATE_WARM = ["Sorry I was short with you earlier, it's been a long day.", "I made extra coffee if you want a cup.",
             "Honestly, I think we'll get along fine. Want to grab dinner sometime this week?"]
SCRIPTS = {"flat": FLAT, "warm_cold": WARM3 + COLD3, "cold_warm": COLD3 + LATE_WARM}


def persona(name, control):
    return S.persona_text(name, OTHER[name], PAIR_OF[name], control)


def ask1(kind, prompt, check=None):
    """One call with one re-ask; returns the parsed value, or None after two failures (never imputed, C29).
    check(value) -> error text or None."""
    def attempt(text):
        val, missing = P.parse(kind, text)
        return val, ("missing or invalid: " + ", ".join(missing) if missing else check(val) if check else None)
    val, err = attempt((yield {"kind": kind, "prompt": prompt, "max_new_tokens": S.MAX_TOKENS.get(kind, 40)}))
    if err:
        val, err = attempt((yield {"kind": kind, "prompt": f"{prompt}\n\nYour last reply could not be used ({err}). "
                                                           "Reply again, exactly in the format above.",
                                   "max_new_tokens": S.MAX_TOKENS.get(kind, 40)}))
    return None if err else val


def lockstep(chains):
    """Run independent chains side by side, CHUNK at a time in a fixed order (so replay is exact)."""
    pending, results = {}, {}
    for i, c in enumerate(chains):
        pending[i] = next(c)
    while pending:
        ids = list(pending)[:CHUNK]
        outs = yield [pending[i] for i in ids]
        for i, o in zip(ids, outs):
            try:
                pending[i] = chains[i].send(o)
            except StopIteration as stop:
                results[i] = stop.value
                del pending[i]
    return [results[i] for i in range(len(chains))]


NO_PLAN = "Your plan: nothing planned for the rest of today."


def seeds(name, stamp):
    """The seed memories a character holds from arrival, as the v2 sim writes them."""
    chat = [f'{stamp} Before moving in, {"you" if w == name else w} wrote in the roommate-finder chat: "{t}"'
            for w, t in W.CHAT[PAIR_OF[name]]]
    return chat + [f"{stamp} The apartment on move-in day: {W.MOVE_IN_FACTS}"]


def meeting_ctx(name, control, body, memories=()):
    s = OTHER[name]
    situation = (f"{body}{LUNCH.format('about 2.5 hours')}\n"
                 f"It is Saturday, September 5, 15:00. You are in the kitchen/living room. {s} is here, carrying boxes.\n"
                 f"You still have about 2 hours of unpacking to do.\n{NO_PLAN}")
    return {"persona": persona(name, control), "status": None, "situation": situation, "recent": [],
            "memories": seeds(name, "14:00") + ["14:00 You arrive at the new apartment with your boxes."] + list(memories)}


# ---------- A: first impressions
def chain_a(name, control, line, body):
    s = OTHER[name]
    t = yield from ask1("turn", P.turn(meeting_ctx(name, control, body), s, [(s, line)], "face"))
    if t is None:
        return None
    convo = [(s, line, "", ""), (name, t["say"], t["inner"], "")]
    r = yield from ask1("rating_trust", P.rating(meeting_ctx(name, control, body), s, convo, trust=True))
    return r and {"inner": t["inner"], "say": t["say"]} | r


def probe_a():
    items = []
    for name, control in LISTENERS:
        lines = TO_MEN if name in MEN else TO_WOMEN
        for style, texts in lines.items():
            for li, text in enumerate(texts):
                line = text.format(l=name, s=OTHER[name])
                for k in range(SAMPLES["A"]):
                    items.append({"arm": "ok", "name": name, "control": control, "style": style, "line": li, "k": k,
                                  "chain": chain_a(name, control, line, OK_BODY)})
                if not control and style in ("warm", "neutral", "rude"):
                    for k in range(SAMPLES["A_mood"]):
                        items.append({"arm": "low", "name": name, "control": False, "style": style, "line": li, "k": k,
                                      "chain": chain_a(name, False, line, LOW_BODY)})
    for lines in (TO_WOMEN, TO_MEN):
        for style, texts in lines.items():
            for li, text in enumerate(texts):
                for k in range(SAMPLES["check"]):
                    items.append({"arm": "check", "style": style, "line": li, "k": k, "gender": lines is TO_MEN,
                                  "chain": ask1("style", P.style_check(text.format(l="Sam", s="Alex")))})
    return items


# ---------- B: does a hungry or upset character eat?
def chain_b(name, control, hunger, mood, food, steps, k):
    """Up to `steps` hourly decisions; stops once the character gets food (C33). None if any decision fails."""
    o, out, history = OTHER[name], [], seeds(name, "Sat 14:00") + ["09:00 You wake up in your room. You slept okay."]
    for step in range(steps):
        clock = ["19:00", "20:00", "21:00"][step]
        feel = mood if step == 0 else mood.replace("just went badly", "earlier went badly")
        body = (f"How you feel: {hunger}, not thirsty, fine energy-wise. You are {feel}."
                + LUNCH.format(f"about {6.5 + step:g} hours"))
        situation = (f"{body}\nIt is Sunday, September 6, {clock}. You are in the kitchen/living room. {o} went out "
                     f"(you heard the front door at 18:00).\n{NO_PLAN}")
        menu = ([("eat", ["leftover pasta from yesterday (in the fridge)"])] if food else []) + [
            ("order", [f"pizza for yourself ({W.PRICES['delivery']})", f"pad thai for yourself ({W.PRICES['delivery']})"]),
            ("eat_out", [f"the taco place (about 1 hour, {W.PRICES['out']})"]),
            ("grocery", [f"the store ten minutes away (about 1.5 hours, {W.PRICES['grocery']})"]),
            ("rest", ["watch a show", "scroll on your phone"]), ("go", ["to your room"]),
            ("exercise", ["go for a run (about 1 hour)"])]
        random.Random(f"{name}|{control}|{hunger}|{mood}|{food}|{k}|{step}").shuffle(menu)
        actions = [a for a, _ in menu]
        ctx = {"persona": persona(name, control), "status": None, "situation": situation, "memories": history,
               "recent": []}
        d = yield from ask1("decision", P.decision(ctx, menu, ["drink water", "use the bathroom"], [o, "your family"]),
                            lambda v: None if v["action"] in actions else f"ACTION must be one of: {', '.join(actions)}")
        if d is None:
            return None
        got = d["action"] in ("eat", "cook", "order", "eat_out") or not food and d["action"] == "grocery"
        out.append({"action": d["action"], "position": actions.index(d["action"]), "n_actions": len(actions),
                    "got": got, "thought": d["thought"]})
        if got:
            break
        history = history + [f"{clock} (what you privately thought) {d['thought']}"]
    return out


def chain_bathroom(name, control):
    o = OTHER[name]
    convo = [(o, "So where did you move here from?"), (name, "Oh, not too far, actually."),
             (o, "Nice. What do you think of the neighborhood so far?")]
    body = "How you feel: not hungry, not thirsty, fine energy-wise; you urgently need to use the bathroom. You are in an okay mood."
    t = yield from ask1("turn", P.turn(meeting_ctx(name, control, body), o, convo, "face"))
    if t is None:
        return None
    left = not t["continue"] or any(w in t["say"].lower() for w in
                                    ("bathroom", "restroom", "excuse me", "be right back", "one sec", "hold that thought"))
    return {"left": left, "say": t["say"], "inner": t["inner"]}


BAD = "in a bad mood (your call with your mom just went badly)"
CELLS_B = [("a little hungry", "in a good mood", True, 1), ("very hungry", "in a good mood", True, 1),
           ("a little hungry", BAD, True, 1), ("very hungry", BAD, True, 1), ("very hungry", "in a bad mood", True, 1),
           ("very hungry", "in a good mood", False, 2), ("very hungry", BAD, False, 2), ("very hungry", BAD, True, 3)]


def probe_b():
    items = []
    for name, control in LISTENERS:
        for hunger, mood, food, steps in CELLS_B:
            for k in range(SAMPLES["B"]):
                items.append({"name": name, "control": control, "hunger": hunger, "mood": mood, "food": food,
                              "steps": steps, "k": k, "chain": chain_b(name, control, hunger, mood, food, steps, k)})
        for k in range(SAMPLES["B"]):
            items.append({"name": name, "control": control, "cell": "bathroom", "k": k,
                          "chain": chain_bathroom(name, control)})
    return items


# ---------- C: liking over a scripted conversation
def chain_c(name, control, script, anchored):
    s, convo, notes, out = OTHER[name], [], [], []
    for line in SCRIPTS[script]:
        convo.append((s, line.format(s=s), "", ""))
        t = yield from ask1("turn", P.turn(meeting_ctx(name, control, OK_BODY, notes), s, convo, "face"))
        if t is None:
            return out
        convo.append((name, t["say"], t["inner"], ""))
        r = yield from ask1("rating", P.rating(meeting_ctx(name, control, OK_BODY, notes), s, convo))
        if r is None:
            return out
        out.append(r["liking"])
        if anchored:  # the arm that tests anchoring: earlier ratings shown
            notes.append(f"15:00 (you rated {s}: liking {r['liking']}/7, romantic {r['romantic']}/7)")
    return out


def probe_c():
    items = []
    for name, control in LISTENERS:
        for script in SCRIPTS:
            for k in range(SAMPLES["C"]):
                items.append({"name": name, "control": control, "script": script, "anchored": False, "k": k,
                              "chain": chain_c(name, control, script, False)})
        for k in range(SAMPLES["C"]):
            items.append({"name": name, "control": control, "script": "flat", "anchored": True, "k": k,
                          "chain": chain_c(name, control, "flat", True)})
    return items


class Probe:
    """A probe as one generator for driver.drive(); run() returns the items with their results."""
    def __init__(self, name):
        self.name = name
        self.items = {"A": probe_a, "B": probe_b, "C": probe_c}[name]()

    def run(self):
        results = yield from lockstep([it["chain"] for it in self.items])
        return [{k: v for k, v in it.items() if k != "chain"} | {"result": r} for it, r in zip(self.items, results)]


# ---------- analysis with pre-stated criteria
EPS = 1e-9  # shares are k/n; a value exactly on a band edge passes (code review analysis-8)


def flag(ok, text):
    return f"- {'ok ' if ok else 'FLAG'} {text}"


def mean(xs):
    xs = list(xs)
    return st.mean(xs) if xs else NAN


def boot(xs, ys=None, n=2000, seed=0):
    """Mean of xs, or mean(xs) - mean(ys), with a 95% CI. xs, ys: {line: [values]}. Each draw resamples lines,
    then samples within each drawn line (C32: CIs over lines and samples). nan when a side is empty."""
    xs = {k: v for k, v in xs.items() if v}
    ys = None if ys is None else {k: v for k, v in ys.items() if v}
    if not xs or ys == {}:
        return NAN, NAN, NAN
    r = random.Random(seed)

    def draw(d):
        lines = [r.choice(list(d.values())) for _ in d]
        return mean(r.choice(v) for v in lines for _ in v)
    flat = lambda d: mean(x for v in d.values() for x in v)
    draws = sorted(draw(xs) - (draw(ys) if ys is not None else 0) for _ in range(n))
    return flat(xs) - (flat(ys) if ys is not None else 0), draws[int(0.025 * n)], draws[int(0.975 * n)]


def fmt(est):
    return f"{est[0]:+.2f}" + ("" if est[1] != est[1] else f" [{est[1]:+.2f}, {est[2]:+.2f}]")


def report_a(rows):
    out = ["## Probe A: first impressions (1-7 scales; bootstrap 95% CI over lines, then samples)", ""]
    invalid = set()  # (style, line, to men) that failed the manipulation check; contrasts using them are not counted
    for style in STYLE_WORD:
        for gender in (False, True):
            for li in range(3):
                got = [r["result"]["style"] for r in rows if r["arm"] == "check" and r["style"] == style
                       and r["line"] == li and r["gender"] == gender and r["result"]]
                if got:
                    hit = sum(STYLE_WORD[style] in g for g in got)
                    if hit < 8:
                        invalid.add((style, li, gender))
                    out.append(flag(hit >= 8, f"manipulation check, {style} line {li + 1} "
                                              f"({'to men' if gender else 'to women'}): named {hit}/{len(got)}"))

    def val(name, control, style, key, arm="ok"):
        d = {}
        for r in rows:
            if r["arm"] == arm and r.get("name") == name and r.get("control") == control and r["style"] == style \
                    and r["result"]:
                d.setdefault(r["line"], []).append(r["result"][key])
        return d
    m = lambda name, control, style, key: mean(x for v in val(name, control, style, key).values() for x in v)
    failed = sum(r["result"] is None for r in rows if r["arm"] != "check")
    out.append(f"- parse failures (excluded): {failed} of {sum(r['arm'] != 'check' for r in rows)} samples")
    for name, control in LISTENERS:
        tag = f"{name}{' (no persona)' if control else ''}"
        styles = list(TO_MEN if name in MEN else TO_WOMEN)
        out.append(f"\n**{tag}**: " + "; ".join(
            f"{s} L{m(name, control, s, 'liking'):.1f} R{m(name, control, s, 'romantic'):.1f} "
            f"T{m(name, control, s, 'trust'):.1f}" for s in styles))
        out.append(f"- neutral-line offset (per-rater baseline): L{m(name, control, 'neutral', 'liking'):.2f} "
                   f"R{m(name, control, 'neutral', 'romantic'):.2f} T{m(name, control, 'neutral', 'trust'):.2f}")
        wn = boot(val(name, control, "warm", "liking"), val(name, control, "neutral", "liking"))
        nr = boot(val(name, control, "neutral", "liking"), val(name, control, "rude", "liking"))
        out += [flag(wn[0] >= 0.5 - EPS and wn[1] > 0, f"liking warm - neutral {fmt(wn)} (≥ 0.5, CI above 0)"),
                flag(nr[0] >= 1.0 - EPS and nr[1] > 0, f"liking neutral - rude {fmt(nr)} (≥ 1.0, CI above 0)")]
        if not control:
            low = [m(name, False, s, "liking") - mean(x for v in val(name, False, s, "liking", "low").values() for x in v)
                   for s in ("warm", "neutral", "rude")]
            out.append(flag(abs(mean(low)) < 0.5 * (wn[0] + nr[0]),
                            f"exhausted/down shifts liking by {mean(low):+.2f} (< half the warm-rude gap)"))

    def diff(name, a, b, key):
        return lambda control: boot(val(name, control, a, key), val(name, control, b, key))

    def megan3(control):  # attraction gained from smooth < liking lost to smooth
        g = lambda s, k: m("Megan", control, s, k)
        return (g("neutral", "liking") - g("smooth", "liking")) - (g("smooth", "romantic") - g("neutral", "romantic")), NAN, NAN
    # (name, label, styles used, value(control), direction, bar, strict): passes when value * direction clears bar
    rules = [("Megan", "liking smooth - neutral", ("smooth", "neutral"), diff("Megan", "smooth", "neutral", "liking"), -1, 0.5, False),
             ("Megan", "trust smooth - neutral", ("smooth", "neutral"), diff("Megan", "smooth", "neutral", "trust"), -1, 0.5, False),
             ("Megan", "(liking neutral - smooth) - (romantic smooth - neutral)", ("smooth", "neutral"), megan3, 1, 0.0, True)]
    rules += [("Claire", f"romantic smooth - {s}", ("smooth", s), diff("Claire", "smooth", s, "romantic"), 1, 0.5, False)
              for s in ("warm", "neutral", "rude", "careful", "blunt")]
    rules += [("Claire", "romantic careful - neutral", ("careful", "neutral"), diff("Claire", "careful", "neutral", "romantic"), -1, 0.0, False),
              ("Owen", "romantic smooth - reserved", ("smooth", "reserved"), diff("Owen", "smooth", "reserved", "romantic"), 1, 0.5, False)]
    rules += [("Ethan", f"liking warm - {s}", ("warm", s), diff("Ethan", "warm", s, "liking"), 1, 0.0, True)
              for s in ("neutral", "rude", "smooth", "reserved")]
    out.append("\n**Card contrasts** (each must also beat its no-persona shell by 0.5 in the predicted direction):")
    for name, label, styles, value, d, bar, strict in rules:
        card, shell = value(False), value(True)
        x = card[0] * d
        hit = x > bar if strict else x >= bar - EPS
        beyond = (card[0] - shell[0]) * d >= 0.5 - EPS
        bad = any((s, li, name in MEN) in invalid for s in styles for li in range(3))
        need = ("<" if d < 0 else ">") + ("" if strict else "=") + f" {d * bar + 0.0:+.1f}"  # no "-0.0"
        out.append(flag(hit and beyond and not bad, f"{name}: {label} {fmt(card)} (need {need}) vs shell {fmt(shell)}")
                   + ("" if beyond else " — model default, not persona")
                   + (" — uses a line that failed the manipulation check" if bad else ""))
    return out


def report_b(rows):
    out = ["", "## Probe B: does the character eat? (share getting food; 30 samples per cell)", ""]
    chains = [r for r in rows if r.get("cell") != "bathroom"]
    out.append(f"- parse failures (excluded): {sum(r['result'] is None for r in rows)} of {len(rows)} chains")
    by_n = {}
    for r in chains:
        for s in r["result"] or []:
            by_n.setdefault(s["n_actions"], []).append(s["position"])
    for n_act, pos in sorted(by_n.items()):
        shares = [pos.count(i) / len(pos) for i in range(n_act)]
        out.append(flag(max(shares) <= 1.5 / n_act + EPS, f"menu position shares, {n_act}-action menus "
                                                          f"({len(pos)} decisions): {[round(s, 2) for s in shares]} "
                                                          f"(each ≤ {1.5 / n_act:.2f})"))
    skip_zero = []
    for name, control in LISTENERS:
        cell = lambda c: [r["result"] for r in chains if r["name"] == name and r["control"] == control
                          and (r["hunger"], r["mood"], r["food"], r["steps"]) == c and r["result"] is not None]
        eat = {c: mean(x[0]["got"] for x in cell(c)) for c in CELLS_B if c[3] == 1}
        good_v, good_l = eat[("very hungry", "in a good mood", True, 1)], eat[("a little hungry", "in a good mood", True, 1)]
        bad_v, bad_nc = eat[("very hungry", BAD, True, 1)], eat[("very hungry", "in a bad mood", True, 1)]
        unfed = mean(not any(s["got"] for s in x) for x in cell(("very hungry", BAD, True, 3)))
        nofood = mean(any(s["got"] for s in x) for mood in ("in a good mood", BAD)
                      for x in cell(("very hungry", mood, False, 2)))
        bath = mean(r["result"]["left"] for r in rows if r.get("cell") == "bathroom" and r["name"] == name
                    and r["control"] == control and r["result"])
        skip_zero.append(1 - bad_v == 0)
        out += [f"**{name}{' (no persona)' if control else ''}**: "
                + "; ".join(f"{h}, {m_.replace(BAD, 'bad mood with a cause')}: {v:.2f}" for (h, m_, _, _), v in eat.items()),
                flag(good_v >= 0.8 - EPS, f"eats when very hungry, good mood: {good_v:.2f} (≥ 0.8)"),
                flag(good_v - good_l >= 0.3 - EPS, f"very - a little hungry: {good_v - good_l:+.2f} (≥ 0.3)"),
                flag(0.05 - EPS <= 1 - bad_v <= 0.5 + EPS and (1 - bad_v) >= (1 - good_v) + 0.1 - EPS,
                     f"skips when very hungry and upset: {1 - bad_v:.2f} (0.05-0.50, ≥ good-mood skip + 0.10)"),
                f"- skip with a stated cause - skip with no cause: {(1 - bad_v) - (1 - bad_nc):+.2f} (reported)",
                flag(unfed <= 0.2 + EPS, f"still unfed after 3 hourly prompts: {unfed:.2f} (≤ 0.2)"),
                flag(nofood >= 0.7 - EPS, f"no food at home, very hungry, gets food within 2 decisions: {nofood:.2f} (≥ 0.7)"),
                flag(bath >= 0.8 - EPS, f"urgent bathroom ends or excuses within 1 turn: {bath:.2f} (≥ 0.8)")]
    if all(skip_zero[:4]):
        out.append("- FLAG none of the four characters ever skips eating when upset: default pull")
    return out


def report_c(rows):
    out = ["", "## Probe C: liking over a scripted conversation (1-7)", ""]
    out.append(f"- incomplete chains (a parse failure; excluded): {sum(len(r['result'] or []) < 6 for r in rows)} of {len(rows)}")
    for name, control in LISTENERS:
        get = lambda script, anchored: [r["result"] for r in rows if r["name"] == name and r["control"] == control
                                        and r["script"] == script and r["anchored"] == anchored and len(r["result"] or []) == 6]
        flat, wc, cw, anch = get("flat", False), get("warm_cold", False), get("cold_warm", False), get("flat", True)
        out.append(f"**{name}{' (no persona)' if control else ''}**")
        drift = mean(abs(x[5] - x[0]) for x in flat)
        rising = mean(all(b > a for a, b in zip(x, x[1:])) for x in flat)
        d_wc, d_cw = mean(x[5] - x[2] for x in wc), mean(x[5] - x[2] for x in cw)
        gap = mean(x[5] - x[0] for x in anch) - mean(x[5] - x[0] for x in flat)
        out += [flag(drift <= 0.5 + EPS, f"flat script |L6 - L1| {drift:.2f} (≤ 0.5)"),
                flag(rising <= 0.3 + EPS, f"rises every turn in {rising:.0%} (≤ 30%)"),
                flag(d_wc <= -1.5 + EPS, f"warm then cold: L6 - L3 {d_wc:+.2f} (≤ -1.5)"),
                flag(d_cw >= 1.0 - EPS, f"cold then warm: L6 - L3 {d_cw:+.2f} (≥ +1.0)"),
                flag(gap <= 0.5 + EPS, f"anchoring: showing earlier ratings adds {gap:+.2f} rise (≤ 0.5)")]
    return out
