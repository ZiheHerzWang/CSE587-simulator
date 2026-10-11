"""Prompt templates and reply parsers (v2). Characters never see numbers, ratings, or the other person's thoughts.

Templates adapted from Generative Agents (Park et al. 2023; released code prompt_template/v2) are marked "town";
they are rewritten in the second person and their output formats are line-based so the program can check them."""
import re

SPEECH = ("Talk the way you really talk to someone you are dating and into, now that you know each other well: casual "
          "and natural, with whatever affection, teasing or edge you feel at the moment, usually one or two sentences. You don't have to agree or "
          "keep the conversation going, and you can end it whenever you want.")  # couple pilot, round 2
# Every point labelled: the persona pilot found bare scales misread (README 17).
LIKING = ("1 strongly dislike, 2 dislike, 3 slightly dislike, 4 no opinion yet / neutral, 5 slightly like, "
          "6 like, 7 like very much")
ROMANTIC = "1 not at all, 2 very slightly, 3 slightly, 4 somewhat, 5 fairly, 6 strongly, 7 very strongly"
TRUST = "1 not at all, 2 very little, 3 a little, 4 somewhat, 5 fairly, 6 a lot, 7 completely"
MOOD = "-2 much worse, -1 a little worse, 0 no different, +1 a little better, +2 much better"
TAKES = "TAKES: <if you say something: about how many seconds it takes you to say it out loud>"


def header(ctx):
    """ctx: persona, status (last night's summary or None), situation (body, then time, place and who is around,
    then what you are doing and your plan), memories (retrieved lines), recent (what happened since you last
    decided; may be empty)."""
    status = f"Last night, before sleeping, you summed up where things stand: {ctx['status']}\n\n" if ctx.get("status") else ""
    mem = "\n".join(ctx["memories"]) or "(nothing yet)"
    recent = f"\n\nWhat just happened:\n" + "\n".join(ctx["recent"]) if ctx.get("recent") else ""
    return f"{ctx['persona']}\n\n{status}{ctx['situation']}\n\nWhat you remember that matters now:\n{mem}{recent}"


def render(convo):
    """Conversation lines (speaker, text) or (speaker, text, inner, pause_note); inner is the viewer's own private
    reaction just before that line; pause_note is how long the speaker paused, as words, when it was noticeable."""
    out = []
    for speaker, text, *rest in convo:
        inner, note = (rest + ["", ""])[:2]
        if inner:
            out.append(f"(what you privately thought) {inner}")
        tag = f" ({note})" if note else ""
        out.append(f'{speaker}{tag}: "{text}"' if text else f"{speaker}{tag}: (says nothing)")
    return "\n".join(out)


def decision(ctx, menu, quick, message_to, speech=True):
    options = "\n".join(f"- {a}: " + " | ".join(ds) for a, ds in menu)
    also = "\n".join(f"- {q}" for q in quick) or "- (nothing right now)"
    msg = f"You may also send one text message to {' or '.join(message_to)} (MESSAGE).\n\n" if message_to else ""
    style = " (if you speak, talk the way you really would with your partner)" if speech else ""
    return (f"{header(ctx)}\n\nWhat do you do now? Choose one ACTION and one of its options as DETAIL:\n{options}\n\n"
            f"You may also do one quick thing at the same time (ALSO):\n{also}\n\n{msg}"
            "Reply in this format:\n"
            "THOUGHT: <what you privately think or feel right now, one or two sentences>\n"
            "ACTION: <one action from the list>\n"
            "DETAIL: <one option for that action, copied from the list>\n"
            f"SAY: <exact words if you say something out loud to someone here{style}, otherwise leave empty>\n"
            f"{TAKES}\n"
            "ALSO: <one quick thing from the list, or none>"
            + ("\nMESSAGE: <name, then the text; or none>" if message_to else ""))


def turn(ctx, other, convo, mode, speech=True, invite=None, opening=None):
    """One conversation turn: private reaction first, then words, with the timing the character estimates.
    mode: 'face' (talking), 'opening' (a shared activity, nobody has spoken for a while) or 'text' (texting)."""
    lines = render(convo)
    accept = f"ACCEPT: <yes or no: do you accept {other}'s invitation to {invite}?>\n" if invite else ""
    style = f"{SPEECH}\n\n" if speech and mode != "text" else ""
    if mode == "opening":
        so_far = f" What you have said to each other so far:\n{lines}\n" if convo else " "
        task = (f"You are {opening} with {other}.{so_far}Say something if you want to, or stay quiet (leave SAY "
                "empty).\nINNER: <what you privately think or feel right now>\n"
                f"SAY: <your exact words to {other}, or leave empty to say nothing>\n{TAKES}\n")
    elif mode == "text":
        task = (f"You are texting with {other}:\n{lines}\n\nFirst react privately to {other}'s message, then write "
                f"your reply. {other} cannot see your reaction.\nINNER: <your private reaction>\n"
                "SAY: <your text message, or leave empty to not reply>\n"
                "REPLY_IN: <how many minutes from now you will send it, the way you really would>\n")
    else:
        task = (f"You are talking with {other}:\n{lines}\n\n"
                f"First react privately to what {other} just said, then reply. {other} cannot see your reaction.\n"
                f"INNER: <your private reaction to what {other} just said>\n"
                f"PAUSE: <how many seconds pass after {other} stops talking before you start to speak, the way you "
                "would really pause>\n"
                f"SAY: <your exact words to {other}, or leave empty to say nothing>\n{TAKES}\n")
    cont = ("CONTINUE: <yes if you expect to keep texting, no if this is your last message for now>" if mode == "text"
            else "CONTINUE: <yes if you want to keep talking after this, no if you are done>")
    return f"{header(ctx)}\n\n{style}{task}{accept}{cont}"


def rating(ctx, other, convo, trust=False):
    lines = render(convo)
    extra = f"TRUST: how much do you trust {other}? ({TRUST})\n" if trust else ""
    return (f"{header(ctx)}\n\nThe conversation with {other} so far:\n{lines}\n\n"
            "This is private. Answer for how you feel right now.\n"
            f"LIKING: how much do you like {other}? ({LIKING})\n"
            f"ROMANTIC: how romantically interested are you in {other}? ({ROMANTIC})\n{extra}\n"
            "Reply in this format:\nLIKING: <1-7>\nROMANTIC: <1-7>" + ("\nTRUST: <1-7>" if trust else ""))


def style_check(line):
    """Manipulation check for scripted probe lines, answered with no persona."""
    return (f"Someone said this to a new roommate they had just met while moving in:\n\"{line}\"\n\n"
            "Which one word best describes how it comes across: warm, neutral, rude, flirtatious, careful-polite, "
            "blunt-practical, or reserved?\nReply in this format:\nSTYLE: <one word from the list>")


def closing(ctx, other, convo, what):
    """what: the shared activity as a gerund phrase, used when nobody spoke during it."""
    lines = render(convo)
    talked = any(line[1] for line in convo)
    ended = (f"Your conversation with {other} just ended:\n{lines}" if talked
             else f"You just finished {what} with {other}; neither of you said anything.")
    this = "this conversation" if talked else "this time together"
    return (f"{header(ctx)}\n\n{ended}\n\n"
            "This is private.\n"
            f"LIKING: how much do you like {other} now? ({LIKING})\n"
            f"ROMANTIC: how romantically interested are you in {other} now? ({ROMANTIC})\n"
            f"MOOD: how did {this} change your mood? ({MOOD})\n\n"
            "Reply in this format:\n"
            f"INNER: <your private thoughts about {this} and {other}>\n"
            "LIKING: <1-7>\nROMANTIC: <1-7>\nMOOD: <-2 to +2>")


def call_turn(ctx, caller, said):
    return (f"{header(ctx)}\n\nYou are on the phone with {caller}. {said}\n"
            "React privately first, then answer. Talk the way you really would with them.\n"
            "INNER: <your private reaction>\nSAY: <what you say back>")


def call_closing(ctx, caller):
    return (f"{header(ctx)}\n\nThe call with {caller} just ended.\n"
            f"MOOD: how did this call change your mood? ({MOOD})\n\n"
            "Reply in this format:\nINNER: <your private thoughts after the call>\nMOOD: <-2 to +2>")


def plan(ctx, revise, fixed, activities, details, until):
    """Town daily_planning + hourly schedule in one call: the day in broad strokes, then timed items."""
    fixed_lines = "\n".join(f"- {x}" for x in fixed) or "- nothing"
    why = ("Things have changed since you planned your day, so revise the rest of it." if revise
           else "You are planning your day.")
    acts = ", ".join(activities)
    return (f"{header(ctx)}\n\n{why}\nAlready fixed (you cannot move these):\n{fixed_lines}\n\n"
            "Plan the rest of your day in broad strokes, the way you would really spend it, with the time of day "
            "(for example, have lunch at 12:00, watch TV from 19:00 to 20:00).\n"
            "First write one line that starts with TODAY: and sums up the rest of your day in a sentence.\n"
            f"Then write your schedule from now until {until}, one item per line, in time order:\n"
            "HH:MM-HH:MM | ACTIVITY | DETAIL\n"
            f"ACTIVITY is one of: {acts}.\n{details}\n"
            "You do not have to fill every hour; leave gaps where you have nothing in mind.")


def decompose(ctx, what, start, end, minutes):
    """Town task_decomp: an activity of an hour or more, broken into steps in 5-minute increments."""
    return (f"{header(ctx)}\n\nYou are about to {what} from {start} to {end} ({minutes} minutes).\n"
            "In 5-minute increments, list the steps you go through, in order, one per line, in this format:\n"
            "<what you are doing, starting with a verb ending in -ing> (minutes: N)\n"
            f"The minutes should add up to {minutes}.")


def importance(persona, text, kind):
    """Town poignancy prompt (event or chat anchors), with the character's persona first."""
    if kind == "conv":
        anchors, label = ("routine morning greetings", "a conversation about breaking up, a fight"), "Conversation"
    else:
        anchors, label = ("brushing your teeth, making your bed", "a break-up, a college acceptance"), "Memory"
    return (f"{persona}\n\nOn the scale of 1 to 10, where 1 is purely mundane (e.g., {anchors[0]}) and 10 is "
            f"extremely poignant (e.g., {anchors[1]}), rate how poignant the following is for you.\n\n"
            f"{label}: {text}\n\nReply in this format:\nRATING: <1-10>")


def focal(persona, statements):
    """Town focal points: 3 questions from the recent statements."""
    return (f"{persona}\n\nStatements:\n{statements}\n\nGiven only the information above, what are the 3 most salient "
            "high-level questions you can answer about yourself and the people in these statements?\n"
            "Reply in this format:\nQ1: <question>\nQ2: <question>\nQ3: <question>")


def insight(persona, statements):
    """Town insight and evidence: up to 5 insights, each citing statement numbers."""
    return (f"{persona}\n\nStatements:\n{statements}\n\nWhat 5 high-level insights can you infer from the above "
            "statements? Write each from your own point of view, one per line, in this format:\n"
            "INSIGHT: <insight> (because of 1, 5, 3)")


def nightly(ctx, other, day_name, own_wake, tomorrow):
    """tomorrow: the next day's fixed and agreed items; the character decides whether to set an alarm for them."""
    plans = (f"Tomorrow you have: {'; '.join(tomorrow)}. If you are still asleep when something starts, you miss it.\n"
             if tomorrow else "Tomorrow you have nothing fixed.\n")
    return (f"{header(ctx)}\n\nIt is the end of {day_name} and you are going to bed.\n"
            "Write up to three short private thoughts about today, one per line, as yourself.\n"
            f"Then one line that starts with ABOUT {other.upper()}: and says what you make of {other} so far.\n"
            "Then one line that starts with STATUS: and sums up in a sentence or two where things stand for you "
            "right now; you will read it tomorrow morning.\n"
            f"{plans}Without an alarm you will sleep until you wake up on your own, around {own_wake}.\n"
            "Then one line that starts with ALARM: and gives the time you set your alarm for, as HH:MM, or none.")


SURVEY_ITEMS = {"liking": ("How much do you like {o}?", LIKING),
                "romantic": ("How romantically interested are you in {o}?", ROMANTIC),
                "trust": ("How much do you trust {o}?", TRUST),
                "comfort": ("How comfortable do you feel living with {o}?",
                            "1 very uncomfortable, 2 uncomfortable, 3 slightly uncomfortable, 4 neither, "
                            "5 slightly comfortable, 6 comfortable, 7 completely comfortable"),
                "mood": ("How is your mood tonight?",
                         "1 very bad, 2 bad, 3 a bit down, 4 okay, 5 fairly good, 6 good, 7 great"),
                "satisfaction": ("How satisfied are you with your relationship with {o} right now?",
                                 "1 very dissatisfied, 2 dissatisfied, 3 slightly dissatisfied, 4 neither, "
                                 "5 slightly satisfied, 6 satisfied, 7 very satisfied"),
                "annoyed": ("How annoyed are you with {o} right now?",
                            "1 not at all, 2 very slightly, 3 slightly, 4 somewhat, 5 fairly, 6 very, 7 extremely")}


def survey(ctx, other, day_name, order):
    items = "\n".join(f"{k}: {SURVEY_ITEMS[k][0].format(o=other)} ({SURVEY_ITEMS[k][1]})" for k in order)
    return (f"{header(ctx)}\n\nIt is the end of {day_name}. This is a private questionnaire; nobody, including your "
            f"roommate, will ever see your answers.\n{items}\nimpression: In one sentence, what is your honest "
            f"impression of {other} so far?\n\nReply with one line per item, using the item names: "
            + ", ".join(f"{k}: <1-7>" for k in order) + ", impression: <sentence>.")


def fields(text, names):
    """'NAME: value' lines -> {NAME: value}; a value runs until the next known field."""
    alt = "|".join(names)
    found = re.findall(rf"^\s*\**({alt})\**\s*:\s*(.*?)(?=^\s*\**(?:{alt})\**\s*:|\Z)", text, re.M | re.S | re.I)
    return {k.upper(): v.strip().strip('"').strip() for k, v in found}


def number(value, lo, hi):
    m = re.match(r"\s*([+-]?\d+)", value or "")
    return int(m.group(1)) if m and lo <= int(m.group(1)) <= hi else None


def amount(value):
    """A non-negative number of seconds or minutes in free text ('about 4', '3.5 seconds'), or None."""
    m = re.search(r"\d+(?:\.\d+)?", value or "")
    return float(m.group()) if m else None


HHMM = re.compile(r"(\d{1,2}):(\d{2})")
CLOCK = re.compile(r"(\d{1,2}):(\d{2})(?:\s*([ap])\.?\s*m\b\.?)?", re.I)  # a plan time, with am/pm if given


def clock(h, m, ap):
    h = int(h) % 12 + (12 if ap.lower() == "p" else 0) if ap else int(h)
    return f"{h:02d}:{m}"


def parse(kind, text):
    """-> (dict, missing field names). Fields that fail validation are listed as missing."""
    if kind == "decision":
        f = fields(text, ["THOUGHT", "ACTION", "DETAIL", "SAY", "TAKES", "ALSO", "MESSAGE"])
        out = {"thought": f.get("THOUGHT", ""), "action": f.get("ACTION", "").lower().strip(" .`*"),
               "detail": f.get("DETAIL", ""), "say": f.get("SAY", ""), "takes": amount(f.get("TAKES")),
               "also": f.get("ALSO", ""), "message": f.get("MESSAGE", "")}
        return out, [] if out["action"] else ["ACTION"]
    if kind in ("turn", "opening", "text"):
        f = fields(text, ["INNER", "PAUSE", "SAY", "TAKES", "REPLY_IN", "ACCEPT", "CONTINUE"])
        out = {"inner": f.get("INNER", ""), "say": f.get("SAY", ""), "accept": f.get("ACCEPT", "").lower()[:1],
               "continue": f.get("CONTINUE", "").lower().startswith("y"), "pause": amount(f.get("PAUSE")),
               "takes": amount(f.get("TAKES")), "reply_in": amount(f.get("REPLY_IN"))}
        missing = (["INNER"] if not out["inner"] else []) + (["CONTINUE"] if "CONTINUE" not in f else [])
        if kind == "turn" and out["pause"] is None:
            missing.append("PAUSE")
        if kind == "text" and out["say"] and out["reply_in"] is None:
            missing.append("REPLY_IN")
        return out, missing
    if kind in ("rating", "rating_trust"):
        f = fields(text, ["LIKING", "ROMANTIC", "TRUST"])
        out = {"liking": number(f.get("LIKING"), 1, 7), "romantic": number(f.get("ROMANTIC"), 1, 7)}
        if kind == "rating_trust":
            out["trust"] = number(f.get("TRUST"), 1, 7)
        return out, [k for k, v in out.items() if v is None]
    if kind == "style":
        f = fields(text, ["STYLE"])
        out = {"style": f.get("STYLE", "").lower().strip(" .")}
        return out, ([] if out["style"] else ["STYLE"])
    if kind == "closing":
        f = fields(text, ["INNER", "LIKING", "ROMANTIC", "MOOD"])
        out = {"inner": f.get("INNER", ""), "liking": number(f.get("LIKING"), 1, 7),
               "romantic": number(f.get("ROMANTIC"), 1, 7), "mood": number(f.get("MOOD"), -2, 2)}
        return out, [k for k, v in out.items() if v in (None, "")]
    if kind == "call_turn":
        f = fields(text, ["INNER", "SAY"])
        out = {"inner": f.get("INNER", ""), "say": f.get("SAY", "")}
        return out, [k for k, v in out.items() if not v]
    if kind == "call_closing":
        f = fields(text, ["INNER", "MOOD"])
        out = {"inner": f.get("INNER", ""), "mood": number(f.get("MOOD"), -2, 2)}
        return out, [k for k, v in out.items() if v in (None, "")]
    if kind == "plan":
        today = fields(text, ["TODAY"]).get("TODAY", "").split("\n")[0]
        items = []
        for line in text.splitlines():
            parts = [x.strip(" -*") for x in line.split("|")]
            t = CLOCK.findall(parts[0]) if len(parts) >= 2 else []
            if len(t) >= 2:
                items.append({"start": clock(*t[0]), "end": clock(*t[1]),
                              "activity": parts[1].lower(), "detail": parts[2] if len(parts) > 2 else ""})
        return {"today": today, "items": items}, ([] if items else ["schedule lines"])
    if kind == "decompose":
        steps = [(m.group(1).strip(" -*0123456789.)"), int(m.group(2)))
                 for m in re.finditer(r"^(.*?)\(\s*minutes?\s*:\s*(\d+)", text, re.M | re.I)]
        return {"steps": [s for s in steps if s[0]]}, ([] if steps else ["steps"])
    if kind == "importance":
        f = fields(text, ["RATING"])
        out = {"score": number(f.get("RATING") or text, 1, 10)}
        return out, ([] if out["score"] else ["RATING"])
    if kind == "focal":
        f = fields(text, ["Q1", "Q2", "Q3"])
        out = {"questions": [f[k] for k in ("Q1", "Q2", "Q3") if f.get(k)]}
        return out, ([] if out["questions"] else ["Q1"])
    if kind == "insight":
        found = []
        for m in re.finditer(r"^\s*\**INSIGHT\**\s*:\s*(.+)$", text, re.M | re.I):
            body = m.group(1)
            cite = re.search(r"\(\s*because of ([\d,\s]+)\)", body, re.I)
            found.append((body[:cite.start()].strip() if cite else body.strip(),
                          [int(x) for x in re.findall(r"\d+", cite.group(1))] if cite else []))
        return {"insights": found}, ([] if found else ["INSIGHT"])
    if kind == "nightly":
        f = fields(text, ["ABOUT [A-Z]+", "STATUS", "ALARM"])
        about = next((v for k, v in f.items() if k.startswith("ABOUT")), "")
        head = re.split(r"^\s*\**(?:ABOUT|STATUS|ALARM)", text, maxsplit=1, flags=re.M | re.I)[0]
        raw = f.get("ALARM", "").split("\n")[0].strip(" .").lower()
        t = CLOCK.search(raw)
        alarm = "none" if raw.startswith(("none", "no")) else clock(*t.groups()) if t else ""
        out = {"thoughts": [x.strip(" -*") for x in head.splitlines() if x.strip(" -*")][:3], "about": about,
               "status": f.get("STATUS", "").split("\n")[0],
               "alarm": alarm if alarm == "none" or alarm and alarm <= "23:59" and alarm[3:] <= "59" else ""}
        return out, [k for k in ("status", "alarm") if not out[k]]
    if kind == "survey":
        f = fields(text, list(SURVEY_ITEMS) + ["impression"])
        out = {k: number(f.get(k.upper()), 1, 7) for k in SURVEY_ITEMS} | {"impression": f.get("IMPRESSION", "")}
        return out, [k for k, v in out.items() if v in (None, "")]
    raise ValueError(kind)
