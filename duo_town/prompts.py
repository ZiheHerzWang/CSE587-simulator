"""Prompt templates and reply parsers (duo town). Characters never see numbers, ratings, or the other person's thoughts.

Templates adapted from Generative Agents (Park et al. 2023; released code prompt_template/v2) are marked "town";
they are rewritten in the second person and their output formats are line-based so the program can check them."""
import re

SPEECH = {
    "strangers": "Talk the way you would really talk to a new roommate you just met: short and casual, usually one or "
                 "two sentences. You don't have to be enthusiastic, agree, share personal things, or keep the "
                 "conversation going, and you can end it whenever you want.",  # round 2: no 'polite but brief' line
    "couple": "Talk the way you really talk to someone you are dating and into, now that you know each other well: "
              "casual and natural, with whatever affection, teasing or edge you feel at the moment, usually one or two "
              "sentences. You don't have to agree or keep the conversation going, and you can end it whenever you want.",
}
# Every point labelled: the persona pilot found bare scales misread (README 17).
LIKING = ("1 strongly dislike, 2 dislike, 3 slightly dislike, 4 no opinion yet / neutral, 5 slightly like, "
          "6 like, 7 like very much")
ROMANTIC = "1 not at all, 2 very slightly, 3 slightly, 4 somewhat, 5 fairly, 6 strongly, 7 very strongly"
TRUST = "1 not at all, 2 very little, 3 a little, 4 somewhat, 5 fairly, 6 a lot, 7 completely"
MOOD = "-2 much worse, -1 a little worse, 0 no different, +1 a little better, +2 much better"
TAKES = "TAKES: <if you say something: about how many seconds it takes you to say it out loud>"
TYPES = "eat, snack, drink, bathroom, sleep, nap, exercise, work, other"
LINE = "HH:MM-HH:MM | place | what you do | type"


def line_help(other):
    return (f"place is your room, {other}'s room, the kitchen/living room, or out: <where> (for example, out: the "
            "grocery store). what you do is a short phrase that starts with an -ing verb and does not use I, me or my "
            "(for example, cooking pasta for dinner). type says what the activity does for your body: eat whenever "
            "you have a meal during it, even while doing something else; otherwise snack, drink, bathroom, sleep, nap, "
            "exercise, work, or other. Every line ends with its type.")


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


def react(ctx, other, can_talk, speech, message_to, now):
    """Town reaction (decide_to_talk and decide_to_react in one question): keep going, talk, or do something else."""
    talk = f"- talk: start talking to {other} now (write your first words in SAY)\n" if can_talk else ""
    style = f"{speech}\n\n" if can_talk else ""
    say = (f"SAY: <if you talk: your exact first words to {other}; if you change and {other} is here, anything you say "
           "as you do it; otherwise leave empty>" if can_talk else
           f"SAY: <if you change and {other} is here, anything you say as you do it; otherwise leave empty>")
    choices = "continue, talk or change" if can_talk else "continue or change"
    return (f"{header(ctx)}\n\n{style}Do you react to this, and how? You can:\n"
            "- continue: keep doing what you are doing and go on with your plan\n"
            f"{talk}- change: stop and do something else now (write it in NOW)\n"
            f"You may also send one text message to {' or '.join(message_to)} (MESSAGE).\n\n"
            "Reply in this format:\n"
            "THOUGHT: <what you privately think or feel right now, one or two sentences>\n"
            f"REACT: <{choices}>\n{say}\n{TAKES}\n"
            f"NOW: <if you change: one line, {LINE}, starting at {now}; otherwise leave empty>\n"
            "MESSAGE: <name, then the text; or none>\n"
            f"In NOW, {line_help(other)}")


def compose(ctx, message_to):
    """Round 2: an activity with the phone in hand (texting, scrolling) is a moment to text someone, or no one."""
    return (f"{header(ctx)}\n\nYou have your phone in your hands. You can text {' or '.join(message_to)}, or no one.\n\n"
            "Reply in this format:\nTHOUGHT: <what you privately think right now, one sentence>\n"
            "MESSAGE: <name, then the text; or none>")


def turn(ctx, other, convo, mode, speech, now=None):
    """One conversation turn: private reaction first, then words, with the timing the character estimates.
    mode: 'face' (talking) or 'text' (texting; a text may also make you stop and do something else now)."""
    lines = render(convo)
    if mode == "text":
        task = (f"You are texting with {other}:\n{lines}\n\nFirst react privately to {other}'s message, then write "
                f"your reply. {other} cannot see your reaction.\nINNER: <your private reaction>\n"
                "SAY: <your text message, or leave empty to not reply>\n"
                "REPLY_IN: <how many minutes from now you will send it, the way you really would>\n")
        cont = ("CONTINUE: <yes if you expect to keep texting, no if this is your last message for now>\n"
                f"NOW: <only if this makes you stop what you are doing and do something else now: one line, {LINE}, "
                f"starting at {now}; otherwise leave empty>\nIn NOW, {line_help(other)}")
        return f"{header(ctx)}\n\n{task}{cont}"
    task = (f"You are talking with {other}:\n{lines}\n\n"
            f"First react privately to what {other} just said, then reply. {other} cannot see your reaction.\n"
            f"INNER: <your private reaction to what {other} just said>\n"
            f"PAUSE: <how many seconds pass after {other} stops talking before you start to speak, the way you "
            "would really pause>\n"
            f"SAY: <your exact words to {other}, or leave empty to say nothing>\n{TAKES}\n")
    return (f"{header(ctx)}\n\n{speech}\n\n{task}"
            "CONTINUE: <yes if you want to keep talking after this, no if you are done>")


def rating(ctx, other, convo):
    lines = render(convo)
    return (f"{header(ctx)}\n\nThe conversation with {other} so far:\n{lines}\n\n"
            "This is private. Answer for how you feel right now.\n"
            f"LIKING: how much do you like {other}? ({LIKING})\n"
            f"ROMANTIC: how romantically interested are you in {other}? ({ROMANTIC})\n\n"
            "Reply in this format:\nLIKING: <1-7>\nROMANTIC: <1-7>")


def closing(ctx, other, convo):
    lines = render(convo)
    return (f"{header(ctx)}\n\nYour conversation with {other} just ended:\n{lines}\n\n"
            "This is private.\n"
            f"LIKING: how much do you like {other} now? ({LIKING})\n"
            f"ROMANTIC: how romantically interested are you in {other} now? ({ROMANTIC})\n"
            f"MOOD: how did this conversation change your mood? ({MOOD})\n\n"
            "Reply in this format:\n"
            f"INNER: <your private thoughts about this conversation and {other}>\n"
            "LIKING: <1-7>\nROMANTIC: <1-7>\nMOOD: <-2 to +2>")


def call_turn(ctx, caller, said):
    return (f"{header(ctx)}\n\nYou are on the phone with {caller}. {said}\n"
            "React privately first, then answer. Talk the way you really would with them.\n"
            "INNER: <your private reaction>\nSAY: <what you say back>")


def call_closing(ctx, caller):
    return (f"{header(ctx)}\n\nThe call with {caller} just ended.\n"
            f"MOOD: how did this call change your mood? ({MOOD})\n\n"
            "Reply in this format:\nINNER: <your private thoughts after the call>\nMOOD: <-2 to +2>")


def plan(ctx, why, fixed, other, now):
    """Town daily_planning + hourly schedule in one call, free-form: each line says where, what and its type.
    why: None for the morning plan, else the reason the rest of the day is being revised."""
    fixed_lines = "\n".join(f"- {x}" for x in fixed) or "- nothing"
    head = f"{why} Revise the rest of your day." if why else "You are planning your day."
    return (f"{header(ctx)}\n\n{head}\nAlready fixed for today (work and other commitments; whether you keep them is "
            f"up to you):\n{fixed_lines}\n\n"
            "First write one line that starts with TODAY: and sums up the rest of your day in a sentence.\n"
            f"Then write your schedule from now ({now}) until you go to sleep tonight, one line per activity, in time "
            "order and without gaps, the way you would really spend it (meals, time alone, time with "
            f"{other}, anything you have agreed to do):\n{LINE}\n{line_help(other)}\n"
            "The last line is going to bed: its type is sleep, and it starts when you go to bed.")


def decompose(ctx, what, start, end, minutes):
    """Town task_decomp: an activity of an hour or more, broken into steps in 5-minute increments."""
    return (f"{header(ctx)}\n\nYou are about to spend {start} to {end} ({minutes} minutes) {what}.\n"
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
    """tomorrow: the next day's fixed items; the character decides whether to set an alarm for them."""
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
                "relation": ("What are you and {o} to each other right now?",
                             "1 strangers, 2 roommates who barely talk, 3 friendly roommates, 4 close friends, "
                             "5 more than friends but not a couple, 6 a couple"),
                "satisfaction": ("How satisfied are you with your relationship with {o} right now?",
                                 "1 very dissatisfied, 2 dissatisfied, 3 slightly dissatisfied, 4 neither, "
                                 "5 slightly satisfied, 6 satisfied, 7 very satisfied"),
                "annoyed": ("How annoyed are you with {o} right now?",
                            "1 not at all, 2 very slightly, 3 slightly, 4 somewhat, 5 fairly, 6 very, 7 extremely")}
SURVEY_TOP = {"relation": 6}   # every other item runs 1-7
SURVEYS = {"strangers": ("liking", "romantic", "trust", "comfort", "mood", "relation"),
           "couple": ("liking", "romantic", "trust", "comfort", "mood", "relation", "satisfaction", "annoyed")}


def survey(ctx, other, day_name, order):
    items = "\n".join(f"{k}: {SURVEY_ITEMS[k][0].format(o=other)} ({SURVEY_ITEMS[k][1]})" for k in order)
    return (f"{header(ctx)}\n\nIt is the end of {day_name}. This is a private questionnaire; nobody, including your "
            f"roommate, will ever see your answers.\n{items}\nimpression: In one sentence, what is your honest "
            f"impression of {other} so far?\n\nReply with one line per item, using the item names: "
            + ", ".join(f"{k}: <1-{SURVEY_TOP.get(k, 7)}>" for k in order) + ", impression: <sentence>.")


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


def schedule_line(line):
    """'HH:MM-HH:MM | place | what you do | type' -> its raw parts, or None. The program resolves place and time."""
    parts = [x.strip(" -*`\"") for x in (line or "").split("|")]
    t = CLOCK.findall(parts[0]) if len(parts) >= 3 else []
    if len(t) < 2 or not parts[2]:
        return None
    kind = re.findall(r"[a-z]+", parts[3].lower()) if len(parts) > 3 else []
    return {"start": clock(*t[0]), "end": clock(*t[1]), "place": parts[1], "what": parts[2],
            "type": kind[0] if kind else ""}


def parse(kind, text):
    """-> (dict, missing field names). Fields that fail validation are listed as missing."""
    if kind == "react":
        f = fields(text, ["THOUGHT", "REACT", "SAY", "TAKES", "NOW", "MESSAGE"])
        out = {"thought": f.get("THOUGHT", ""), "react": (f.get("REACT", "").lower().strip(" .`*").split() or [""])[0],
               "say": f.get("SAY", ""), "takes": amount(f.get("TAKES")), "now": f.get("NOW", "").split("\n")[0],
               "message": f.get("MESSAGE", "")}
        return out, [] if out["react"] else ["REACT"]
    if kind == "compose":
        f = fields(text, ["THOUGHT", "MESSAGE"])
        out = {"thought": f.get("THOUGHT", ""), "message": f.get("MESSAGE", "").split("\n")[0]}
        return out, [] if "MESSAGE" in f else ["MESSAGE"]
    if kind in ("turn", "text"):
        f = fields(text, ["INNER", "PAUSE", "SAY", "TAKES", "REPLY_IN", "CONTINUE", "NOW"])
        out = {"inner": f.get("INNER", ""), "say": f.get("SAY", ""),
               "continue": f.get("CONTINUE", "").lower().startswith("y"), "pause": amount(f.get("PAUSE")),
               "takes": amount(f.get("TAKES")), "reply_in": amount(f.get("REPLY_IN")),
               "now": f.get("NOW", "").split("\n")[0]}
        missing = (["INNER"] if not out["inner"] else []) + (["CONTINUE"] if "CONTINUE" not in f else [])
        if kind == "turn" and out["pause"] is None:
            missing.append("PAUSE")
        if kind == "text" and out["say"] and out["reply_in"] is None:
            missing.append("REPLY_IN")
        return out, missing
    if kind == "rating":
        f = fields(text, ["LIKING", "ROMANTIC"])
        out = {"liking": number(f.get("LIKING"), 1, 7), "romantic": number(f.get("ROMANTIC"), 1, 7)}
        return out, [k for k, v in out.items() if v is None]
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
        items = [x for x in map(schedule_line, text.splitlines()) if x]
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
        keys = [k for k in SURVEY_ITEMS if k.upper() in f]
        out = {k: number(f[k.upper()], 1, SURVEY_TOP.get(k, 7)) for k in keys} | {"impression": f.get("IMPRESSION", "")}
        return out, [k for k, v in out.items() if v in (None, "")]
    raise ValueError(kind)
