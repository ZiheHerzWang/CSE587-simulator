"""Prompt templates and reply parsers. Characters never see numbers, ratings, or the other person's thoughts."""
import re

SPEECH = ("Talk the way you would really talk to a new roommate you just met: short and casual, usually one or two "
          "sentences. Most people are polite but brief with someone they will live with. You don't have to be "
          "enthusiastic, agree, share personal things, or keep the conversation going, and you can end it whenever "
          "you want.")
# Every point labelled: the persona pilot found bare scales misread (README 17).
LIKING = ("1 strongly dislike, 2 dislike, 3 slightly dislike, 4 no opinion yet / neutral, 5 slightly like, "
          "6 like, 7 like very much")
ROMANTIC = "1 not at all, 2 very slightly, 3 slightly, 4 somewhat, 5 fairly, 6 strongly, 7 very strongly"
TRUST = "1 not at all, 2 very little, 3 a little, 4 somewhat, 5 fairly, 6 a lot, 7 completely"
MOOD = "-2 much worse, -1 a little worse, 0 no different, +1 a little better, +2 much better"


def header(ctx):
    """ctx: persona, situation (body, then time, place and who is around), history (list of lines), yesterday
    (reflection text or None). C22 order, except that yesterday's reflection closes the shared header instead of
    following the current conversation (DECISIONS.md)."""
    today = "\n".join(ctx["history"]) or "(nothing yet)"
    past = f"\n\nLast night, before sleeping, you thought:\n{ctx['yesterday']}" if ctx.get("yesterday") else ""
    return (f"{ctx['persona']}\n\n{ctx['situation']}\n\nToday so far (what you saw, heard and said, and what you "
            f"privately thought):\n{today}{past}")


def render(convo):
    """Conversation lines (speaker, text) or (speaker, text, inner); inner is the viewer's own private reaction
    just before that line, so each turn shows what this character thought and then said."""
    out = []
    for speaker, text, *inner in convo:
        if inner and inner[0]:
            out.append(f"(what you privately thought) {inner[0]}")
        out.append(f'{speaker}: "{text}"' if text else f"{speaker}: (says nothing)")
    return "\n".join(out)


def decision(ctx, menu, quick, message_to, speech=True):
    options = "\n".join(f"- {a}: " + " | ".join(ds) for a, ds in menu)
    also = "\n".join(f"- {q}" for q in quick) or "- (nothing right now)"
    msg = f"You may also send one text message to {' or '.join(message_to)} (MESSAGE).\n\n" if message_to else ""
    style = " (if you speak, keep it short and casual, the way you would really talk to a new roommate)" if speech else ""
    return (f"{header(ctx)}\n\nWhat do you do now? Choose one ACTION and one of its options as DETAIL:\n{options}\n\n"
            f"You may also do one quick thing in the same half hour (ALSO):\n{also}\n\n{msg}"
            "Reply in this format:\n"
            "THOUGHT: <what you privately think or feel right now, one or two sentences>\n"
            "ACTION: <one action from the list>\n"
            "DETAIL: <one option for that action, copied from the list>\n"
            f"SAY: <exact words if you say something out loud to someone here{style}, otherwise leave empty>\n"
            "ALSO: <one quick thing from the list, or none>"
            + ("\nMESSAGE: <name, then the text; or none>" if message_to else ""))


def turn(ctx, other, convo, speech=True, invite=None, opening=None, texting=False):
    """One conversation turn: private reaction first, then words. opening = what the shared activity is, when nobody
    has spoken yet this half hour; invite = the invitation this character must answer."""
    lines = render(convo)
    if opening:
        so_far = f" What you have said to each other so far:\n{lines}\n" if convo else " "
        task = (f"You are {opening} with {other}.{so_far}Say something if you want to, or stay quiet (leave SAY "
                "empty).\nINNER: <what you privately think or feel right now>\n")
    else:
        task = (f"You are {'texting' if texting else 'talking'} with {other}:\n{lines}\n\n"
                f"First react privately to what {other} just said, then reply. {other} cannot see your reaction.\n"
                f"INNER: <your private reaction to what {other} just said>\n")
    accept = (f"ACCEPT: <yes or no: do you accept {other}'s invitation to {invite}?>\n" if invite else "")
    style = f"{SPEECH}\n\n" if speech else ""
    return (f"{header(ctx)}\n\n{style}{task}"
            f"SAY: <your exact words to {other}, or leave empty to say nothing>\n{accept}"
            "CONTINUE: <yes if you want to keep talking after this, no if you are done>")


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


def reflection(ctx, other, day_name):
    return (f"{header(ctx)}\n\nIt is the end of {day_name} and you are going to bed.\n"
            "Write up to three short private thoughts about today, one per line, as yourself.\n"
            f"Then one line that starts with ABOUT {other.upper()}: and says what you make of {other} so far.\n"
            "Then one line that starts with PLAN: about tomorrow.")


SURVEY_ITEMS = {"liking": ("How much do you like {o}?", LIKING),
                "romantic": ("How romantically interested are you in {o}?", ROMANTIC),
                "trust": ("How much do you trust {o}?", TRUST),
                "comfort": ("How comfortable do you feel living with {o}?",
                            "1 very uncomfortable, 2 uncomfortable, 3 slightly uncomfortable, 4 neither, "
                            "5 slightly comfortable, 6 comfortable, 7 completely comfortable"),
                "mood": ("How is your mood tonight?",
                         "1 very bad, 2 bad, 3 a bit down, 4 okay, 5 fairly good, 6 good, 7 great")}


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


def parse(kind, text):
    """-> (dict, missing field names). Fields that fail validation are listed as missing."""
    if kind == "decision":
        f = fields(text, ["THOUGHT", "ACTION", "DETAIL", "SAY", "ALSO", "MESSAGE"])
        out = {"thought": f.get("THOUGHT", ""), "action": f.get("ACTION", "").lower().strip(" .`*"),
               "detail": f.get("DETAIL", ""), "say": f.get("SAY", ""), "also": f.get("ALSO", ""),
               "message": f.get("MESSAGE", "")}
        return out, [] if out["action"] else ["ACTION"]
    if kind == "turn":
        f = fields(text, ["INNER", "SAY", "ACCEPT", "CONTINUE"])
        out = {"inner": f.get("INNER", ""), "say": f.get("SAY", ""), "accept": f.get("ACCEPT", "").lower()[:1],
               "continue": f.get("CONTINUE", "").lower().startswith("y")}
        return out, (["INNER"] if not out["inner"] else []) + (["CONTINUE"] if "CONTINUE" not in f else [])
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
    if kind == "reflection":
        return {"text": text.strip()}, ([] if text.strip() else ["text"])
    if kind == "survey":
        f = fields(text, list(SURVEY_ITEMS) + ["impression"])
        out = {k: number(f.get(k.upper()), 1, 7) for k in SURVEY_ITEMS} | {"impression": f.get("IMPRESSION", "")}
        return out, [k for k, v in out.items() if v in (None, "")]
    raise ValueError(kind)
