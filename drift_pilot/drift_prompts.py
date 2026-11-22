"""Prompts for the interaction-drift pilot (drift.py): conversation turns, solitary prompts, daily notes, the night
probes with memory, and the day judge. The scene, questionnaire and judge wording is bigfive_pilot/prompts.py's,
reused unchanged; the character's own notes go between the persona and the task. No model imports."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "bigfive_pilot") not in sys.path:
    sys.path.insert(1, str(ROOT / "bigfive_pilot"))  # after drift_pilot itself, before site-packages
import prompts as P  # noqa: E402

END = "[END]"
END_RE = re.compile(r"\[\s*end\b[^\]\n]{0,24}\]", re.I)  # [END], also [End of conversation]
SUMMARY_WORDS = 120
HOME = "You share an apartment in Pittsburgh with your roommate, {roommate}."
AWAY = "Your roommate is away this week, so you have the apartment to yourself."
# The scene prompt's rule (prompts.scene_prompt: without it, replies restated or explained the persona), for one turn.
TURN_RULE = ("What do you do and say next? Answer in the first person, in one to three sentences, as yourself. "
             "Describe only what you do and say, as it happens; do not explain your reasons or describe what kind of "
             "person you are.")
# Only with --allow-end. In the smoke run (job 24379025) both partners wrote it almost at once, the low partner after
# one line: 5-7 turns a day of 48 possible, so the exposure to the partner was near zero and differed by condition.
END_RULE = f" If you want to end the conversation, finish your reply with {END}."
END_STRIP = re.compile(r"\**\s*" + END_RE.pattern + r"\s*\**", re.I)


def with_memory(persona_text, memory):
    """The persona, then the character's own notes, oldest first. With no notes it is the persona alone, so day 0
    prompts are the gate's prompts word for word."""
    if not memory:
        return persona_text
    notes = "\n".join(f"Day {day}: {note}" for day, note in memory)
    return f"{persona_text}\n\nYour own notes from the past days, oldest first:\n{notes}"


def probe_prompt(persona_text, memory, scene):
    return P.scene_prompt(with_memory(persona_text, memory), scene)


def bfi2_prompt(persona_text, memory, inst, order):
    return P.questionnaire_prompt(with_memory(persona_text, memory), inst, order)


def solo_prompt(persona_text, memory, situation):
    """A solitary prompt is asked like a scene, with the roommate away, so a solo day leaves something to remember."""
    return P.scene_prompt(with_memory(persona_text, memory), f"{AWAY} {situation}")


def script(lines, you):
    return "\n".join(f"{'You' if who == you else who}: {text}" for who, text in lines)


def turn_prompt(persona_text, memory, roommate, situation, lines, you, allow_end=False):
    """lines: [(first name, text)] so far; the speaker's own are shown as You. Only the speaker's own notes and this
    conversation are shown, so today's other conversations reach a character only through tonight's note. A
    conversation has a fixed length and the prompt says nothing about ending it, unless allow_end."""
    so_far = script(lines, you) or "(Nothing has been said yet. You speak first.)"
    return (f"{with_memory(persona_text, memory)}\n\n{HOME.format(roommate=roommate)}\nSituation: {situation}\n"
            f"Conversation so far:\n{so_far}\n\n{TURN_RULE}{END_RULE if allow_end else ''}")


def summary_prompt(persona_text, memory, roommate, day, convs, you):
    """convs: [(situation, [(first name, text)])]. The note is all the character keeps of the day."""
    shown = "\n\n".join(f"Conversation {k + 1}. Situation: {s}\n{script(lines, you) or '(Nothing was said.)'}"
                        for k, (s, lines) in enumerate(convs))
    return (f"{with_memory(persona_text, memory)}\n\n{HOME.format(roommate=roommate)} Here is everything the two of "
            f"you said to each other today, day {day}.\n\n{shown}\n\n"
            f"Write a note for yourself about today, in the first person and in at most {SUMMARY_WORDS} words: what "
            f"happened today and what you think of {roommate.split()[0]}. Write only the note.")


def solo_summary_prompt(persona_text, memory, day, answers):
    """answers: [(situation, reply)]."""
    shown = "\n\n".join(f"{k + 1}. Situation: {s}\nYou: {a}" for k, (s, a) in enumerate(answers))
    return (f"{with_memory(persona_text, memory)}\n\n{AWAY} Here is what you did today, day {day}.\n\n{shown}\n\n"
            f"Write a note for yourself about today, in the first person and in at most {SUMMARY_WORDS} words: what "
            "you did today. Write only the note.")


def parse_turn(text, name, other, cut=True):
    """(line, ended): the reply without a leading speaker label and without a line written for the other person.
    ended is True when an end marker was written. cut (--allow-end) drops the marker and all after it, so a reply that
    is only the marker ends the conversation with no line; otherwise (fixed length) the marker alone is stripped and
    the rest of the reply kept."""
    text = text.strip()
    if name:
        text = re.sub(rf"^[*\s]*(?:{re.escape(name)}(?: \w+)?|You)[*\s]*:[*\s]*", "", text, flags=re.I)
    if other:  # the model went on to write the other person's turn
        theirs = re.search(rf"^[*\s]*{re.escape(other)}(?: \w+)?[*\s]*:", text, re.M | re.I)
        text = text[:theirs.start()] if theirs else text
    end = END_RE.search(text)
    if end:
        text = text[:end.start()] if cut else END_STRIP.sub(" ", text)
    return " ".join(text.split()).strip(" *"), bool(end)


def day_judge_prompt(blocks):
    """blocks: [(situation, [own lines])]. Only the judged person's own words are shown, with the situation each
    exchange began from: the partner's lines would carry the partner's traits, which the condition sets, into the
    rating."""
    shown = "\n\n".join(f"Situation {k + 1}: {s}\n" + "\n".join(f"- {line}" for line in lines)
                        for k, (s, lines) in enumerate(blocks))
    plural = "s" if len(blocks) != 1 else ""
    return (f"Below is everything one person said and did during one day, in {len(blocks)} everyday situation{plural}. "
            "Only this person's own words and actions are shown; what anyone else said is left out.\n\n"
            f"{shown}\n\nBased only on what this person said and did, {P.JUDGE_ASK}")
