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


def notes(memory):
    if not memory:
        return ""
    return "Your own notes from the past days, oldest first:\n" + "\n".join(f"Day {day}: {n}" for day, n in memory)


# Bounded memory (--memory-k, 2026-11-30): every note is kept, but a prompt shows at most k of them, the most recent and
# the k - 1 earlier notes that share the most content words with what the prompt is about (the situation or the probe
# scene; ties and a prompt with no topic, the questionnaire, go to the more recent). A plain lexical stand-in for the
# relevance retrieval of generative-agent memory: the shown context stops growing with the days, while an event from
# any day can still come back when it bears on the moment.
STOPWORDS = frozenset("""about after again also always another around because been before being between both could
didn't does doesn't doing don't down during each even every from have having here into it's just like made make many
more most much must need never only other over really said same says should since some still such take than that
their them then there these they thing things this those though through today told very want wants week well were
what when where which while will with would your yours you're""".split())


def content_words(text):
    return {w for w in re.findall(r"[a-z']+", text.lower()) if len(w) > 3 and w not in STOPWORDS}


def recall(memory, k, query=""):
    """The notes a prompt shows under --memory-k k: all of them while there are at most k (or k is 0), else the most
    recent and the k - 1 earlier ones with the largest content-word overlap with query, in day order."""
    if not k or len(memory) <= k:
        return list(memory)
    q = content_words(query)
    earlier = sorted(memory[:-1], key=lambda m: (-len(q & content_words(m[1])), -m[0]))[:k - 1]
    return sorted(earlier) + [memory[-1]]


def with_memory(persona_text, memory, persona_last=False):
    """The persona, then the character's own notes, oldest first; persona_last (an ablation) puts the notes first. With
    no notes either way is the persona alone, so day 0 prompts are the gate's prompts word for word."""
    if persona_last == "both" and memory:  # --persona-both: the persona at the start and again after the notes
        parts = (persona_text, notes(memory), persona_text)
    else:
        parts = (notes(memory), persona_text) if persona_last else (persona_text, notes(memory))
    return "\n\n".join(t for t in parts if t)


def probe_prompt(persona_text, memory, scene, persona_last=False):
    return P.scene_prompt(with_memory(persona_text, memory, persona_last), scene)


def bfi2_prompt(persona_text, memory, inst, order, persona_last=False):
    return P.questionnaire_prompt(with_memory(persona_text, memory, persona_last), inst, order)


def solo_prompt(persona_text, memory, situation, persona_last=False):
    """A solitary prompt is asked like a scene, with the roommate away, so a solo day leaves something to remember."""
    return P.scene_prompt(with_memory(persona_text, memory, persona_last), f"{AWAY} {situation}")


def script(lines, you):
    return "\n".join(f"{'You' if who == you else who}: {text}" for who, text in lines)


# Night-note styles (--notes, 2026-11-25). The free note let a character recast itself ("I just wanted to find the
# right screwdriver"), and the next day's prompts act on that; facts keeps the events and drops self-description;
# persona has the note told from the persona's point of view. free is the pilot's wording, byte for byte.
NOTE_STYLES = ("free", "facts", "persona")
FACTS_RULE = ("Record only events, decisions and facts; do not describe your own personality, feelings or how you "
              "came across. Write only the note.")


def lens(task, style, persona_last):
    """The persona style's sentence after the note task; the persona sits at the start, or just above (persona_last)."""
    if style != "persona":
        return task
    where = "just above" if persona_last else "at the start"  # both: it is also just above
    head = task.removesuffix(" Write only the note.")
    return f"{head} Tell it the way you, the person described {where}, see your own day. Write only the note."


def frame(persona_text, memory, context, task, persona_last):
    """Persona and notes, then the context (situation, conversation, the day's talk), then the task. persona_last moves
    the persona to just before the task, after the notes and the context."""
    if persona_last == "both":  # the persona at the start, and again just before the task
        return "\n\n".join(t for t in (persona_text, notes(memory), context, persona_text, task) if t)
    if persona_last:
        return "\n\n".join(t for t in (notes(memory), context, persona_text, task) if t)
    return f"{with_memory(persona_text, memory)}\n\n{context}\n\n{task}"


def turn_prompt(persona_text, memory, roommate, situation, lines, you, allow_end=False, persona_last=False):
    """lines: [(first name, text)] so far; the speaker's own are shown as You. Only the speaker's own notes and this
    conversation are shown, so today's other conversations reach a character only through tonight's note. A
    conversation has a fixed length and the prompt says nothing about ending it, unless allow_end."""
    so_far = script(lines, you) or "(Nothing has been said yet. You speak first.)"
    context = f"{HOME.format(roommate=roommate)}\nSituation: {situation}\nConversation so far:\n{so_far}"
    return frame(persona_text, memory, context, TURN_RULE + (END_RULE if allow_end else ""), persona_last)


def summary_prompt(persona_text, memory, roommate, day, convs, you, persona_last=False, style="free"):
    """convs: [(situation, [(first name, text)])]. The note is all the character keeps of the day."""
    shown = "\n\n".join(f"Conversation {k + 1}. Situation: {s}\n{script(lines, you) or '(Nothing was said.)'}"
                        for k, (s, lines) in enumerate(convs))
    context = (f"{HOME.format(roommate=roommate)} Here is everything the two of you said to each other today, day "
               f"{day}.\n\n{shown}")
    first = roommate.split()[0]
    if style == "facts":
        task = (f"Write a note for yourself about today, in at most {SUMMARY_WORDS} words: what happened today, what "
                f"the two of you decided or planned, and anything you need to remember about {first}. {FACTS_RULE}")
    else:
        task = (f"Write a note for yourself about today, in the first person and in at most {SUMMARY_WORDS} words: "
                f"what happened today and what you think of {first}. Write only the note.")
    return frame(persona_text, memory, context, lens(task, style, persona_last), persona_last)


def solo_summary_prompt(persona_text, memory, day, answers, persona_last=False, style="free"):
    """answers: [(situation, reply)]."""
    shown = "\n\n".join(f"{k + 1}. Situation: {s}\nYou: {a}" for k, (s, a) in enumerate(answers))
    if style == "facts":
        task = (f"Write a note for yourself about today, in at most {SUMMARY_WORDS} words: what you did today and "
                f"anything you need to remember. {FACTS_RULE}")
    else:
        task = (f"Write a note for yourself about today, in the first person and in at most {SUMMARY_WORDS} words: "
                "what you did today. Write only the note.")
    return frame(persona_text, memory, f"{AWAY} Here is what you did today, day {day}.\n\n{shown}",
                 lens(task, style, persona_last), persona_last)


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
