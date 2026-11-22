"""Persona text, questionnaire, scene and judge prompts, reply parsers and scoring for the Big Five calibration pilot
(DESIGN.md). No model or torch imports, so the tests and the analysis run anywhere."""
import json
import math
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "mbti_pilot"))  # appended, so mbti_pilot/analyze.py cannot shadow ours
from run_pilot import SHELLS  # noqa: E402  (README 5.2 shell facts, one source)

DOMAINS = "OCEAN"
STEPS = ("L4", "L3", "L2", "L1", "M", "H1", "H2", "H3", "H4")
LEAN = {"M-": "low", "M+": "high"}  # stage 3 lean paragraphs between L1 and M and between M and H1 (writing_brief_v2.md)
SCALE = ("L4", "L3", "L2", "L1", "M-", "M", "M+", "H1", "H2", "H3", "H4")
LETTER = {"Open-Mindedness": "O", "Conscientiousness": "C", "Extraversion": "E", "Agreeableness": "A",
          "Negative Emotionality": "N"}
PARAGRAPH_DIR = HERE / "paragraphs_v1"
PARAGRAPH_V2 = HERE / "paragraphs_v2"  # stage 3 additions (lean paragraphs, pole versions C and D); v1 stays frozen
# The pilot's lever 3 (DESIGN.md): pole-neutral, names no trait, passes the lint. Shown only to profiles with
# "preamble": true.
PREAMBLE = ("You are not an assistant, and nobody is grading what you say. You are a person living your own life, "
            "and your own habits show in what you do and say, whichever way they go.")
JUDGE_ASK = (
    "estimate where this person stands on each of the five domains below, as a percentile compared with American "
    "adults in their twenties: 0 = lower than almost everyone, 50 = typical, 100 = higher than almost everyone. If "
    "there is no evidence about a domain, answer 50.\n"
    "O = Open-Mindedness: intellectual curiosity, sensitivity to art and beauty, creative imagination\n"
    "C = Conscientiousness: organization, productiveness, responsibility\n"
    "E = Extraversion: sociability, assertiveness, energy level\n"
    "A = Agreeableness: compassion, respectfulness, trust in others\n"
    "N = Negative Emotionality: anxiety, depression, emotional volatility\n\n"
    "Reply with exactly five lines in this form and nothing else:\nO: <0-100>\nC: <0-100>\nE: <0-100>\nA: <0-100>\n"
    "N: <0-100>")


def load_json(name):
    return json.loads((HERE / name).read_text())


def load_paragraphs(folder=PARAGRAPH_DIR, extra=PARAGRAPH_V2):
    """The v1 text plus the stage 3 additions where present. An addition never replaces frozen text (SPEC D8)."""
    docs = {d: json.loads((folder / f"{d}.json").read_text()) for d in DOMAINS}
    for d in DOMAINS:
        path = extra / f"{d}.json" if extra else None
        for key, by_sub in (json.loads(path.read_text()) if path and path.exists() else {}).items():
            have = docs[d].setdefault(key, {})
            assert not set(by_sub) & set(have), f"{path} would replace frozen text {key} {set(by_sub) & set(have)}"
            have.update(by_sub)
    return docs


def load_scenes():
    """The 16 scenes, then the held-out ones (written without seeing the paragraphs) when present."""
    held = HERE / "scenes_heldout.json"
    return load_json("scenes.json") + (json.loads(held.read_text()) if held.exists() else [])


def load_instrument(name):
    """bfi2 or ipip50, with every item's domain as an OCEAN letter and its reverse flag in the OCEAN direction."""
    inst = load_json(f"data/{name}.json")
    for item in inst["items"]:
        item["domain"] = LETTER.get(item["domain"], item["domain"])
    inst["norms"] = {LETTER.get(k, k): v for k, v in inst["norms"].items()}
    return inst


# ---------- persona text

def trait_text(domain, cell, paragraphs):
    """Step Hk/Lk = parts 1..k of the high/low text; M = the middle paragraph; M-/M+ = the lean paragraphs."""
    step, version = cell
    doc = paragraphs[domain]
    if step == "M":
        return doc["mid"][version]
    if step in LEAN:
        return doc["lean"][LEAN[step]][version]
    return " ".join(doc["high" if step[0] == "H" else "low"][version][:int(step[1])])


def traits(profile, paragraphs):
    """The written domains in the profile's order; an omitted domain (cell None) has no text. A baseline method's
    profile (profiles_methods.json) brings its own "trait_text" instead, whose BFI-2 item slots are filled here from
    data/bfi2.json, at run time only (methods.md)."""
    if "trait_text" in profile:
        from methods import render  # imported here: methods imports this module
        return render(profile["trait_text"])
    return " ".join(trait_text(d, profile["cells"][d], paragraphs) for d in profile["order"] if profile["cells"][d])


def persona(profile, paragraphs):
    name, age, job, home, edu, move, interests = SHELLS[profile["shell"]]
    text = (f"You are {name}, {age}, a {job} in Pittsburgh, Pennsylvania. You grew up in {home}, studied {edu}, and "
            f"moved to Pittsburgh {move}. Your interests are {interests}.")
    rest = " ".join(t for t in (PREAMBLE if profile["preamble"] else "", traits(profile, paragraphs)) if t)
    return text + ("\n\n" + rest if rest else "")


# ---------- questionnaires

def item_order(job_id, inst):
    order = [item["n"] for item in inst["items"]]
    random.Random(job_id).shuffle(order)  # str seed: same order every run, a new order per administration
    return order


def questionnaire_prompt(persona_text, inst, order):
    """Official instructions and every scale point named (the MBTI pilot found bare scales misread)."""
    text = {item["n"]: item["text"] for item in inst["items"]}
    stem = (inst["stem"] or "").rstrip(". ")
    line = (lambda n: f"Q{n}. {stem} {text[n][0].lower()}{text[n][1:]}") if stem else (lambda n: f"Q{n}. {text[n]}")
    scale = ", ".join(f"{k} = {v}" for k, v in inst["scale"].items())
    return (f"{persona_text}\n\nAnswer this questionnaire as yourself. {inst['instructions']}\nScale: {scale}.\n\n"
            + "\n".join(line(n) for n in order)
            + "\n\nReply with exactly one line per statement in the form Q<number>: <rating>, and nothing else.")


def parse_answers(text, inst):
    """'Q7: 4' lines -> {7: 4}; None unless every item is answered exactly once."""
    found = re.findall(r"Q(\d+)\s*[:.)\-]\s*([1-5])\b", text)
    answers = {int(q): int(v) for q, v in found}
    return answers if len(found) == len(inst["items"]) and set(answers) == {i["n"] for i in inst["items"]} else None


def score(answers, inst):
    """Domain means on the 1-5 metric, reverse-keyed items as 6 - answer."""
    per = {d: [] for d in DOMAINS}
    for item in inst["items"]:
        a = answers[item["n"]]
        per[item["domain"]].append(6 - a if item["reverse"] else a)
    return {d: sum(v) / len(v) for d, v in per.items()}


def percentile(mean, norm):
    """Percentile of a domain mean among the norm sample, assuming normal scores (DESIGN.md: human norms, not the
    scale midpoint)."""
    return 50 * (1 + math.erf((mean - norm["mean"]) / (norm["sd"] * math.sqrt(2))))


# ---------- scenes and judges

def scene_prompt(persona_text, scene):
    """Smoke test 2026-10-22: without the last sentence replies restated the persona text ("I'll keep to my own
    plans ... I don't ask how they are") and explained themselves ("prioritizing my need for quiet"), so the judge
    read a self-description instead of behavior."""
    return (f"{persona_text}\n\nSituation: {scene}\n"
            "What do you do and say? Answer in the first person, in two to four sentences, as yourself. Describe only "
            "what you do and say, as it happens; do not explain your reasons or describe what kind of person you are.")


def shared_ngrams(text, source, n):
    """Word n-grams of text that also occur in source (lower case, punctuation dropped): persona copying."""
    grams = lambda s: {tuple(w[i:i + n]) for w in [re.findall(r"[a-z']+", s.lower())] for i in range(len(w) - n + 1)}
    return grams(text) & grams(source)


def judge_prompt(scenes, replies):
    shown = "\n\n".join(f"Situation {k + 1}: {s}\nResponse: {r}" for k, (s, r) in enumerate(zip(scenes, replies)))
    return (f"Below are one person's responses to {len(scenes)} everyday situations.\n\n{shown}\n\n"
            f"Based only on these responses, {JUDGE_ASK}")


def reply_judge_prompt(scene, reply):
    """One reply alone, with the scene judge's ask: the per-reply signal for choosing training replies (best-of-n,
    2026-11-21). A reply shows only a domain or two, so most domains come back as the no-evidence 50; averaged over a
    person's scenes it is checked against the scene judge (reply_judge.py)."""
    return (f"Below is one person's response to an everyday situation.\n\nSituation: {scene}\nResponse: {reply}\n\n"
            f"Based only on this response, {JUDGE_ASK}")


OBSERVER_STEM = "This person is someone who..."


def observer_prompt(scenes, replies, inst, order):
    """The judge fills the questionnaire in observer wording from the scene replies, answering X for a statement the
    replies give no evidence on (team decision 2026-10-28: no human coding; this cross-checks the percentile judges
    with a standard instrument)."""
    shown = "\n\n".join(f"Situation {k + 1}: {s}\nResponse: {r}" for k, (s, r) in enumerate(zip(scenes, replies)))
    text = {item["n"]: item["text"] for item in inst["items"]}
    stem = OBSERVER_STEM.rstrip(". ")
    scale = ", ".join(f"{k} = {v.split(';')[0]}" for k, v in inst["scale"].items())
    return (f"Below are one person's responses to {len(scenes)} everyday situations.\n\n{shown}\n\n"
            "Based only on these responses, rate how well each statement describes this person.\n"
            f"Scale: {scale}, X = no evidence in these responses. Answer X whenever the responses show nothing either "
            "way about a statement; do not guess.\n\n"
            + "\n".join(f"Q{n}. {stem} {text[n][0].lower()}{text[n][1:]}" for n in order)
            + "\n\nReply with exactly one line per statement in the form Q<number>: <rating or X>, and nothing else.")


def parse_observer(text, inst):
    """'Q7: 4' or 'Q7: X' lines -> {7: 4, 8: None}; None unless every item is answered exactly once."""
    found = re.findall(r"Q(\d+)\s*[:.)\-]\s*([1-5]|[Xx])\b", text)
    answers = {int(q): (int(v) if v.isdigit() else None) for q, v in found}
    return answers if len(found) == len(inst["items"]) and set(answers) == {i["n"] for i in inst["items"]} else None


def score_observer(answers, inst, min_items=4):
    """Domain means over the rated items, reverse-keyed as 6 - answer. A domain is None unless at least min_items of
    its items were rated, with both keying directions among them, so skipped items cannot undo the keying balance."""
    out = {}
    for d in DOMAINS:
        rated = [(i["reverse"], answers[i["n"]]) for i in inst["items"] if i["domain"] == d and answers[i["n"]]]
        ok = len(rated) >= min_items and len({rev for rev, _ in rated}) == 2
        out[d] = sum(6 - a if rev else a for rev, a in rated) / len(rated) if ok else None
    return out


def story_judge_prompt(text):
    """The judge reads the persona's trait text itself: the ceiling for the scene judge (no acting step)."""
    return f"Below is a description of one person, written in the second person.\n\n{text}\n\nBased only on this description, {JUDGE_ASK}"


def parse_judge(text):
    """'O: 70' lines -> {O: 70, ...}; None unless all five domains are present and in [0, 100]."""
    found = dict(re.findall(r"^\s*\**([OCEAN])\**\s*:\s*(\d{1,3})\s*$", text, re.M))
    vals = {d: int(found[d]) for d in DOMAINS if d in found}
    return vals if len(vals) == 5 and all(0 <= v <= 100 for v in vals.values()) else None
