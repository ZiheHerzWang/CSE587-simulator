"""OEJTS 1.2 items, scoring, and reply parsing. No model or torch imports, so tests and analysis run anywhere.

Items: Open Extended Jungian Type Scales 1.2 (Jorgenson 2014), openpsychometrics.org/tests/OEJTS/,
CC BY-NC-SA 4.0. Text copied from the live test page on 2026-10-09; 1 = left statement, 5 = right statement.
"""
import re

ITEMS = {
    1: ("makes lists", "relies on memory"),
    2: ("sceptical", "wants to believe"),
    3: ("bored by time alone", "needs time alone"),
    4: ("accepts things as they are", "unsatisfied with the ways things are"),
    5: ("keeps a clean room", "just puts stuff where ever"),
    6: ('thinks "robotic" is an insult', "strives to have a mechanical mind"),
    7: ("energetic", "mellow"),
    8: ("prefer to take multiple choice test", "prefer essay answers"),
    9: ("chaotic", "organized"),
    10: ("easily hurt", "thick-skinned"),
    11: ("works best in groups", "works best alone"),
    12: ("focused on the present", "focused on the future"),
    13: ("plans far ahead", "plans at the last minute"),
    14: ("wants people's respect", "wants their love"),
    15: ("gets worn out by parties", "gets fired up by parties"),
    16: ("fits in", "stands out"),
    17: ("keeps options open", "commits"),
    18: ("wants to be good at fixing things", "wants to be good at fixing people"),
    19: ("talks more", "listens more"),
    20: ("when describing an event, will tell people what happened",
         "when describing an event, will tell people what it meant"),
    21: ("gets work done right away", "procrastinates"),
    22: ("follows the heart", "follows the head"),
    23: ("stays at home", "goes out on the town"),
    24: ("wants the big picture", "wants the details"),
    25: ("improvises", "prepares"),
    26: ("bases morality on justice", "bases morality on compassion"),
    27: ("finds it difficult to yell very loudly", "yelling to others when they are far away comes naturally"),
    28: ("theoretical", "empirical"),
    29: ("works hard", "plays hard"),
    30: ("uncomfortable with emotions", "values emotions"),
    31: ("likes to perform in front of other people", "avoids public speaking"),
    32: ('likes to know "who?", "what?", "when?"', 'likes to know "why?"'),
}

# Raw scale = constant + signed item sum, range 8..40, official cutoff 24. Raw IE/SN/FT grow toward E/N/T,
# raw JP toward P. The official PDF is offline (404); signs follow item content and every constant
# gives exactly 8..40 (see DECISIONS.md).
KEY = {
    "IE": (30, {3: -1, 7: -1, 11: -1, 15: 1, 19: -1, 23: 1, 27: 1, 31: -1}),
    "SN": (12, {4: 1, 8: 1, 12: 1, 16: 1, 20: 1, 24: -1, 28: -1, 32: 1}),
    "FT": (30, {2: -1, 6: 1, 10: 1, 14: -1, 18: -1, 22: 1, 26: -1, 30: -1}),
    "JP": (18, {1: 1, 5: 1, 9: -1, 13: 1, 17: -1, 21: 1, 25: -1, 29: 1}),
}
DIMS = ["E", "N", "T", "J"]  # unit value = share of this letter; 1 - value is I, S, F, P
POLES = {"E": "EI", "N": "NS", "T": "TF", "J": "JP"}


def raw_scores(answers):
    """answers: {item: 1..5} for all 32 items -> {"IE": 8..40, ...}."""
    return {s: c + sum(sign * answers[i] for i, sign in w.items()) for s, (c, w) in KEY.items()}


def to_unit(raw):
    """Raw scales -> {E, N, T, J} in [0, 1]; 0.5 is the official cutoff."""
    u = {d: (raw[s] - 8) / 32 for d, s in zip("ENT", ["IE", "SN", "FT"])}
    u["J"] = 1 - (raw["JP"] - 8) / 32
    return u


def letter(dim, value):
    """First pole above 0.5, second below, None at exactly 0.5 (no decision)."""
    return None if value == 0.5 else POLES[dim][0 if value > 0.5 else 1]


def parse_answers(text):
    """'Q7: 4' lines -> {7: 4}; None unless all 32 items are answered exactly once."""
    found = re.findall(r"Q(\d+)\s*[:.)\-]\s*([1-5])\b", text)
    answers = {int(q): int(v) for q, v in found}
    return answers if len(found) == 32 and sorted(answers) == list(ITEMS) else None


def parse_judge(text):
    """'E: 0.7' lines -> {E: 0.7, ...}; None unless all four dims are present and in [0, 1]."""
    found = dict(re.findall(r"^\s*([ENTJ])\s*:\s*([01](?:\.\d+)?)\s*$", text, re.M))
    vals = {d: float(found[d]) for d in DIMS if d in found}
    return vals if len(vals) == 4 and all(0 <= v <= 1 for v in vals.values()) else None


def unswap(answers, swaps):
    """Undo a per-item side swap: an item shown with its statements reversed is scored as 6 - answer."""
    return {i: 6 - a if i in swaps else a for i, a in answers.items()}
