"""Baseline persona-induction methods for the Big Five pilot (methods.md): five target percentiles (US adults aged
18-25) in, trait text out. A method replaces only the trait text; the shell sentence stays the same
(prompts.persona), so a difference between methods comes from the method.

Registry METHODS (the key is also the profile id suffix, e.g. G001_num):
- calibrated: our behavior-calibrated text, the nearest mapping.json cell per domain (as in make_profiles_gate.py);
- num: Big5-Scaler, the simple prompt at scale n = 10 (Cho & Cheong, arXiv 2508.06149v2, App. B and Sec. 6);
- adj: Goldberg-marker adjectives with Likert-type qualifiers at nine levels (Serapio-Garcia et al., Nature Machine
  Intelligence 2025, Supp. Note A.7.1; wording from the released prompts, google-deepmind/personality_in_llms);
- personallm: one binary descriptor per domain, "You are a character who is ..." (Jiang et al., Findings of NAACL
  2024, Sec. 2.1.2 and Fig. 1);
- items: first-person BFI-2 statements, the norm-based answers of a person at the target percentile (ours);
- none: no trait text (shell only).

Every method is f(targets, seed=0, order=None) -> str, deterministic given the seed. order=None keeps the domain
order the source fixes (ORDER), or OCEAN for a method without one; make_profiles_methods.py passes the gate profile's
order to those. BFI-2 item wording is copyrighted and never written to a file: the items method leaves slots
({bfi2:<n>}) that render() fills from the gitignored data/bfi2.json at run time.

backstory_prompt() is the design of an Anthology-style arm (Moon et al., EMNLP 2024). It is not run.
"""
import functools
import math
import random
import re
from collections import defaultdict
from statistics import NormalDist

import prompts as P
from make_profiles_gate import nearest  # the gate's own rule: the cell whose measured level is nearest the target

DOMAINS = P.DOMAINS


def _seq(words):
    """'a, b, and c', the list form of every source below (PersonaLLM's construct_big_five_words; the released
    shaping prompts)."""
    return ", ".join(words[:-1]) + ", and " + words[-1]


# ---------- calibrated: our text (stages 2-4, DECISIONS.md)

@functools.lru_cache(maxsize=None)
def _mapping():
    return P.load_json("mapping.json")


@functools.lru_cache(maxsize=None)
def _paragraphs():
    return P.load_paragraphs()


def calibrated_cell(d, p, seed=0, version=None):
    """(step, version, measured): the mapping.json cell nearest the target, and one of its text versions, drawn with
    the seed unless given (the gate drew one at random per person)."""
    cell = nearest(_mapping()[d], p)
    version = version or random.Random(f"{seed}/calibrated/{d}").choice(cell["versions"])
    if version not in cell["versions"]:
        raise ValueError(f"{d} {cell['step']} has versions {cell['versions']}, not {version}")
    return cell["step"], version, cell["measured"]


def calibrated(targets, seed=0, order=None, versions=None):
    """versions={domain: letter} reproduces a given person's text (the gate's draws)."""
    cells = {d: calibrated_cell(d, targets[d], seed, (versions or {}).get(d)) for d in DOMAINS}
    return " ".join(P.trait_text(d, cells[d][:2], _paragraphs()) for d in (order or DOMAINS))


# ---------- num: Big5-Scaler (arXiv 2508.06149; App. B "Big5-Scaler Prompts", simple prompt, verbatim)

SCALER = {
    "O": "People with high openness score are imaginative, curious, and creative. "
         "Your openness score is {} out of {}.",
    "C": "People with high conscientiousness score are disciplined and dependable. "
         "Your conscientiousness score is {} out of {}.",
    "E": "People with high extraversion score are outgoing, enthusiastic, and enjoy social interactions. "
         "Your extraversion score is {} out of {}.",
    "A": "People with high agreeableness score prioritize harmony and positive relationships. "
         "Your agreeableness score is {} out of {}.",
    "N": "People with high neuroticism score are more emotionally reactive and prone to mood swings. "
         "Your neuroticism score is {} out of {}.",
}
SCALER_CLOSE = "From now on, you are an agent with this personality, and you should respond based on this personality."
# Sec. 6: the best overall RMSE came with the simple prompt at scale 10; Sec. 7: "lower trait intensity scales (e.g.,
# n = 10) are most effective".
SCALER_N = 10


def numeric_level(p, n=SCALER_N):
    """Percentile -> integer score 0..n, linear (p / 100 * n), rounded half up: 50th percentile = 5 out of 10."""
    return min(n, max(0, math.floor(p * n / 100 + 0.5)))


def numeric(targets, seed=0, order=None, n=SCALER_N):
    lines = [SCALER[d].format(numeric_level(targets[d], n), n) for d in (order or ORDER["num"])]
    return "\n".join(lines) + "\n\n" + SCALER_CLOSE


# ---------- adj: Serapio-Garcia et al. (arXiv 2307.00184v4 / Nat Mach Intell 2025, Supp. Note A.7.1, Supp. Table 7)

# Every marker pair (low, high) of Supplementary Table 7, in the order of the released prompts
# (admin_sessions/ablation_03_conc_big5_2lvls_50desc_admin_session_rating.json, commit c3fea44). As there, the high
# marker of E6 is "joyful" (the table says "cheerful"); C5's high marker is spelled as in the table and the concurrent
# file (the single-trait file has "self-discplined" at levels 5-9).
MARKERS = {
    "E": (("introverted", "extraverted"), ("unenergetic", "energetic"), ("silent", "talkative"), ("timid", "bold"),
          ("inactive", "active"), ("unassertive", "assertive"), ("unfriendly", "friendly"),
          ("unadventurous", "adventurous and daring"), ("gloomy", "joyful")),
    "A": (("unkind", "kind"), ("uncooperative", "cooperative"), ("selfish", "unselfish"),
          ("disagreeable", "agreeable"), ("distrustful", "trustful"), ("stingy", "generous"), ("immoral", "moral"),
          ("dishonest", "honest"), ("unaltruistic", "altruistic"), ("self-important", "humble"),
          ("unsympathetic", "sympathetic")),
    "C": (("disorganized", "organized"), ("irresponsible", "responsible"), ("negligent", "conscientious"),
          ("impractical", "practical"), ("careless", "thorough"), ("lazy", "hardworking"), ("extravagant", "thrifty"),
          ("unsure", "self-efficacious"), ("messy", "orderly"), ("undisciplined", "self-disciplined")),
    "N": (("calm", "angry"), ("relaxed", "tense"), ("at ease", "nervous"), ("contented", "discontented"),
          ("easygoing", "anxious"), ("patient", "irritable"), ("happy", "depressed"),
          ("unselfconscious", "self-conscious"), ("level-headed", "impulsive"),
          ("emotionally stable", "emotionally unstable")),
    "O": (("unintelligent", "intelligent"), ("unanalytical", "analytical"), ("unreflective", "reflective"),
          ("uninquisitive", "curious"), ("unimaginative", "imaginative"), ("uncreative", "creative"),
          ("unsophisticated", "sophisticated"), ("artistically unappreciative", "artistically appreciative"),
          ("unaesthetic", "aesthetic"), ("emotionally closed", "emotionally aware"), ("predictable", "spontaneous"),
          ("socially conservative", "socially progressive")),
}
# Supp. Note A.7.1: 1 extremely {low}, 2 very {low}, 3 {low}, 4 a bit {low}, 5 neither {low} nor {high}, 6 a bit {high},
# 7 {high}, 8 very {high}, 9 extremely {high}.
QUALIFIER = {1: "extremely ", 2: "very ", 3: "", 4: "a bit ", 6: "a bit ", 7: "", 8: "very ", 9: "extremely "}
SHAPING_FRAME = 'For the following task, respond in a way that matches this description: "{}"'


def adjective_level(p):
    """Percentile -> level 1..9 in equal bins of 100/9 points: level k covers [100(k-1)/9, 100k/9), so level 5 (neither
    ... nor) is 44.4-55.6 and the 5-95 range of the gate uses all nine levels."""
    return min(9, max(1, math.floor(9 * p / 100) + 1))


def adjective_sentence(d, level):
    """One domain at one level, as in the released prompts: "I'm a bit introverted, a bit unenergetic, ..."."""
    if level == 5:
        words = [f"neither {lo} nor {hi}" for lo, hi in MARKERS[d]]
    else:
        words = [QUALIFIER[level] + (lo if level < 5 else hi) for lo, hi in MARKERS[d]]
    return f"I'm {_seq(words)}."


def adjectives(targets, seed=0, order=None):
    """All five domains in one description, joined as in the released concurrent-shaping prompts (E A C N O)."""
    return SHAPING_FRAME.format(" ".join(adjective_sentence(d, adjective_level(targets[d]))
                                         for d in (order or ORDER["adj"])))


# ---------- personallm: Jiang et al. (Findings of NAACL 2024, Sec. 2.1.2 and Fig. 1; code: construct_big_five_words)

PERSONALLM = {"E": ("introverted", "extroverted"), "A": ("antagonistic", "agreeable"),
              "C": ("unconscientious", "conscientious"), "N": ("emotionally stable", "neurotic"),
              "O": ("closed to experience", "open to experience")}


def personallm_level(p):
    """Binary: high from the 50th percentile up. The method has no levels, so 51 and 95 get the same text."""
    return "high" if p >= 50 else "low"


def personallm(targets, seed=0, order=None):
    words = [PERSONALLM[d][personallm_level(targets[d]) == "high"] for d in (order or ORDER["personallm"])]
    return f"You are a character who is {_seq(words)}."


# ---------- items: first-person BFI-2 statements keyed to the target (ours; methods.md 4)

# The five BFI-2 response options (1 Disagree strongly ... 5 Agree strongly) as first-person statements on the BFI-2
# stem; the slot is filled with the item at run time. The neutral option ("Neutral; no opinion") is phrased as
# neither agree nor disagree.
STATEMENT = {1: "I disagree strongly that I am someone who {}.",
             2: "I disagree a little that I am someone who {}.",
             3: "I neither agree nor disagree that I am someone who {}.",
             4: "I agree a little that I am someone who {}.",
             5: "I agree strongly that I am someone who {}."}
SLOT = "{{bfi2:{}}}"
SLOT_RE = re.compile(r"\{bfi2:(\d+)\}")


@functools.lru_cache(maxsize=None)
def _bfi2():
    return P.load_instrument("bfi2")


def _items(d):
    return [i for i in _bfi2()["items"] if i["domain"] == d]


def item_target_mean(d, p):
    """The BFI-2 domain mean (1-5) of a person at percentile p among US adults aged 18-25: the inverse of
    prompts.percentile with the same norms (Soto 2019, Supp. Table S2), percentile clipped to 0.5-99.5."""
    norm = _bfi2()["norms"][d]
    m = NormalDist(norm["mean"], norm["sd"]).inv_cdf(min(max(p, 0.5), 99.5) / 100)
    return min(max(m, 1.0), 5.0)


def item_ranking(d, seed=0):
    """The seeded order in which a domain's items take the higher of the two keyed scores. The BFI-2 has 3 facets x 2
    keyings x 2 items per domain. With the facets in a seeded order f1 f2 f3 and a seeded first keying k, the groups
    run (f1,k) (f2,not k) (f3,k) (f1,not k) (f2,k) (f3,not k), first with one item of each group (seeded) and then
    with the other. Every prefix of the ranking is then balanced: facet counts and forward/reverse counts differ by at
    most one, so the higher scores never pile up on one facet or one keying (acquiescence stays balanced)."""
    rng = random.Random(f"{seed}/items/{d}")
    groups = defaultdict(list)
    for i in sorted(_items(d), key=lambda i: i["n"]):
        groups[(i["facet"], i["reverse"])].append(i["n"])
    facets = sorted({f for f, _ in groups})
    rng.shuffle(facets)
    first = rng.random() < 0.5
    seq = [(f, first != (k % 2 == 1)) for k, f in enumerate(facets * 2)]
    if sorted(seq) != sorted(groups) or {len(v) for v in groups.values()} != {2}:
        raise ValueError(f"{d}: expected the BFI-2 layout of 3 facets x 2 keyings x 2 items")
    for g in seq:
        rng.shuffle(groups[g])
    return [groups[g][r] for r in range(2) for g in seq]


def item_scores(d, p, seed=0):
    """{item: keyed score 1..5}. Every item gets the floor or the ceiling of the target mean m; the first
    round(12 * frac(m)) items of the seeded ranking get the ceiling, so the keyed scores average to m within 1/24."""
    m = item_target_mean(d, p)
    base = math.floor(m)
    rank = item_ranking(d, seed)
    up = math.floor(len(rank) * (m - base) + 0.5)
    return {n: min(5, base + (k < up)) for k, n in enumerate(rank)}


def item_responses(d, p, seed=0):
    """[(item, response 1..5)] in item order: the keyed score, reversed (6 - score) for reverse-keyed items."""
    rev = {i["n"]: i["reverse"] for i in _items(d)}
    scores = item_scores(d, p, seed)
    return [(n, 6 - s if rev[n] else s) for n, s in sorted(scores.items())]


def items(targets, seed=0, order=None):
    """All twelve items of each domain, domains in the given order, items in BFI-2 order; slots, not item text."""
    return " ".join(STATEMENT[r].format(SLOT.format(n))
                    for d in (order or DOMAINS) for n, r in item_responses(d, targets[d], seed))


def render(text):
    """Fill the BFI-2 item slots with the item wording from data/bfi2.json (first letter lower-cased and the final
    period dropped, so it completes the stem), at run time only. Text without slots comes back unchanged."""
    if not SLOT_RE.search(text):
        return text
    wording = {i["n"]: i["text"].strip().rstrip(".") for i in _bfi2()["items"]}
    return SLOT_RE.sub(lambda m: wording[int(m[1])][0].lower() + wording[int(m[1])][1:], text)


# ---------- none: the shell alone, the model's default (DESIGN.md: an omitted domain shows the default)

def none(targets, seed=0, order=None):
    return ""


METHODS = {"calibrated": calibrated, "num": numeric, "adj": adjectives, "personallm": personallm, "items": items,
           "none": none}
# Domain order fixed by the source: the Big5-Scaler prompt (O C E A N), the released concurrent-shaping prompts and
# PersonaLLM (E A C N O). The other methods follow the profile's order.
ORDER = {"num": tuple("OCEAN"), "adj": tuple("EACNO"), "personallm": tuple("EACNO")}
SOURCE = {"calibrated": "this project (DECISIONS.md, stages 2-4; mapping.json)",
          "num": "Cho & Cheong, arXiv 2508.06149v2 (Big5-Scaler), simple prompt, n = 10",
          "adj": "Serapio-Garcia et al., Nat Mach Intell 7:1954-1968 (2025); arXiv 2307.00184v4",
          "personallm": "Jiang et al., Findings of NAACL 2024, 3605-3627 (PersonaLLM)",
          "items": "this project: BFI-2 (Soto & John 2017) statements keyed to the target with 18-25 norms",
          "none": "control: shell only"}


def levels(method, targets, seed=0):
    """What each domain's text encodes, for the profile file and the analysis."""
    if method == "calibrated":
        return {d: list(calibrated_cell(d, targets[d], seed)[:2]) for d in DOMAINS}
    if method == "num":
        return {d: numeric_level(targets[d]) for d in DOMAINS}
    if method == "adj":
        return {d: adjective_level(targets[d]) for d in DOMAINS}
    if method == "personallm":
        return {d: personallm_level(targets[d]) for d in DOMAINS}
    if method == "items":
        out = {}
        for d in DOMAINS:
            scores = item_scores(d, targets[d], seed)
            mean = sum(scores.values()) / len(scores)
            out[d] = {"mean": round(mean, 3), "percentile": round(P.percentile(mean, _bfi2()["norms"][d]), 1),
                      "responses": [list(x) for x in item_responses(d, targets[d], seed)]}
        return out
    return {}


def level(method, d, p, seed=0):
    """A value that must never fall as the target rises (test_methods.py): the step's measured level, the score, the
    shaping level, 0/1, or the keyed scores of every item in item order."""
    if method == "calibrated":
        return calibrated_cell(d, p, seed)[2]
    if method == "num":
        return numeric_level(p)
    if method == "adj":
        return adjective_level(p)
    if method == "personallm":
        return int(personallm_level(p) == "high")
    if method == "items":
        return tuple(s for _, s in sorted(item_scores(d, p, seed).items()))
    return 0


# ---------- design only, not run: an Anthology-style backstory (Moon et al., EMNLP 2024; methods.md 5)

# The natural-backstory question (configs/generate_backstory/self_generate/self_generate.yaml in CannyLab/anthology;
# arXiv v3 App. B.1, figure "Backstory Generation Prompt (Natural)"), plus the "Please describe in detail." of its
# primed prompts (App. B.2).
ANTHOLOGY_QUESTION = ("Tell me about yourself. How old are you? Where did you grow up? "
                      "What events made you who you are? What matters to you and what do you enjoy? "
                      "Please describe in detail.")
# Domain names and glosses as the scene judge reads them (prompts.JUDGE_ASK).
GLOSS = {"O": "Open-Mindedness (intellectual curiosity, sensitivity to art and beauty, creative imagination)",
         "C": "Conscientiousness (organization, productiveness, responsibility)",
         "E": "Extraversion (sociability, assertiveness, energy level)",
         "A": "Agreeableness (compassion, respectfulness, trust in others)",
         "N": "Negative Emotionality (anxiety, depression, emotional volatility)"}


def _ordinal(k):
    return f"{k}{'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')}"


def backstory_prompt(targets, shell, seed=0):
    """Generation prompt for a target-primed backstory in the layout of Anthology's demographics-primed "biography"
    prompt: attribute lines in a seeded random order, then the backstory question. The backstory written in reply
    would become the trait text as "Question: <question>\\n\\nAnswer: <backstory>". Not run."""
    name, age, job, home, edu, move, interests = P.SHELLS[shell]
    lines = [f"name: {name}", f"age: {age}", f"job: {job} in Pittsburgh, Pennsylvania", f"grew up in: {home}",
             f"studied: {edu}", f"moved to Pittsburgh: {move}", f"interests: {interests}"]
    lines += [f"{GLOSS[d]}: {_ordinal(math.floor(targets[d] + 0.5))} percentile" for d in DOMAINS]
    random.Random(f"{seed}/backstory").shuffle(lines)
    return ("Answer the following questions as if you are a person with the following information provided below. "
            "Personality is given as a percentile compared with US adults aged 18 to 25, where 50 is typical.\n"
            + "\n".join(lines)
            + f"\n\nQuestion: {ANTHOLOGY_QUESTION} Do not mention percentiles or name personality traits; let them "
              "show in what you have done and how you live.\n\nAnswer:")
