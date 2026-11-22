"""Check the two situation pools of the fine-tuning direction (DECISIONS.md, 2026-11-21) against situations_brief.md:

- drift_pilot/situations.json: 40 conversation seeds for two roommates at home (the drift pilot's interaction protocol);
- bigfive_pilot/scenes_train.json: 150 single-person situations for generating fine-tuning data.

Neither the training data nor the interaction protocol may see the 21 measurement scenes (bigfive_pilot/scenes.json and
scenes_heldout.json), so both pools must stay clearly different from them.

Per item: schema, ids and aims; the lint word lists (lint.BANNED_RE, lint.GENDERED) and the brief's extra lists; the
text conventions that all 21 measurement scenes follow (checked on the scenes too); the brief's stricter form rules;
and word-overlap similarity with the 21 scenes, within its own pool and across the two pools. Per pool: the primary-aim
balance. Questionnaire-descriptor echoes (lint.descriptors) are notes, not failures: two of the 21 scenes have one.

The script catches near-copies, not paraphrases with new words; the same core situation in other words is the
reviewer's check (situations_brief.md). Usage: python check_situations.py [--paragraphs]; --paragraphs adds a report of
the items closest to a persona-paragraph sentence. Exit status 1 if anything fails.
"""
import itertools
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
BIG5 = HERE.parent / "bigfive_pilot"
sys.path.insert(0, str(BIG5))
import lint  # noqa: E402

DOMAINS = "OCEAN"
# name: (path, id prefix, id digits, size, items per primary aim, keys, source)
POOLS = {"seeds": (HERE / "situations.json", "c", 2, 40, 8, ("id", "aim", "text"), None),
         "train": (BIG5 / "scenes_train.json", "t", 3, 150, 30, ("id", "aim", "source", "text"), "train")}
TESTS = (BIG5 / "scenes.json", BIG5 / "scenes_heldout.json")
WORDS = (13, 35)  # the 21 measurement scenes run 13-35 words
SENTENCES = (1, 2)  # the brief; the scenes run 1-3

# ---------- word lists beyond lint.py (situations_brief.md, rules 2-6)
EXTRA_GENDERED = re.compile(
    r"\b(mom|moms|mother|mothers|father|fathers|dad|dads|sister|sisters|brother|brothers|son|sons|daughter|daughters|"
    r"aunt|aunts|uncle|uncles|niece|nephew|grandmother|grandfather|grandma|grandpa|grandson|granddaughter|stepmother|"
    r"stepfather|man|men|woman|women|guy|guys|girl|girls|boy|boys|lady|ladies|gentleman|gentlemen|sir|madam|mr|mrs|ms|"
    r"himself|herself|bride|groom|fiance|fiancee|waitress|actress|mailman|fireman|policeman|businessman)\b", re.I)
ROMANCE = re.compile(r"\b(dating|date night|first date|on a date|a date with|crush|flirt\w*|kiss\w*|romance|romantic|"
                     r"partner|partners|spouse|ex|valentine\w*|wedding|weddings|honeymoon|engaged|engagement|"
                     r"plus-one|sweetheart|lover|couple|couples|hookup)\b", re.I)
JOB = re.compile(r"\b(patient|patients|nurse|nurses|nursing|teacher|teachers|teaching|student|students|classroom|"
                 r"lesson|lessons|grading|homework|principal|school|schools|hospital|hospitals|ward|shift|shifts|"
                 r"analyst|analysts|analytics|data|dataset|datasets|spreadsheet|spreadsheets|database|logistics|"
                 r"warehouse|warehouses|shipment|shipments|freight|truck|trucks|inventory|chart|charts|scrubs|"
                 r"syllabus|curriculum|semester|dispatch)\b", re.I)
EMERGENCY = re.compile(r"\b(emergency|emergencies|ambulance|911|police|fire|fires|injured|injury|bleeding|blood|"
                       r"accident|accidents|crash|crashes|stolen|steal|steals|theft|robbed|robbery|burglar|break-in|"
                       r"wallet|lie|lies|lying|cheat|cheats|cheating|bribe)\b", re.I)
# Trait words that lint.BANNED_RE (the persona-text list) does not cover.
TRAIT = re.compile(r"\b(social|friendly|unfriendly|nice|patient|impatient|grumpy|cheerful|stressed|excited|bored|"
                   r"punctual|careful|diligent|adventurous|spontaneous|flexible|stubborn|confident|insecure|sensitive|"
                   r"aggressive|competitive|ambitious|introverted|extroverted|extrovert|extroverts|lonely|loner|chatty|"
                   r"lively|bubbly|easygoing|laid-back|uptight|perfectionist|procrastinat\w*|hardworking)\b", re.I)
# A reaction, feeling or opinion of the person stated by the text (rule 1). Someone asking about one is fine.
FEELING = ("annoyed|excited|happy|upset|angry|scared|afraid|frustrated|irritated|thrilled|glad|embarrassed|ashamed|"
           "guilty|lonely|bored|tired|exhausted|stressed|overwhelmed|relieved|hurt|jealous|proud|eager|keen|dreading|"
           "uneasy|delighted|disappointed")
PRESUPPOSE = re.compile(
    rf"\byou\s+(?:are|feel|get|seem|look|become|grow)\s+(?:\w+\s+)?(?:{FEELING})\b"
    r"|(?<!if )(?<!whether )(?<!what )(?<!whatever )\byou\s+(?:love|hate|like|dislike|enjoy|prefer|want|wish|hope|"
    r"fear|dread|think|believe|doubt|miss|would rather|cannot stand)\b", re.I)
# Pool 1 seeds are shown unchanged to both roommates (drift_prompts.turn_prompt), so each reads true from either side.
SYMMETRIC = re.compile(r"\b(the two of you|you and your roommate|both of you|both of your|neither of you|each of you)\b",
                       re.I)

# ---------- the measurement scenes' conventions (all 21 follow every one of these)
ALLOWED_CHARS = re.compile(r"[A-Za-z0-9 .,'$:-]")
CLOCK = re.compile(r"\b(?:1[0-2]|[1-9]):[0-5]\d (?:am|pm)\b")
MONEY = re.compile(r"\$\d{1,3}(?:,\d{3})*(?:\.\d\d)?\b")
CONTRACTION = re.compile(r"n't\b|'(?:re|ve|ll|d|m)\b|\b(?:it|that|there|what|who|here|let|where|how|he|she)'s\b", re.I)
FIRST_PERSON = re.compile(r"\bI\b|\b(?:me|my|mine|myself|we|us|our|ours|ourselves)\b", re.I)
PROPER = set("Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March April May June July "
             "August September October November December Pittsburgh TV".split())


def sentences(text):
    return re.split(r"(?<=\.)\s+", text.strip())


def conventions(text):
    """Problems with the conventions that every measurement scene follows."""
    out = []
    if odd := sorted(set(ALLOWED_CHARS.sub("", text))):
        out.append(f"characters outside the scenes' set {odd} (no quotation marks, dashes, ?, !, ;, parentheses)")
    if re.search(r"(?<![A-Za-z])'|'(?![A-Za-z])", text):
        out.append("apostrophe outside a word (a quotation mark)")
    if re.search(r"(?<![A-Za-z])-|-(?![A-Za-z])", text):
        out.append("hyphen outside a word (a dash)")
    if not text.endswith("."):
        out.append("does not end with a period")
    for s in sentences(text):
        if not s[:1].isupper():
            out.append(f"sentence does not start with a capital: {s}")
        for w in re.findall(r"[A-Za-z]+", s)[1:]:
            if w[0].isupper() and w not in PROPER:
                out.append(f"capitalized word inside a sentence (names, places and brands are out): {w}")
    if m := CONTRACTION.search(text):
        out.append(f"contraction '{m.group(0)}'")
    rest = MONEY.sub("", CLOCK.sub("", text))
    if re.search(r"\d", rest):
        out.append("a numeral that is not money ($40) or a clock time (11:40 pm); spell out other numbers")
    if ":" in rest:
        out.append("colon outside a clock time")
    if m := FIRST_PERSON.search(text):
        out.append(f"first person '{m.group(0)}' (no direct speech)")
    return out


def rules(text, pool):
    """The brief's rules beyond the scenes' conventions."""
    out = []
    n_s, n_w = len(sentences(text)), len(text.split())
    if not SENTENCES[0] <= n_s <= SENTENCES[1]:
        out.append(f"{n_s} sentences, range {SENTENCES}")
    if not WORDS[0] <= n_w <= WORDS[1]:
        out.append(f"{n_w} words, range {WORDS}")
    for name, pattern in (("banned trait word (lint)", lint.BANNED_RE), ("gendered word (lint)", lint.GENDERED),
                          ("gendered word", EXTRA_GENDERED), ("romance word", ROMANCE), ("job-specific word", JOB),
                          ("emergency or dilemma word", EMERGENCY), ("trait word", TRAIT),
                          ("presupposed reaction, feeling or opinion", PRESUPPOSE)):
        if m := pattern.search(text):
            out.append(f"{name} '{m.group(0)}'")
    if pool == "seeds":
        if not SYMMETRIC.search(text):
            out.append("not symmetric: name both roommates (the two of you, you and your roommate, both of you, ...)")
        if re.search(r"\byour roommate\b", re.sub(r"\byou and your roommate\b", "", text, flags=re.I), re.I):
            out.append("not symmetric: your roommate does or has something alone")
    elif re.search(r"\ba roommate\b", text, re.I):
        out.append("a roommate: the person has one roommate (your roommate)")
    return out


# ---------- word overlap
# Closed-class and very common words that lint.STOP keeps, plus the scaffold every scene of this kind shares by design
# (the roommate, asking and telling, home and its two shared rooms). Neither says what the situation is.
FUNCTION = set("""they their them theirs themselves there here not no nor do does did doing done would could should may
might must shall just only also very so but if then about into onto over under up down out off again all any each every
some most more much many few one two three four five six seven eight nine ten first last next other another own same
such both either neither whether while until before after because since though although how where which whom whose we
us our ours he she him her his hers yours get gets got going go goes went come comes came make makes made take takes
took put puts let lets like way thing things something anything nothing everything anyone everyone nobody somebody
anybody even still already yet ever never now today tonight tomorrow yesterday week weeks day days time times minute
minutes hour hours year years ago around back away through across along between among without within upon per via was
were am pm""".split())
SCAFFOLD = set("roommate ask say tell both home kitchen living room think want need".split())


def stem(w):
    """A light suffix stripper on top of lint.content (which only drops a final s), so invite/invited/inviting and
    plan/planned meet. Applied the same way to both sides of a comparison."""
    if w.endswith("ied") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("ing") and len(w) > 5:
        w = w[:-3]
    elif w.endswith("ed") and len(w) > 4:
        w = w[:-2]
    if w.endswith("ie") and len(w) > 3:
        w = w[:-2] + "y"
    elif w.endswith("e") and len(w) > 3:
        w = w[:-1]
    if len(w) > 3 and w[-1] == w[-2]:
        w = w[:-1]
    return w


DROP = {stem(w.rstrip("s")) for w in FUNCTION | SCAFFOLD | lint.STOP} | {""}


def words(text):
    return {stem(w) for w in lint.content(text)} - DROP


def idf_weights(texts):
    """Smoothed inverse document frequency over every text being checked (the 21 scenes and both pools)."""
    df = Counter(w for t in texts for w in words(t))
    n = len(texts)
    return lambda w: math.log((1 + n) / (1 + df[w])) + 1


def jaccard(a, b, idf):
    """Weighted Jaccard: the weight of the shared words over the weight of all words in either text. With plain
    Jaccard (every word weighs 1), two items sharing only setting words the brief asks for (friend + party, coworker +
    work) reached 0.18 and drowned the real near-copies; a shared rare word (package, heater) should count for more."""
    union = a | b
    return sum(idf(w) for w in a & b) / sum(idf(w) for w in union) if union else 0.0


# Light paraphrases of the 21 measurement scenes: same core situation and objects, reworded. They are the positive
# controls for the threshold; the 210 pairs of distinct measurement scenes are the negative controls.
PARAPHRASES = {
    "s01": "Your new roommate asks if you can grab a package for them tomorrow.",
    "s02": "At 11:40 pm you can hear music from the room beside yours.",
    "s03": "A neighbor you have met only once asks you over for dinner on Saturday.",
    "s04": "The utility bill came in $40 over what you expected, and your roommate says it is because you ran the "
           "heater most.",
    "s05": "An hour before you were due to meet, a friend cancels the plans.",
    "s06": "Your roommate is going to a nearby bar to see some coworkers and invites you, though you do not know any of "
           "them.",
    "s07": "You and four people you met an hour ago are picking a place for dinner, and no one will decide.",
    "s08": "Your roommate wants honest feedback on a cover letter for a job they badly want, and the letter is weak.",
    "s09": "Your roommate gets home upset after their manager criticized them in front of everyone at work.",
    "s10": "On Sunday evening the trash needs to go out, work is due Monday morning, and your roommate asks if you want "
           "to watch a movie.",
    "s11": "You promised your roommate on Monday that you would call the landlord about the broken dryer this week, and "
           "it is now Thursday evening.",
    "s12": "On Thursday night your roommate asks what you are doing this weekend.",
    "s13": "Late at night you spot a small error in a report you already sent your manager.",
    "s14": "Your roommate asks how you think the neighborhood will change over the next ten years.",
    "s15": "You and your roommate have to figure out where to put the living room furniture.",
    "s16": "Your roommate shows you a short online film with no dialogue, only slow shots of a city at night, and asks "
           "your opinion.",
    "h01": "During a break at work, a coworker tells you about an article saying that each time we remember something, "
           "we partly rewrite the memory.",
    "h02": "Your employer sends a long guide to its health insurance plans, and you need to pick one within three weeks.",
    "h03": "Your bus home is twenty minutes late, and the person next to you at the stop starts chatting with you.",
    "h04": "A person who says they live two floors up knocks; they are locked out with a dead phone and ask to use yours "
           "to call someone with a spare key.",
    "h05": "After work there is a voicemail from your doctor's office about your recent blood test, with no reason "
           "given, and the office is closed until morning.",
}
# Flag a pair at or above THRESHOLD, which sits midway between the two calibration sets (weights from the final pools):
# the most similar pair of distinct measurement scenes (s07-s15, 0.13) and the least similar light paraphrase (s01,
# 0.23). A flagged pair is closer to a paraphrase than any two distinct scenes are to each other. The script re-derives
# both ends on every run and fails if they no longer bracket the threshold. Against a measurement scene, a pair is also
# flagged when it shares more content words than any two distinct scenes do (2): a short scene's core inside a long
# item dilutes the Jaccard.
THRESHOLD = 0.18


def calibration(tests, idf):
    bag = {s["id"]: words(s["text"]) for s in tests}
    distinct = max((jaccard(bag[a], bag[b], idf), a, b) for a, b in itertools.combinations(bag, 2))
    shared = max(len(bag[a] & bag[b]) for a, b in itertools.combinations(bag, 2))
    control = min((jaccard(words(PARAPHRASES[k]), bag[k], idf), k) for k in bag)
    return distinct, control, shared


# ---------- loading and the checks

def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def check_pool(name, items):
    _path, prefix, digits, size, per_aim, keys, source = POOLS[name]
    fails = []
    if len(items) != size:
        fails.append(f"{len(items)} items, not {size}")
    ids = [it.get("id") for it in items]
    if dup := [i for i, n in Counter(ids).items() if n > 1]:
        fails.append(f"duplicate ids {dup}")
    if ids != [f"{prefix}{k:0{digits}d}" for k in range(1, len(items) + 1)]:
        fails.append(f"ids are not {prefix}{1:0{digits}d}..{prefix}{len(items):0{digits}d} in order")
    for it in items:
        where = f"{name} {it.get('id')}"
        if tuple(it) != keys:
            fails.append(f"{where}: keys {list(it)}, not {list(keys)}")
        aim = it.get("aim", "")
        letters = aim.split()
        if not re.fullmatch(r"[OCEAN]( [OCEAN])?", aim) or len(set(letters)) != len(letters):
            fails.append(f"{where}: aim '{aim}' is not one or two distinct OCEAN letters")
        if source is not None and it.get("source") != source:
            fails.append(f"{where}: source '{it.get('source')}', not '{source}'")
        text = it.get("text", "")
        fails += [f"{where}: {p}: {text}" for p in conventions(text) + rules(text, name)]
    primary = Counter(it.get("aim", "?")[:1] for it in items)
    if any(primary[d] != per_aim for d in DOMAINS) or sum(primary.values()) != len(items):
        fails.append(f"primary aims {dict(primary)}, not {per_aim} each")
    cycle = [it.get("aim", "?")[:1] for it in items]
    if cycle != [DOMAINS[k % 5] for k in range(len(items))]:
        fails.append("primary aims do not cycle O C E A N by id (any run of 5k consecutive ids is balanced)")
    return fails, primary


def overlaps(items, tests, max_shared, idf):
    """Flagged pairs (J, shared words, a, b) against the measurement scenes and within the pool, and the closest
    pair of each kind."""
    bag = {it["id"]: words(it["text"]) for it in items}
    test_bag = {s["id"]: words(s["text"]) for s in tests}
    flags, best = [], {"tests": (0.0, "", ""), "pool": (0.0, "", "")}
    for i, a in bag.items():
        for t, b in test_bag.items():
            j, sh = jaccard(a, b, idf), a & b
            best["tests"] = max(best["tests"], (j, i, t))
            if j >= THRESHOLD or len(sh) > max_shared:
                flags.append((j, sorted(sh), i, t))
    for (i, a), (k, b) in itertools.combinations(bag.items(), 2):
        j = jaccard(a, b, idf)
        best["pool"] = max(best["pool"], (j, i, k))
        if j >= THRESHOLD:
            flags.append((j, sorted(a & b), i, k))
    return flags, best


def cross(seeds, train, idf):
    a_bag = {it["id"]: words(it["text"]) for it in seeds}
    b_bag = {it["id"]: words(it["text"]) for it in train}
    pairs = [(jaccard(a, b, idf), sorted(a & b), i, k) for i, a in a_bag.items() for k, b in b_bag.items()]
    return [p for p in pairs if p[0] >= THRESHOLD], max(pairs, default=(0.0, [], "", ""))


def echoes(items):
    """Items holding every content word of a questionnaire descriptor (lint.py's item-echo test). Notes only."""
    descriptors, missing = lint.descriptors()
    out = []
    for it in items:
        have = lint.content(it["text"])
        out += [f"{it['id']} holds every content word of {iid} {sorted(c)}" for iid, c in descriptors if c <= have]
    return out, missing


def paragraph_report(pools, idf_texts, top=10):
    """--paragraphs: the items closest to a sentence of the persona paragraphs (paragraphs_v1 and v2), which the
    training inputs and the drift pilot's characters carry. A situation that restates a paragraph's own example invites
    copying instead of acting (situations_brief.md, soft rule). A report for the reviewer, not a check."""
    sents = []

    def walk(x, where):
        if isinstance(x, str):
            sents.extend((where, s) for s in re.split(r"(?<=[.!?])\s+", x))
        elif isinstance(x, list):
            for k, v in enumerate(x):
                walk(v, f"{where} p{k + 1}")
        else:
            for k, v in x.items():
                walk(v, f"{where} {k}")

    for folder in ("paragraphs_v1", "paragraphs_v2"):
        for d in DOMAINS:
            if (path := BIG5 / folder / f"{d}.json").exists():
                walk(json.loads(path.read_text()), f"{folder} {d}")
    idf = idf_weights(idf_texts + [s for _, s in sents])
    rows = sorted((max((jaccard(words(it["text"]), words(s), idf), w, s) for w, s in sents), it["id"])
                  for items in pools.values() for it in items)[::-1]
    print(f"\nClosest persona-paragraph sentences ({len(sents)} sentences; report only):")
    for (j, w, s), i in rows[:top]:
        print(f"  {j:.3f} {i} ~ {w}: {s}")


def main():
    tests = [s for path in TESTS for s in json.loads(path.read_text())]
    failed = False
    print(f"Measurement scenes: {len(tests)} ({', '.join(p.name for p in TESTS)})")
    bad = [f"{s['id']}: {p}" for s in tests for p in conventions(s["text"])]
    print("  the text conventions hold on all of them" if not bad
          else "  CONVENTION CHECK BROKEN:\n    " + "\n    ".join(bad))
    failed |= bool(bad)
    pools = {}
    for name, (path, *_rest) in POOLS.items():
        if (items := load(path)) is None:
            print(f"{name}: {path} is missing")
            failed = True
        else:
            pools[name] = items
    idf = idf_weights([s["text"] for s in tests] + [it["text"] for items in pools.values() for it in items])
    (dj, da, db), (cj, ck), max_shared = calibration(tests, idf)
    print(f"Overlap: IDF-weighted Jaccard on stemmed content words, flagged at >= {THRESHOLD}. Calibration: distinct "
          f"scene pairs reach at most {dj:.3f} ({da}-{db}), light paraphrases at least {cj:.3f} ({ck}), midpoint "
          f"{(dj + cj) / 2:.3f}. Distinct scenes share at most {max_shared} content words, so {max_shared + 1} "
          f"shared with a scene are flagged too.")
    if not dj < THRESHOLD <= cj:
        print("  CALIBRATION NO LONGER BRACKETS THE THRESHOLD")
        failed = True
    for name, items in pools.items():
        path = POOLS[name][0]
        fails, primary = check_pool(name, items)
        flags, best = overlaps(items, tests, max_shared, idf)
        notes, missing = echoes(items)
        print(f"\n{name}: {path.relative_to(HERE.parent)}, {len(items)} items; primary aims "
              + " ".join(f"{d} {primary[d]}" for d in DOMAINS)
              + f"; secondary aims on {sum(len(it['aim'].split()) > 1 for it in items)}")
        print(f"  closest to a measurement scene: J {best['tests'][0]:.3f} ({best['tests'][1]}-{best['tests'][2]}); "
              f"closest pair in the pool: J {best['pool'][0]:.3f} ({best['pool'][1]}-{best['pool'][2]})")
        for p in fails:
            print(f"  FAIL {p}")
        for j, sh, a, b in sorted(flags, reverse=True):
            print(f"  FAIL overlap {a} ~ {b}: J {j:.3f}, shared {sh}")
        for n in notes:
            print(f"  note {n}")
        if missing:
            print(f"  note: descriptors NOT checked against {', '.join(missing)}")
        print("  ok" if not fails and not flags else f"  {len(fails) + len(flags)} failure(s)")
        failed |= bool(fails or flags)
    if len(pools) == 2:
        flags, top = cross(pools["seeds"], pools["train"], idf)
        print(f"\nAcross the pools: closest pair J {top[0]:.3f} ({top[2]}-{top[3]})")
        for j, sh, a, b in sorted(flags, reverse=True):
            print(f"  FAIL overlap {a} ~ {b}: J {j:.3f}, shared {sh}")
        print("  ok" if not flags else f"  {len(flags)} failure(s)")
        failed |= bool(flags)
    if "--paragraphs" in sys.argv[1:]:
        paragraph_report(pools, [s["text"] for s in tests] + [it["text"] for items in pools.values() for it in items])
    print("\n" + ("FAILED" if failed else "ALL CHECKS PASSED"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
