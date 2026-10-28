"""Lint for the Big Five persona paragraphs (writing_brief.md; SPEC D9). A sentence fails when it holds every content
word of a questionnaire descriptor (each comma-separated phrase of a BFI-2 or IPIP item counts on its own, so a
one-word descriptor such as "sociable" is banned outright), a word from the brief's banned list, a gendered word or a
quotation mark. Also checks part lengths and the high/low mirroring. A stage 3 file (writing_brief_v2.md) may hold only
some poles and versions plus "lean" paragraphs; mirroring is checked where both poles have a version. Usage:
python lint.py [paragraph dir]."""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOMAINS = "OCEAN"
STOP = set("a an the you your yourself to of and or in on at for with by is am are be been has have had it its that "
           "this as from than when what who why will can i me my someone tends tend often usually".split())
# writing_brief.md rule 1, plus forms the plain words would miss
BANNED = ("talkative quiet outgoing sociable shy reserved assertive energetic enthusiastic kind warm compassionate cold "
          "rude polite respectful trusting suspicious skeptical forgiving cooperative helpful generous selfish organized "
          "disorganized messy tidy neat careless reliable dependable responsible lazy efficient persistent thorough worry "
          "worried worries worrying worrier anxious nervous tense relaxed calm depressed sad moody temperamental "
          "emotional stable curious artistic creative original inventive imaginative deep complex personality "
          "introvert extravert balanced moderate average").split()
BANNED_RE = re.compile(r"\b(" + "|".join(BANNED) + r")(ly|ness|s)?\b|\bin between\b", re.I)
GENDERED = re.compile(r"\b(he|she|his|her|hers|him|boyfriend|girlfriend|husband|wife)\b", re.I)
PART_WORDS = [(14, 17), (30, 40), (50, 60), (40, 45)]
MID_WORDS = (55, 70)  # also the lean paragraphs M- and M+


def content(text):
    return {w.rstrip("s") for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP}


def descriptors():
    """(item id, content words) per comma-separated phrase. bfi2.json is gitignored (copyright), so a fresh clone
    lints against IPIP only and says so."""
    out, missing = [], []
    for name in ("bfi2", "ipip50"):
        path = HERE / "data" / f"{name}.json"
        if not path.exists():
            missing.append(name)
            continue
        for item in json.loads(path.read_text())["items"]:
            out += [(f"{name}#{item['n']}", c) for c in map(content, item["text"].split(",")) if c]
    return out, missing


def words(text):
    return len(text.split())


def check(paragraphs, items):
    """paragraphs: {domain: {"high"/"low": {version: [4 parts]}, "mid": {version: text}}} -> list of problems."""
    problems = []
    for d, doc in paragraphs.items():
        texts = [(f"{d} {pole} {v} p{k + 1}", part) for pole in ("high", "low") for v, parts in doc.get(pole, {}).items()
                 for k, part in enumerate(parts)] + [(f"{d} mid {v}", t) for v, t in doc.get("mid", {}).items()]
        texts += [(f"{d} lean {pole} {v}", t) for pole, by_v in doc.get("lean", {}).items() for v, t in by_v.items()]
        for where, text in texts:
            for sentence in re.split(r"(?<=[.!?])\s+", text):
                if m := BANNED_RE.search(sentence):
                    problems.append(f"{where}: banned word '{m.group(0)}': {sentence}")
                if m := GENDERED.search(sentence):
                    problems.append(f"{where}: gendered word '{m.group(0)}': {sentence}")
                if '"' in sentence or "“" in sentence:
                    problems.append(f"{where}: quotation mark: {sentence}")
                have = content(sentence)
                for iid, c in items:
                    if c <= have:
                        problems.append(f"{where}: echoes {iid} {sorted(c)}: {sentence}")
        for pole in ("high", "low"):
            for v, parts in doc.get(pole, {}).items():
                if len(parts) != 4:
                    problems.append(f"{d} {pole} {v}: {len(parts)} parts, not 4")
                for k, part in enumerate(parts[:4]):
                    if not PART_WORDS[k][0] <= words(part) <= PART_WORDS[k][1]:
                        problems.append(f"{d} {pole} {v} p{k + 1}: {words(part)} words, range {PART_WORDS[k]}")
        for v in set(doc.get("high", {})) & set(doc.get("low", {})):
            for k in range(4):
                hi, lo = words(doc["high"][v][k]), words(doc["low"][v][k])
                if abs(hi - lo) > 5:
                    problems.append(f"{d} {v} p{k + 1}: high {hi} vs low {lo} words")
        mids = [(f"mid {v}", t) for v, t in doc.get("mid", {}).items()]
        mids += [(f"lean {pole} {v}", t) for pole, by_v in doc.get("lean", {}).items() for v, t in by_v.items()]
        for where, t in mids:
            if not MID_WORDS[0] <= words(t) <= MID_WORDS[1]:
                problems.append(f"{d} {where}: {words(t)} words, range {MID_WORDS}")
    return problems


def load(folder):
    return {d: json.loads((folder / f"{d}.json").read_text()) for d in DOMAINS if (folder / f"{d}.json").exists()}


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "paragraphs_v1"
    items, missing = descriptors()
    paragraphs = load(folder)
    problems = check(paragraphs, items)
    print(f"{folder.name}: domains {''.join(paragraphs)}; {len(items)} descriptors"
          + (f"; NOT checked against {', '.join(missing)}" if missing else ""))
    print("\n".join(problems) or "no problems")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
