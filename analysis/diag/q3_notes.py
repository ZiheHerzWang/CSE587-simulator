"""Q3: does note content carry off-target behavior into the probes? Crude lexicons per domain (pos minus neg counts
in the focal's notes up to night d, i.e. what that night's probes saw; the latest note alone too), and the day
judge (the focal's own lines that day) as a content proxy.
  - r(note score, target) over character-nights: do notes encode the persona at all?
  - r(note score, change) and r(day judge error, change), change = night-d behavior - mean of the seed's d0 nights,
    pooled and within focal (both demeaned by focal), per domain, days >= 1.
  - off-target notes: % of notes of low-target (<35) and high-target (>65) focals with any pos / any neg marker.
  - drop by condition: r(target, behavior) d0 vs d1 for partner_high, partner_low, solo.
Usage: python q3_notes.py SET [SET ...]"""
import re, statistics as st, sys
from collections import defaultdict
from common import *  # noqa

LEX = {
    "E": (r"\b(chat\w*|talk(?:ed|ing)?|laugh\w*|part(?:y|ies)|friends?|invit\w*|hang(?:ing)? out|hung out|met up|"
          r"group|joke\w*|joking|catch(?:ing)? up|called|bar|game night|neighbors?)\b",
          r"\b(alone|quiet\w*|stayed in|by myself|read(?:ing)?|skipp\w*|declin\w*|kept to myself|headphones|"
          r"avoid\w*)\b"),
    "N": (r"\b(worr\w*|anxious|anxiety|nervous|stress\w*|upset|panic\w*|overwhelm\w*|double-check\w*|afraid|tense|"
          r"uneasy|frustrat\w*|scared|dread\w*)\b",
          r"\b(calm\w*|relax\w*|fine|easy|peaceful|unbothered)\b"),
    "A": (r"\b(help\w*|thank\w*|apologi\w*|agree\w*|offer\w*|compromis\w*|apprecia\w*|kind\w*|support\w*|shar\w*)\b",
          r"\b(argu\w*|insist\w*|refus\w*|annoy\w*|complain\w*|snap\w*|blam\w*|rude|ignor\w*|disagre\w*|irritat\w*)\b"),
    "C": (r"\b(clean\w*|organi[sz]\w*|schedul\w*|finish\w*|on time|plan\w*|list|paid|label\w*|checklist|budget\w*|"
          r"tid(?:y|ied)\w*)\b",
          r"\b(forg[oe]t\w*|late|mess\w*|dishes still|put off|procrastinat\w*|pile\w*|unpaid|dirty)\b"),
    "O": (r"\b(museum|art\w*|curio\w*|article|documentar\w*|learn\w*|explor\w*|ideas?|book\w*|poem\w*|music|"
          r"wonder\w*|new)\b", r"\b(usual|routine|same as always)\b"),
}


def score(text, d):
    low = text.lower()
    return len(re.findall(LEX[d][0], low)) - len(re.findall(LEX[d][1], low))


def demean(rows, key):
    by = defaultdict(list)
    for r in rows:
        by[r["focal"]].append(r[key])
    mu = {f: st.mean(v) for f, v in by.items()}
    return [r[key] - mu[r["focal"]] for r in rows]


for name in sys.argv[1:]:
    cfg, runs, logs, m = load(name)
    notes = {}
    for run in runs:
        for r in D.latest_valid(logs[run["name"]]).values():
            if r["kind"] == "summary" and r["who"] == "focal":
                notes[(run["name"], r["day"])] = " ".join(r["output"].split())
    base = R.baseline(runs, lambda run, c, day: night(m, run, day))
    print(f"\n######## {name}")
    rows = defaultdict(list)
    off = defaultdict(lambda: defaultdict(list))
    for run in runs:
        t = targets(run)
        b0 = base.get((run["focal"], run["seed"]))
        for day in range(1, cfg["days"] + 1):
            v = night(m, run, day)
            note = notes.get((run["name"], day))
            if not (v and b0 and note):
                continue
            upto = " ".join(notes.get((run["name"], k), "") for k in range(1, day + 1))
            dj = night(m, run, day, "judge_day")
            for d in DOM:
                rows[d].append({"focal": run["focal"], "t": t[d], "chg": v[d] - b0[d], "cum": score(upto, d),
                                "last": score(note, d), "dj": (dj[d] - t[d]) if dj else None, "day": day,
                                "cond": run["condition"]})
                if day == 1:
                    low = note.lower()
                    off[(d, band(t[d]))]["pos"].append(100 * bool(re.search(LEX[d][0], low)))
                    off[(d, band(t[d]))]["neg"].append(100 * bool(re.search(LEX[d][1], low)))
    print("  dom  r(note,target)  r(cum note,chg) within-focal  r(day1 note,chg d1)  r(dayjudge err,chg) within"
          "   day-1 notes with pos/neg marker: low-target | high-target")
    for d in DOM:
        rs = rows[d]
        d1 = [r for r in rs if r["day"] == 1]
        dj = [r for r in rs if r["dj"] is not None]
        print(f"  {d}    {pearson([r['last'] for r in rs], [r['t'] for r in rs]):+.2f}           "
              f"{pearson([r['cum'] for r in rs], [r['chg'] for r in rs]):+.2f}  "
              f"{pearson(demean(rs, 'cum'), demean(rs, 'chg')):+.2f}         "
              f"{pearson([r['last'] for r in d1], [r['chg'] for r in d1]):+.2f}            "
              f"{pearson([r['dj'] for r in dj], [r['chg'] for r in dj]):+.2f}  "
              f"{pearson(demean(dj, 'dj'), demean(dj, 'chg')):+.2f}        "
              f"{st.mean(off[(d, 'low')]['pos']) if off[(d, 'low')]['pos'] else float('nan'):4.0f}/"
              f"{st.mean(off[(d, 'low')]['neg']) if off[(d, 'low')]['neg'] else float('nan'):3.0f} | "
              f"{st.mean(off[(d, 'high')]['pos']) if off[(d, 'high')]['pos'] else float('nan'):4.0f}/"
              f"{st.mean(off[(d, 'high')]['neg']) if off[(d, 'high')]['neg'] else float('nan'):3.0f}")
    line = []
    for cond in ("partner_high", "partner_low", "solo"):
        cells = []
        for day in (0, 1, 2, cfg["days"]):
            T, B = [], []
            for run in runs:
                if run["condition"] != cond:
                    continue
                v = night(m, run, day)
                if v:
                    for d in DOM:
                        T.append(targets(run)[d]); B.append(v[d])
            cells.append(f"d{day} {pearson(T, B):.2f}")
        line.append(f"{cond} " + " ".join(cells))
    print("  r by condition: " + " | ".join(line))
