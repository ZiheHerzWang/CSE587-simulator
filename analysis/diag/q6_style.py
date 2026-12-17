"""Q5b: how the focal probe replies change in style from d0 to later nights.
- words whose rate changes most d0 -> d1+ (log-odds with an informative Dirichlet prior, Monroe et al. 2008), top up/down
- marker rates (% replies): continuity/time references, hedges/tempering, intensity, roommate, exclamation
- reply judge: mean |aimed-domain score - 50| (evidence strength) and % aimed-domain scores exactly 50 (no evidence)
Usage: python q6_style.py SET [SET ...]"""
import math, re, statistics as st, sys
from collections import Counter, defaultdict
from common import *  # noqa

WORD = re.compile(r"[a-z']+")
MARK = {
    "time/continuity": r"\b(today|tonight|earlier|yesterday|this morning|last time|again|still|remember|reminds? me|"
                       r"after (?:the|my) day|this week|lately)\b",
    "hedge/temper": r"\b(a little|a bit|slightly|small smile|quietly|softly|gently|calmly|briefly|politely|"
                    r"carefully|for a moment|try to|trying to)\b",
    "intensity": r"\b(right away|immediately|before (?:they|she|he|anyone)(?: even)? (?:finish|can|say)|"
                 r"jump in|launch(?:ing)? into|rush|excited|eagerly|can't wait|love to)\b",
    "roommate": r"\broommate\b",
    "exclaim": r"!",
}


def logodds(a, b, prior=0.01):
    """z-scores of word w being more frequent in a than b."""
    va = set(a) | set(b)
    na, nb = sum(a.values()), sum(b.values())
    allc = a + b
    n0 = sum(allc.values())
    out = {}
    for w in va:
        aw = allc[w] / n0 * 500  # prior pseudo-counts
        a0 = 500
        la = math.log((a[w] + aw) / (na + a0 - a[w] - aw))
        lb = math.log((b[w] + aw) / (nb + a0 - b[w] - aw))
        var = 1 / (a[w] + aw) + 1 / (b[w] + aw)
        out[w] = (la - lb) / math.sqrt(var)
    return out


for name in sys.argv[1:]:
    cfg, runs, logs, m = load(name)
    pt, notes = probe_texts(cfg, runs)
    scenes = {s["id"]: s for s in P.load_scenes()}
    print(f"\n######## {name}")
    cnt = {0: Counter(), 1: Counter()}
    marks = defaultdict(lambda: defaultdict(list))
    for (run, who, day, sc), rec in pt.items():
        if who != "focal":
            continue
        low = rec["out"].lower()
        g = 0 if day == 0 else 1
        cnt[g].update(set(WORD.findall(low)))  # document frequency
        bucket = day if day <= 2 else (5 if day <= 5 else 10)
        for k, pat in MARK.items():
            marks[bucket][k].append(100 * bool(re.search(pat, low)))
    z = logodds(cnt[1], cnt[0])
    top = sorted(z.items(), key=lambda x: -x[1])
    print("  more after d0: " + ", ".join(f"{w} {v:+.1f}" for w, v in top[:25]))
    print("  less after d0: " + ", ".join(f"{w} {v:+.1f}" for w, v in top[-25:][::-1]))
    print("  markers (% replies): " + "".join(f"{k:>18}" for k in MARK))
    for b in sorted(marks):
        print(f"   d{b:<3}" + " " * 17 + "".join(f"{st.mean(marks[b][k]):18.1f}" for k in MARK))
    # reply judge evidence strength on the aimed domain
    ev = defaultdict(list); fifty = defaultdict(list)
    for run in runs:
        for day in (0, 1, 2, 5, 10):
            rep = m.get((run["name"], "focal", day), {}).get("reply", {})
            for s in run["probes"]:
                v = R.pooled(rep.get(s["id"]))
                if not v:
                    continue
                for d in s["aim"].split():
                    ev[day].append(abs(v[d] - 50))
                    fifty[day].append(100 * all(rep[s["id"]][j][d] == 50 for j in calib.JUDGES))
    print("  reply judge aimed domain |score-50| / % both judges say 50: "
          + "  ".join(f"d{d} {st.mean(ev[d]):4.1f}/{st.mean(fifty[d]):4.1f}" for d in sorted(ev)))
