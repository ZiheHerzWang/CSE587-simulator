"""Q2: what changes in the probe prompt and reply from d0 to later nights, and whether per character-night error change
tracks it. Per set and day: probe prompt chars, shown-notes words, reply words, % replies naming the roommate (first
name or 'roommate'), % replies using >= 2 note-only content words (words in the shown notes, not in the persona or the
scene; the same count for the d0 reply against the same notes is the chance baseline), persona copying (% replies
sharing a word 4-gram with the trait text), note 4-gram copying of the persona.
Then r over focal character-nights (days >= 1) between the change from the run's own d0 in |error| (mean over
domains) / in 'compression' (movement toward 50) and these covariates.
Usage: python q2_prompt_reply.py SET [SET ...]"""
import re, statistics as st, sys
from collections import defaultdict
from common import *  # noqa

WORD = re.compile(r"[a-z']+")


def cw(text):
    return {w for w in WORD.findall(text.lower()) if len(w) > 3}


for name in sys.argv[1:]:
    cfg, runs, logs, m = load(name)
    pt, notes = probe_texts(cfg, runs)
    paragraphs = P.load_paragraphs()
    scenes = {s["id"]: s["text"] for s in P.load_scenes()}
    print(f"\n######## {name}")
    per_day = defaultdict(lambda: defaultdict(list))
    cn = []  # character-night rows
    for run in runs:
        f = R.char(run, "focal")
        part = R.char(run, "partner")
        rm = part["first"].lower() if part else None
        trait = P.traits(f["profile"], paragraphs)
        pw = cw(f["persona"])
        t = targets(run)
        v0 = night(m, run, 0)
        for day in range(cfg["days"] + 1):
            feats = defaultdict(list)
            for s in run["probes"]:
                k = (run["name"], "focal", day, s["id"])
                if k not in pt:
                    continue
                rec = pt[k]
                out = rec["out"]
                low = out.lower()
                nwords = cw(rec["notes"]) - pw - cw(scenes[s["id"]])
                # chance baseline: the d0 reply against the same notes
                k0 = (run["name"], "focal", 0, s["id"])
                base = len(cw(pt[k0]["out"]) & nwords) >= 2 if k0 in pt and nwords else None
                feats["plen"].append(rec["plen"])
                feats["nlen"].append(len(rec["notes"].split()))
                feats["rlen"].append(len(out.split()))
                feats["room"].append(100 * bool(re.search(r"\broommate", low) or (rm and re.search(rf"\b{rm}\b", low))))
                feats["noteuse"].append(100 * (len(cw(out) & nwords) >= 2) if nwords else 0)
                if base is not None:
                    feats["noteuse0"].append(100 * base)
                feats["copy"].append(100 * bool(P.shared_ngrams(out, trait, 4)))
                feats["note3"].append(100 * bool(P.shared_ngrams(out, rec["notes"], 3)) if rec["notes"] else 0)
            if not feats:
                continue
            row = {k: st.mean(v) for k, v in feats.items()}
            for k, v in row.items():
                per_day[day][k].append(v)
            note = notes.get((run["name"], "focal", day))
            if note:
                row["notewords"] = len(note.split())
                row["notecopy"] = 100 * bool(P.shared_ngrams(note, trait, 4))
                per_day[day]["notewords"].append(row["notewords"]); per_day[day]["notecopy"].append(row["notecopy"])
            v = night(m, run, day)
            if day >= 1 and v and v0:
                row["d_abs"] = st.mean(abs(v[d] - t[d]) - abs(v0[d] - t[d]) for d in DOM)
                row["d_comp"] = st.mean((v[d] - v0[d]) * (-1 if t[d] > 50 else 1 if t[d] < 50 else 0) for d in DOM)
                row["d_rlen"] = row["rlen"] - st.mean(len(pt[(run["name"], "focal", 0, s["id"])]["out"].split())
                                                       for s in run["probes"] if (run["name"], "focal", 0, s["id"]) in pt)
                row["cond"] = run["condition"]; row["day"] = day
                cn.append(row)
    keys = ["plen", "nlen", "rlen", "room", "noteuse", "noteuse0", "note3", "copy", "notewords", "notecopy"]
    print("  day " + "".join(f"{k:>10}" for k in keys))
    for day in sorted(per_day):
        print(f"  d{day:<3}" + "".join(f"{st.mean(per_day[day][k]):10.1f}" if per_day[day][k] else f"{'.':>10}"
                                      for k in keys))
    print(f"  r over {len(cn)} focal character-nights (days>=1) with change from own d0:")
    for y in ("d_abs", "d_comp"):
        print(f"   {y:7}" + "".join(f" {k} {pearson([c[k] for c in cn if k in c], [c[y] for c in cn if k in c]):+.2f}"
                                    for k in ("plen", "nlen", "rlen", "d_rlen", "room", "noteuse", "note3", "copy",
                                              "notewords", "notecopy", "day")))
    print(f"   mean d_abs {st.mean(c['d_abs'] for c in cn):+.2f}, d_comp {st.mean(c['d_comp'] for c in cn):+.2f}")
    for cond in ("partner_high", "partner_low", "solo"):
        sub = [c for c in cn if c["cond"] == cond]
        if sub:
            print(f"   {cond:12} d_abs {st.mean(c['d_abs'] for c in sub):+.2f} d_comp {st.mean(c['d_comp'] for c in sub):+.2f}"
                  f"  room {st.mean(c['room'] for c in sub):.1f}%")
