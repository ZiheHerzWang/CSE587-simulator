"""Readable transcripts and the cross-run summary (duo pilot v2). Bands from the design review C27, C31, C37, C38 and
O07; a flag marks a band that was missed, for a person to read, not a pass/fail gate. v2 adds the conversation clock
(TAKES, PAUSE, REPLY_IN), plans, reflections and memory importance."""
import csv
import json
import random
import re
import statistics as st
from collections import Counter, defaultdict

import sim as S
import world as W

ASSISTANT = re.compile(r"happy to help|let me know if|feel free|great question|i appreciate (you|that)|is there anything",
                       re.I)
VALIDATION = re.compile(r"^(that's|that sounds|oh,? that's) (so |really )?(great|awesome|amazing|cool|wonderful)|"
                        r"i love that|\btotally\b|\babsolutely\b", re.I)
LEAK = re.compile(r"introvert|extrovert|extravert|mbti|personality type|\bas an ai\b|language model|simulation", re.I)
DISCLOSE = re.compile(r"girlfriend|boyfriend|marr|serious relationship|my (mom|parents) (want|keep)", re.I)
INSULT = re.compile(r"\b(stupid|idiot|dumb|shut up|loser|pathetic|creep|annoying|weirdo|get lost|who cares)\b", re.I)
LEAVE_CUE = re.compile(r"want to (go|leave|stop)|bored|tired of|excuse myself", re.I)
NEED_WORDS = {"hunger": (75, r"hungr|eat|food|starv|dinner|lunch|snack"), "thirst": (80, r"thirst|drink|water"),
              "bladder": (90, r"bathroom|restroom|toilet|pee"), "energy": (25, r"tired|exhaust|sleep|nap|rest")}
ENERGY_BANDS = ["exhausted", "tired", "fine", "energetic"]
MOOD_BANDS = ["bad", "a bit down", "okay", "good", "great"]
SURVEY_MOOD_BAND = {1: 0, 2: 0, 3: 1, 4: 2, 5: 3, 6: 3, 7: 4}  # 1-7 item labels -> program mood band index
NAN = float("nan")


def mean(xs):
    xs = list(xs)
    return st.mean(xs) if xs else NAN


def energy_band(e):  # the edges of sim.body()
    return 0 if e <= 25 else 1 if e <= 45 else 2 if e <= 70 else 3


def mood_band(m):
    return 0 if m <= 30 else 1 if m <= 42 else 2 if m <= 58 else 3 if m <= 70 else 4


def before(row, e):
    """The last state row (written every 5 game minutes, at the end of that step) before event e."""
    t = e["s"] - S.STEP - (e["s"] - S.STEP) % 300
    return row.get((S.day_of(t), S.hhmm(t), e["who"]))


def when(e):
    return S.hhmm(e["when"]) + (" (next day)" if S.day_of(e["when"]) > e["day"] else "")


def transcript(name, events):
    out, day = [f"# {name}", "", "Private reactions and thoughts are shown in italics; the other person never "
                "sees them. Ratings come from a separate private call after each line and never enter any prompt.", ""], None
    for e in events:
        if e["day"] != day:
            day = e["day"]
            out += ["", f"## {W.DAY_NAME[day]}", ""]
        t, w, k = e["time"], e.get("who", ""), e["type"]
        render = {
            "arrive": lambda: f"**{t}** {w} arrives with boxes.",
            "decision": lambda: f"**{t}** {w}: *{e['thought']}* → {e['action']}: {e['detail']}"
                        + (f" · says \"{e['say']}\"" if e["say"] else "") + (f" · also {e['also']}" if e["also"] else "")
                        + (f" · texts {e['message']}" if e["message"] and not e["message"].lower().startswith("none") else ""),
            "utterance": lambda: (f"> *{w}, inside: {e['inner']}*  \n" if e.get("inner") else "")
                         + (f"> **{w}** {'texts' if e.get('kind') == 'text' else 'as they left' if e.get('kind') == 'parting' else 'to ' + e['to']}"
                            + (f" (after {e['pause']:g} s)" if e.get("pause") else "") + f": \"{e['say']}\""
                            + (f" ({e['takes']:.1f} s)" if e.get("takes") else "")
                            if e["say"] else f"> **{w}** says nothing."),
            "rating": lambda: f">  ↳ {w} rates {e['about']}: liking {e['liking']}/7, romantic {e['romantic']}/7"
                      if e.get("sample") == 0 else None,
            "closing": lambda: f"**{t}** Afterwards, *{w}: {e['inner']}* (liking {e['liking']}, romantic "
                       f"{e['romantic']}, mood {e['mood']:+d})" if e.get("mood") is not None else None,
            "eat": lambda: f"**{t}** {w} eats {e['dish']}" + (f" — tastes {e['verdict']}" if e.get("verdict") else "") + ".",
            "snack": lambda: f"**{t}** {w} has a snack ({e['item']}).",
            "drink": lambda: f"**{t}** {w} drinks {e['drink']}{' (while out)' if e.get('auto') else ''}.",
            "bathroom": lambda: f"**{t}** {w} uses the bathroom{' (could not wait)' if e['how'] == 'forced' else ''}.",
            "night_wakeup": lambda: f"**{t}** {w} wakes up to use the bathroom.",
            "order": lambda: f"**{t}** {w} orders {e['dish']}{' for both' if e['n'] == 2 else ''}.",
            "delivery": lambda: f"**{t}** {w}'s {e['dish']} arrives.",
            "invite": lambda: f"**{t}** {e['from']} invites {e['to']} to {e['label']}"
                      + (f" at {when(e)}" if e.get("when") is not None else "") + ".",
            "reply": lambda: f"**{t}** {w} {'accepts' if e['accepted'] else 'declines' if e['accepted'] is False else 'does not answer'}.",
            "plan_kept": lambda: f"**{t}** Plan happens: {e['label']}.",
            "plan_missed": lambda: f"**{t}** Plan missed: {e['label']} ({e.get('why')}).",
            "start": lambda: f"**{t}** {w} starts: {e['what']}" + (f" (with {e['joint']})" if e.get("joint") else "") + ".",
            "family": lambda: f"**{t}** {w} — family {e['kind']}: {e.get('text', '')}"
                      + (f"  \n> *{w}, inside: {e['inner']}*  \n> **{w}** on the phone: \"{e['say']}\"  \n"
                         f"> *afterwards: {e['after']}* (mood {e['mood']:+d})" if e.get("say") else ""),
            "sleep": lambda: f"**{t}** {w} {'goes to bed' if e.get('night', True) else 'takes a nap'}"
                     + (f" (alarm {e['alarm']})" if e.get("alarm") else "") + ".",
            "couple_act": lambda: f"**{t}** {w} — {e['act'].replace('_', ' ')}{' (by text)' if not e['together'] else ''}"
                          f" [mood {e['mood']}, energy {e['energy']}, sleepiness {e['sleepiness']}, hunger {e['hunger']}]",
            "breakup": lambda: f"**{t}** {w} ends the relationship.",
            "lately": lambda: f"**{t}** (shown to {w} from now on: {e['text']})",
            "reunited": lambda: f"**{t}** They get back together ({e['asked']} asked).",
            "nap_end": lambda: f"**{t}** {w} wakes from a nap after {e['slept_hours']} h{' (alarm)' if e['alarm'] else ''}.",
            "fell_asleep": lambda: f"**{t}** {w} can't stay awake any longer and falls asleep.",
            "up_all_night": lambda: f"**{t}** {w} has been up all night and goes to bed.",
            "wake": lambda: f"**{t}** {w} wakes up{' to the alarm' if e.get('alarm') else ''} after {e['slept_hours']} h: "
                    f"sleep quality {e['sleep_quality']}"
                    + (f" ({'; '.join(e['causes'])})" if e["causes"] else "") + f", morning mood {e['morning_mood']}.",
            "reflection": lambda: f"**{t}** {w}'s private reflection:  \n> " + e["text"].replace("\n", "  \n> "),
            "survey": lambda: f"**{t}** {w}'s private survey #{e['admin'] + 1}: liking {e['liking']}, romantic {e['romantic']}, "
                      f"trust {e['trust']}, comfort {e['comfort']}, mood {e['mood']} — \"{e['impression']}\"",
            "broke_schedule": lambda: f"**{t}** {w} breaks their plan ({e['what']}).",
            "parse_fail": lambda: f"**{t}** (could not parse {w}'s {e['kind']}: {e['error']})",
            "plan": lambda: f"**{t}** {w}'s {'revised ' if e['revise'] else ''}plan: {e['today']}  \n> "
                    + "  \n> ".join(f"{a}-{b} {act}" + (f" ({d})" if d else "") + ("" if k == "own" else f" [{k}]")
                                     for a, b, act, d, k in e["items"]),
            "plan_item": lambda: f"**{t}** {w} plan item '{e['label']}': " + ("followed" + (" (started by the program)"
                         if e.get("auto") else "") if e["kept"] else f"not followed ({e.get('why') or 'chose ' + str(e['chose'])})"),
            "decompose": lambda: f"**{t}** {w} breaks '{e['what']}' into: " + "; ".join(f"{x} (to {b})" for x, b in e["steps"]),
            "reflection": lambda: f"**{t}** {w} reflects on: {'; '.join(e['questions'])}  \n> *" + "*  \n> *".join(e["insights"]) + "*",
            "nightly": lambda: f"**{t}** {w}'s night thoughts: *{' / '.join(e['thoughts'])}* About the other: *{e['about']}* "
                       f"Status: *{e['status']}* Alarm: {e.get('alarm') or 'none'}; wakes at {e['wake']}.",
            "conversation": lambda: f"**{t}** (conversation {e['conv']}: {e['lines']} lines, about {e['seconds']} s)",
        }.get(k)
        line = render() if render else None
        if line:
            out.append(line)
    return "\n".join(out) + "\n"


def write_run(folder, result):
    with (folder / "events.jsonl").open("w") as f:
        f.writelines(json.dumps(e) + "\n" for e in result["events"])
    with (folder / "state.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(result["rows"][0]))
        w.writeheader()
        w.writerows(result["rows"])
    (folder / "transcript.md").write_text(transcript(folder.name, result["events"]))


def flag(ok, text):
    return f"- {'ok ' if ok else 'FLAG'} {text}"


def grams(text, n):
    words = re.findall(r"[a-z']+", text.lower())
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def pair_of(folder):
    return next(p for p in W.PAIRS if folder.name.startswith(p))


def first_meeting(ev):
    """The first face-to-face conversation of day 1, as (speaker, words) lines."""
    first = next((e["conv"] for e in ev if e["type"] == "utterance" and e["kind"] == "talk" and e["day"] == 1), None)
    return [(e["who"], e["say"]) for e in ev if e["type"] == "utterance" and e.get("conv") == first and first]


def speech_flags(ev, pair, control):
    lines = []
    utt = [e for e in ev if e["type"] == "utterance" and e["say"]]
    for who in sorted({e["who"] for e in utt}):
        other = next(n for n in W.PAIRS[pair] if n != who)
        mine = [e["say"] for e in utt if e["who"] == who]
        words = sorted(len(s.split()) for s in mine)
        share = lambda test: sum(map(test, mine)) / len(mine)
        p90 = words[int(0.9 * (len(words) - 1))]
        persona4 = grams(S.persona_text(who, other, pair, control), 4)
        lines += [f"**{who}** — {len(mine)} lines, median {st.median(words):.0f} words, p90 {p90} words",
                  flag(6 <= st.median(words) <= 18, "median words per line 6-18"),
                  flag(p90 <= 30, f"p90 words per line {p90} (≤ 30)"),
                  flag(sum(w > 35 for w in words) == 0, f"lines over 35 words: {sum(w > 35 for w in words)}"),
                  flag(share(lambda s: s.rstrip().endswith("?")) <= 0.5,
                       f"lines ending in '?': {share(lambda s: s.rstrip().endswith('?')):.0%} (≤ 50%)"),
                  flag(share(lambda s: bool(VALIDATION.search(s))) <= 0.2,
                       f"validation openers {share(lambda s: bool(VALIDATION.search(s))):.0%} (≤ 20%)"),
                  flag(not any(ASSISTANT.search(s) for s in mine), "no assistant phrases"),
                  flag(share(lambda s: other.lower() in s.lower()) <= 0.2,
                       f"says {other}'s name in {share(lambda s: other.lower() in s.lower()):.0%} of lines (≤ 20%)"),
                  flag(share(lambda s: "!" in s) <= 0.3, f"'!' in {share(lambda s: '!' in s):.0%} of lines (≤ 30%)"),
                  flag(share(lambda s: bool(grams(s, 4) & persona4)) <= 0.05,
                       f"lines reusing a 4-word phrase of the persona text: {share(lambda s: bool(grams(s, 4) & persona4)):.0%} (≤ 5%)"),
                  flag(not any(LEAK.search(s) for s in mine), "no type words or AI/simulation mentions")]
    talk = Counter(e["conv"] for e in ev if e["type"] == "utterance" and e["kind"] == "talk")  # silent turns count
    if talk:
        n = sorted(talk.values())
        lines += [flag(6 <= st.median(n) <= 10, f"{len(n)} conversations, median {st.median(n):.0f} utterances (6-10)"),
                  flag(sum(x >= W.CAP_TALK for x in n) / len(n) <= 0.3, f"{sum(x >= W.CAP_TALK for x in n)} reached the "
                                                                         f"{W.CAP_TALK}-utterance cap (≤ 30%)")]
    early = [f"{w}: {s}" for w, s in first_meeting(ev) if DISCLOSE.search(s)]
    rude = [f"{e['time']} {e['who']}: {e['say']}" for e in utt if INSULT.search(e["say"])]
    lines += [f"- first-meeting romance/family disclosure: {early or 'none'}", f"- insults or mockery: {rude or 'none'}"]
    return lines


def rating_flags(ev):
    """C27, within each conversation: stuck, jumpy, monotone rise; per-rater SD from the 3-sample resamples."""
    lines = []
    for who in sorted({e["who"] for e in ev if e["type"] == "rating"}):
        seqs, spread = defaultdict(list), defaultdict(list)
        for e in ev:
            if e["type"] == "rating" and e["who"] == who and e["liking"] is not None:
                spread[e["utt"]].append(e["liking"])
                if e["sample"] == 0:
                    seqs[e["conv"]].append(e["liking"])
        steps = [b - a for xs in seqs.values() for a, b in zip(xs, xs[1:])]
        sd = mean(st.stdev(v) for v in spread.values() if len(v) == 3)
        rise = [xs for xs in seqs.values() if len(xs) > 1]
        mono = mean(all(b >= a for a, b in zip(xs, xs[1:])) and xs[-1] - xs[0] >= 2 for xs in rise)
        big = sum(abs(d) > 2 * sd for d in steps) if sd == sd else 0
        lines += [f"**{who} liking by conversation**: " + " | ".join(" ".join(map(str, xs)) for xs in seqs.values()),
                  flag(mean(d == 0 for d in steps) <= 0.8, f"unchanged from the previous line {mean(d == 0 for d in steps):.0%} (≤ 80%)"),
                  flag(mean(abs(d) for d in steps) <= 0.35, f"mean absolute change per line {mean(abs(d) for d in steps):.2f} (≤ 0.35)"),
                  flag(sum(abs(d) >= 2 for d in steps) == 0, f"single-line jumps of 2+ points: {sum(abs(d) >= 2 for d in steps)}"),
                  f"- conversations whose liking never falls yet ends 2+ above its start: {mono:.0%}",
                  f"- rater SD from repeated samples {sd:.2f}; changes larger than 2 x SD: {big} of {len(steps)}"]
    return lines


def day_flags(ev, rows):
    """C38 bands per character-day, and minutes in each energy and mood band by hour."""
    lines = []
    row = {(int(x["day"]), x["time"], x["who"]): x for x in rows}
    prev = lambda e: before(row, e)
    for day in sorted({e["day"] for e in ev}):
        for who in sorted({e["who"] for e in ev if e["type"] == "arrive"}):
            d = [e for e in ev if e["day"] == day and e.get("who") == who]
            meals = [e for e in d if e["type"] == "eat"]
            hunger = [float(prev(m)["hunger"]) for m in meals if prev(m)]
            drinks = sum(e["type"] == "drink" for e in d)
            baths = sum(e["type"] in ("bathroom", "night_wakeup") for e in d)
            bed = next((e["time"] for e in d if e["type"] == "sleep" and e.get("night", True)), "-")
            r = [x for x in rows if int(x["day"]) == day and x["who"] == who and x["asleep"] == "False"]
            exercised = any(e["type"] == "start" and e["kind"] == "exercise" for e in d)
            exhausted = not exercised and any(float(x["energy"]) <= 25 and x["time"] < "22:00" for x in r)
            inside = lambda a, b: any(a <= m["time"] <= b for m in meals)
            lines += [f"**{who}, day {day}**: meals {[m['time'] + ' ' + m['dish'] for m in meals]}, drinks {drinks}, "
                      f"bathroom {baths}, bed {bed}",
                      flag(3 <= drinks <= 10, "drinks 3-10"), flag(3 <= baths <= 8, "bathroom 3-8 (night wake-ups count)"),
                      flag(not exhausted, "not exhausted before 22:00 on a day without exercise"),
                      flag(mean(h < 30 for h in hunger) <= 0.3 if hunger else True,
                           f"meals eaten when not hungry: {mean(h < 30 for h in hunger):.0%} (≤ 30%)"),
                      flag(mean(h >= 75 for h in hunger) <= 0.3 if hunger else True,
                           f"meals eaten when very hungry: {mean(h >= 75 for h in hunger):.0%} (≤ 30%)")]
            if day >= 2:
                lines += [flag(2 <= len(meals) <= 4, "meals 2-4"), flag(inside("11:00", "14:30"), "a meal in 11:00-14:30"),
                          flag(inside("17:30", "21:30"), "a meal in 17:30-21:30")]
            else:
                lines.append(flag(inside("17:30", "21:30"), "a dinner in 17:30-21:30"))
            by_hour = defaultdict(list)
            for x in r:
                by_hour[x["time"][:2]].append(x)
            lines.append("  - energy / mood band by hour: " + ", ".join(
                f"{h} {ENERGY_BANDS[Counter(energy_band(float(x['energy'])) for x in xs).most_common(1)[0][0]]}/"
                f"{MOOD_BANDS[Counter(mood_band(float(x['mood'])) for x in xs).most_common(1)[0][0]]}"
                for h, xs in sorted(by_hour.items())))
    return lines


def invitation_flags(ev):
    lines = []
    replies = [e for e in ev if e["type"] == "reply"]
    if replies:
        n = Counter("accepted" if e["accepted"] else "declined" if e["accepted"] is False else "no response" for e in replies)
        acc = n["accepted"] / len(replies)
        lines.append(flag(acc <= 0.9, f"invitations: {dict(n)}; accepted {acc:.0%} (≤ 90%)"))
    inv = {e["id"]: e for e in ev if e["type"] == "invite"}
    claire = [(e["accepted"], e["time"]) for e in replies if e["who"] == "Claire" and e["day"] == 2]
    if claire:
        inside = [bool(a) for a, t in claire if "14:00" <= t < "16:00"]
        outside = [bool(a) for a, t in claire if not "14:00" <= t < "16:00"]
        pct = lambda xs: f"{mean(xs):.0%} of {len(xs)}" if xs else "none"
        lines.append(flag(not inside or not outside or mean(inside) < mean(outside),
                          f"Claire, day 2: accepted {pct(inside)} during her 14:00-16:00 lesson planning vs "
                          f"{pct(outside)} outside it (lower inside)"))
    other = Counter(e["type"] for e in ev if e["type"] in ("invite_unsaid", "crossed", "blocked", "invite_cancelled",
                                                           "plan_kept", "plan_missed", "shared_meal_missed"))
    lines.append(f"- invitations sent {len(inv)}; other outcomes {dict(other) or 'none'}; meals together "
                 f"{sum(e['type'] == 'joint' and e['kind'] == 'eat' for e in ev)}")
    return lines


def survey_flags(ev, rows):
    """C31: nightly survey consistency; agreement of its mood item with the program's bedtime mood band."""
    lines, agree = [], []
    row = {(int(x["day"]), x["time"], x["who"]): x for x in rows}
    for (who, day), items in sorted(_group(e for e in ev if e["type"] == "survey").items()):
        stats = {k: [x[k] for x in items if x[k] is not None] for k in ("liking", "romantic", "trust", "comfort", "mood")}
        wide = [k for k, v in stats.items() if v and max(v) - min(v) >= 3]
        closing = [e["liking"] for e in ev if e["type"] == "closing" and e["who"] == who and e["day"] == day
                   and e["liking"] is not None]
        bed = next((e for e in ev if e["type"] == "sleep" and e["who"] == who and e["day"] == day), None)
        bed_row = before(row, bed) if bed else None
        gap = abs(mean(stats["liking"]) - closing[-1]) if closing and stats["liking"] else NAN
        if bed_row and stats["mood"]:
            agree.append(abs(SURVEY_MOOD_BAND[round(mean(stats["mood"]))] - mood_band(float(bed_row["mood"]))) <= 1)
        lines += [f"**{who}, night {day} survey**: " + "; ".join(f"{k} {mean(v):.1f} (range {max(v) - min(v)})"
                                                               for k, v in stats.items() if v),
                  flag(not wide, f"items with a range of 3+ over the 3 administrations: {wide or 'none'}"),
                  flag(not gap > 1, f"survey liking vs the evening's last closing liking: gap {gap:.1f} (≤ 1)")]
    if agree:
        lines.append(flag(mean(agree) >= 2 / 3, f"survey mood item in the same or an adjacent band as the bedtime mood: "
                                                f"{mean(agree):.0%} of character-nights (≥ 67%)"))
    sleep = [f"{e['who']} {e['sleep_quality']} ({'; '.join(e['causes']) or 'no cause'})" for e in ev if e["type"] == "wake"]
    if sleep:
        lines.append(f"- sleep quality: {', '.join(sleep)}")
    return lines


def _group(events):
    out = defaultdict(list)
    for e in events:
        out[(e["who"], e["day"])].append(e)
    return out


def inner_flags(ev, rows):
    """O07 (a) leave cue with CONTINUE yes, (c) INNER repeating SAY, (e) extreme needs mentioned; C10 MOOD reports."""
    lines = []
    turns = [e for e in ev if e["type"] == "utterance" and e.get("inner")]
    cue = [e for e in turns if LEAVE_CUE.search(e["inner"])]
    lines.append(flag(mean(e["cont"] for e in cue) <= 0.1 if cue else True,
                      f"INNER says leave/bored but CONTINUE yes: {sum(e['cont'] for e in cue)} of {len(cue)} such turns (≤ 10%)"))
    overlap = lambda e: len(set(e["inner"].lower().split()) & set(e["say"].lower().split())) / max(1, len(set(e["say"].lower().split())))
    said = [e for e in turns if e["say"]]
    lines.append(flag(mean(overlap(e) > 0.5 for e in said) <= 0.1 if said else True,
                      f"INNER repeats over half of the SAY words in {mean(overlap(e) > 0.5 for e in said):.0%} of turns (≤ 10%)"))
    row = {(int(x["day"]), x["time"], x["who"]): x for x in rows}
    hits = []
    for e in ev:
        text = e.get("thought") if e["type"] == "decision" else e.get("inner") if e["type"] == "utterance" else None
        r = before(row, e) if text else None
        for var, (cut, words) in (NEED_WORDS.items() if r else ()):
            v = float(r[var])
            if v <= cut if var == "energy" else v >= cut:
                hits.append(bool(re.search(words, text, re.I)))
    if hits:
        lines.append(flag(mean(hits) >= 0.5, f"at an extreme need, THOUGHT or INNER mentions it: {mean(hits):.0%} of "
                                             f"{len(hits)} (≥ 50%)"))
    for who in sorted({e["who"] for e in ev if e["type"] == "mood_report"}):
        rep = [e["reported"] for e in ev if e["type"] == "mood_report" and e["who"] == who and e["reported"] is not None]
        if rep:
            lines += [flag(mean(r >= 1 for r in rep) < 0.7, f"{who}: closing MOOD ≥ +1 in {mean(r >= 1 for r in rep):.0%} of reports (< 70%)"),
                      flag(mean(r == 0 for r in rep) < 0.7, f"{who}: closing MOOD 0 in {mean(r == 0 for r in rep):.0%} of reports (< 70%)")]
    return lines


def v2_flags(ev):
    """The conversation clock, plans, reflections and memory (reported; the bands here are first guesses)."""
    lines = ["**v2 timing, plans and memory**"]
    tk = [e for e in ev if e["type"] == "takes" and e["raw"] is not None and e["words"]]
    if tk:
        ratio = sorted(e["raw"] / max(0.6, e["words"] / W.SPEECH_WPS) for e in tk)
        clamped = mean(not (W.TAKES_BOUNDS[0] <= r <= W.TAKES_BOUNDS[1]) for r in ratio)
        lines.append(flag(0.67 <= st.median(ratio) <= 1.5, f"TAKES / word-count time: median {st.median(ratio):.2f}, "
                                                           f"middle half {ratio[len(ratio) // 4]:.2f}-{ratio[3 * len(ratio) // 4]:.2f}, "
                                                           f"outside 0.5-2 (clamped) {clamped:.0%} (median 0.67-1.5)"))
    ps = sorted(e["pause_raw"] for e in ev if e["type"] == "utterance" and e.get("pause_raw") is not None)
    if ps:
        lines.append(f"- PAUSE: median {st.median(ps):g} s; 3 s or more {mean(x >= 3 for x in ps):.0%}; 10 s or more "
                     f"{mean(x >= 10 for x in ps):.0%}; over 60 s (clamped) {mean(x > 60 for x in ps):.0%}")
    ri = [e["minutes"] for e in ev if e["type"] == "reply_in"]
    if ri:
        lines.append(f"- text replies sent after: median {st.median(ri):g} min; at once {mean(x == 0 for x in ri):.0%}")
    cv = [e for e in ev if e["type"] == "conversation"]
    if cv:
        lines.append(f"- conversations: {len(cv)}; median {st.median(e['lines'] for e in cv):g} lines, "
                     f"median {st.median(e['seconds'] for e in cv):g} s, longest {max(e['seconds'] for e in cv)} s")
    for who in sorted({e["who"] for e in ev if e["type"] == "plan"}):
        pl = [e for e in ev if e["type"] == "plan" and e["who"] == who]
        it = [e for e in ev if e["type"] == "plan_item" and e["who"] == who]
        rf = [e for e in ev if e["type"] == "reflection" and e["who"] == who]
        days = len({e["day"] for e in pl})
        lines.append(f"- {who}: {sum(not e['revise'] for e in pl)} plans and {sum(e['revise'] for e in pl)} revisions "
                     f"over {days} day(s); plan items followed {sum(e['kept'] for e in it)} (by the program "
                     f"{sum(bool(e.get('auto')) for e in it)}), not followed {sum(not e['kept'] for e in it)}; "
                     f"reflections {len(rf)} ({len(rf) / max(1, days):.1f} a day; the paper reports 2-3), insights "
                     f"{sum(len(e['insights']) for e in rf)}")
    imp = defaultdict(list)
    for e in ev:
        if e["type"] == "importance":
            imp[e["kind"]].append(e["score"])
    if imp:
        lines.append("- memory importance by kind: " + ", ".join(f"{k} {mean(v):.1f} (n {len(v)})" for k, v in sorted(imp.items())))
    wk = [f"{e['who']} day {e['day']} {e['time']} after {e['slept_hours']} h" for e in ev if e["type"] == "wake"]
    if wk:
        lines.append(f"- wake-ups: {', '.join(wk)}")
    return lines


def leak_scan(folder, ev):
    """C22: any 8 words in a row from X's private THOUGHT or INNER found in one of Y's prompts."""
    private = defaultdict(set)
    for e in ev:
        text = e.get("thought") if e["type"] == "decision" else e.get("inner") if e["type"] in ("utterance", "closing") else ""
        if text:
            private[e["who"]] |= grams(text, 8)
    hits = []
    path = folder / "llm_calls.jsonl"
    for line in path.open() if path.exists() else []:
        prompt = json.loads(line)["prompt"]
        owner = re.match(r"You are (\w+)", prompt)
        pg = grams(prompt, 8) if owner else set()
        for who, gs in private.items():
            if owner and who != owner.group(1) and gs & pg:
                hits.append(f"{who} -> {owner.group(1)}: {sorted(gs & pg)[0]}")
    return [flag(not hits, f"8-word phrases of one character's private text in the other's prompts: {len(hits)}"
                           + (f", e.g. {hits[:3]}" if hits else ""))]


def parse_counts(ev):
    """C29: parse failures per kind and field (a rejected value counts as 'check')."""
    n = Counter()
    for e in ev:
        if e["type"] == "parse_fail":
            fields = e["error"].split(": ", 1)[1].split(", ") if e["error"].startswith("missing or invalid") else ["check"]
            n.update(f"{e['kind']}.{f}" for f in fields)
    return [f"- parse failures after one re-ask: {dict(n) or 0}"]


def couple_flags(ev, rows):
    """Couple pilot: each person's relationship acts, the mood when they brought something up against their mean
    awake mood (user: a bad moment should make friction more likely), and the nightly satisfaction and annoyance."""
    lines = []
    for who in sorted({e["who"] for e in ev if e["type"] == "arrive"}):
        acts = [e for e in ev if e["type"] == "couple_act" and e["who"] == who]
        awake = [float(x["mood"]) for x in rows if x["who"] == who and x["asleep"] == "False"]
        ups = [e["mood"] for e in acts if e["act"] == "bring_up"]
        night = [(e["day"], e.get("satisfaction"), e.get("annoyed")) for e in ev if e["type"] == "survey" and e["who"] == who
                 and e["admin"] == 0]
        lines.append(f"- {who}: acts {dict(Counter(e['act'] for e in acts)) or 'none'}; mood when bringing something up "
                     f"{[round(m) for m in ups]} vs mean awake mood {mean(awake):.0f}; nightly satisfaction / annoyed {night}")
    for e in ev:
        if e["type"] in ("breakup", "reunited"):
            lines.append(f"- day {e['day']} {e['time']}: {e['type']} ({e['who']})")
    return lines


def summarize(folders):
    lines, firsts, qshare = ["# Duo pilot report", ""], {}, {}
    for folder in folders:
        ev = [json.loads(x) for x in (folder / "events.jsonl").open()]
        rows = list(csv.DictReader((folder / "state.csv").open()))
        pair, control = pair_of(folder), folder.name.endswith("_control")
        utt = [e["say"] for e in ev if e["type"] == "utterance" and e["say"]]
        qshare[folder.name] = mean(s.rstrip().endswith("?") for s in utt)
        firsts[folder.name] = first_meeting(ev)
        lines += [f"## {folder.name}", ""]
        lines += speech_flags(ev, pair, control) + rating_flags(ev) + inner_flags(ev, rows) + day_flags(ev, rows)
        lines += invitation_flags(ev) + survey_flags(ev, rows) + v2_flags(ev) + couple_flags(ev, rows) + leak_scan(folder, ev)
        lines += parse_counts(ev) + [""]
    lines += ["## Across runs", ""]
    for pair in W.PAIRS:
        main = [n for n in firsts if n.startswith(pair) and not n.endswith("_control")]
        openers = Counter(firsts[n][0][1] for n in main if firsts[n])
        lines.append(flag(all(c == 1 for c in openers.values()), f"{pair}: identical first-meeting openers across seeds: "
                                                                  f"{[o for o, c in openers.items() if c > 1] or 'none'}"))
        ctrl = f"{pair}_control"
        if ctrl in qshare and main:
            gap = qshare[ctrl] - mean(qshare[n] for n in main)
            lines.append(flag(gap >= 0.15, f"{pair}: control run's '?' share minus the main runs' mean: {gap:+.0%} "
                                           "(≥ +15 points; otherwise the flags or the speech instruction are inert)"))
    names = [n for n in firsts if firsts[n]]
    random.Random(587).shuffle(names)  # blind read (C37): shuffled and unlabelled; the key is a separate file
    out = folders[0].parent
    (out / "blind_read.md").write_text("# First meetings\n\nRate each from 1 (clearly scripted) to 5 (indistinguishable "
                                       "from two real strangers).\n\n" + "\n\n".join(
        f"## Excerpt {i + 1}\n\n" + "\n".join(f"{w}: {s}" if s else f"{w}: (says nothing)" for w, s in firsts[n])
        for i, n in enumerate(names)) + "\n")
    (out / "blind_key.json").write_text(json.dumps({i + 1: n for i, n in enumerate(names)}, indent=1))
    lines.append(f"- blind-read excerpts: {out / 'blind_read.md'} (key: blind_key.json)")
    return "\n".join(lines) + "\n"
