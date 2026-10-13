"""Per-run files (events.jsonl, state.csv, transcript.md) and a short cross-run summary for the duo town runs."""
import csv
import difflib
import json
import re
from collections import Counter, defaultdict



def transcript(name, events, day_name):
    out, day = [f"# {name}", "", "Private thoughts and reactions are in italics; the other person never sees them. "
                "Ratings come from separate private calls and never enter any prompt.", ""], None
    for e in events:
        if e["day"] != day:
            day = e["day"]
            out += ["", f"## {day_name.get(day, f'Day {day}')}", ""]
        t, w, k = e["time"], e.get("who", ""), e["type"]
        render = {
            "arrive": lambda: f"**{t}** {w} arrives.",
            "plan": lambda: (f"**{t}** {w}'s {'plan' if not e['why'] else 'revised plan (' + e['why'] + ')'}: "
                             f"{e['today']}  \n> " + "  \n> ".join(f"{a}-{b} {what} [{place}, {kind}]"
                                                                   for a, b, place, what, kind in e["items"])
                             if e["items"] else f"**{t}** {w}'s plan call failed; the old plan stands."),
            "start": lambda: f"**{t}** {w}: {e['what']} [{e['place']}, until {e['end']}]",
            "change": lambda: f"**{t}** {w} changes course: {e['what']} [{e['place']}, until {e['end']}]",
            "react": lambda: f"**{t}** {w} reacts ({e['react']}): *{e['thought']}*"
                     + (f" · texts {e['message']}" if e["message"] and not e["message"].lower().startswith("none") else ""),
            "utterance": lambda: (f"> *{w}, inside: {e['inner']}*  \n" if e.get("inner") else "")
                         + (f"> **{w}** {'texts' if e.get('kind') == 'text' else 'to ' + e['to']}"
                            + (f" (after {e['pause']:g} s)" if e.get("pause") else "") + f": \"{e['say']}\""
                            if e["say"] else f"> **{w}** says nothing."),
            "message": lambda: f"**{t}** text {w} → {e['to']} arrives: \"{e['text']}\"" + (" (last for now)" if e["final"] else ""),
            "message_family": lambda: f"**{t}** {w} texts {e['to']}: \"{e['text']}\"",
            "closing": lambda: f"**{t}** Afterwards, *{w}: {e['inner']}* (liking {e['liking']}, romantic "
                       f"{e['romantic']}, mood {e['mood']})",
            "family": lambda: f"**{t}** {w} — family {e['kind']}: {e.get('text', '')}"
                      + (f"  \n> **{w}** on the phone: \"{e['say']}\"" if e.get("say") else ""),
            "sleep": lambda: f"**{t}** {w} {'goes to bed' if e['night'] else 'takes a nap'} [{e['place']}]"
                     + (f" (until {e['alarm']})" if e.get("alarm") else "") + ".",
            "nap_end": lambda: f"**{t}** {w} wakes from a nap after {e['slept_hours']} h.",
            "wake": lambda: f"**{t}** {w} wakes up{' to the alarm' if e.get('alarm') else ''} after {e['slept_hours']} h "
                    f"(sleep quality {e['sleep_quality']}, morning mood {e['morning_mood']}).",
            "decompose": lambda: f"**{t}** {w} breaks '{e['what']}' into: " + "; ".join(f"{x} (to {b})" for x, b in e["steps"]),
            "reflection": lambda: f"**{t}** {w} reflects on: {'; '.join(e['questions'])}  \n> *" + "*  \n> *".join(e["insights"]) + "*",
            "nightly": lambda: f"**{t}** {w}'s night thoughts: *{' / '.join(e['thoughts'])}* About the other: *{e['about']}* "
                       f"Status: *{e['status']}* Alarm: {e.get('alarm') or 'none'}; wakes at {e['wake']}.",
            "survey": lambda: f"**{t}** {w}'s private survey #{e['admin'] + 1}: "
                      + ", ".join(f"{x} {e[x]}" for x in ("liking", "romantic", "relation", "satisfaction", "annoyed") if x in e)
                      + f" — \"{e['impression']}\"",
            "parse_fail": lambda: f"**{t}** (could not parse {w}'s {e['kind']}: {e['error']})",
        }.get(k)
        line = render() if render else None
        if line:
            out.append(line)
    return "\n".join(out) + "\n"


def write_run(folder, result, day_name):
    with (folder / "events.jsonl").open("w") as f:
        f.writelines(json.dumps(e) + "\n" for e in result["events"])
    with (folder / "state.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(result["rows"][0]))
        w.writeheader()
        w.writerows(result["rows"])
    (folder / "transcript.md").write_text(transcript(folder.name, result["events"], day_name))


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 2) if xs else None


def measures(ev):
    """The things round 1 got wrong (user, 2026-10-11): repeats, politeness, eating again soon after a meal, and
    who decided what. One row per person."""
    out = {}
    for who in sorted({e["who"] for e in ev if e["type"] == "persona_draw"}):
        mine = [e for e in ev if e.get("who") == who]
        said = [e["say"] for e in mine if e["type"] == "utterance" and e["say"]]
        words = [re.sub(r"[^a-z0-9 ]", " ", s.lower()).split() for s in said]
        repeats = sum(any(difflib.SequenceMatcher(None, w, v).ratio() >= 0.8 for v in words[:i]) for i, w in enumerate(words))
        meals = [e for e in mine if e["type"] == "end" and e["kind"] == "eat"]
        again = sum(1 for a, b in zip(meals, meals[1:]) if a["done"] and b["s"] - a["s"] < 3600)
        reacts = Counter(e["react"] for e in mine if e["type"] == "react")
        composed = [e for e in mine if e["type"] == "compose"]
        out[who] = {"lines": len(said), "repeat_share": round(repeats / len(said), 2) if said else None,
                    "thanks_share": round(sum(bool(re.search(r"\bthank", s, re.I)) for s in said) / len(said), 2) if said else None,
                    "texts": sum(e["type"] == "message" for e in mine),
                    "phone_moments": len(composed),
                    "texted_then": sum(not e["message"].lower().startswith("none") for e in composed), "meals": len(meals), "meal_within_1h_of_meal": again,
                    "react_continue": reacts["continue"], "react_talk": reacts["talk"], "react_change": reacts["change"],
                    "bed": [e["time"] for e in mine if e["type"] == "sleep" and e["night"]],
                    "wake": [e["time"] for e in mine if e["type"] == "wake"],
                    "parse_fail": sum(e["type"] == "parse_fail" for e in mine)}
    return out


def summarize(folders):
    lines = ["# Duo town runs", ""]
    for folder in folders:
        ev = [json.loads(x) for x in (folder / "events.jsonl").read_text().splitlines()]
        convs = [e for e in ev if e["type"] == "conversation"]
        soon = sum(b["s"] - (a["s"] + a["seconds"]) < 600 for a, b in zip(convs, convs[1:]))
        lines += [f"## {folder.name}", "",
                  f"Conversations {len(convs)} (lines {[c['lines'] for c in convs]}; {soon} started within 10 minutes "
                  f"of the previous one ending), face-to-face lines "
                  f"{sum(e['type'] == 'utterance' and e.get('kind') == 'talk' and bool(e['say']) for e in ev)}, "
                  f"texts {sum(e['type'] == 'message' for e in ev)}.", ""]
        for who, m in measures(ev).items():
            lines.append(f"- {who}: " + ", ".join(f"{k} {v}" for k, v in m.items()))
        nights = defaultdict(list)
        for e in ev:
            if e["type"] == "survey":
                nights[(e["who"], e["of"])].append(e)
        lines += ["", "| who | night | " + " | ".join(k for k in ("liking", "romantic", "relation", "satisfaction", "annoyed")) + " |",
                  "|---|---|---|---|---|---|---|"]
        for (who, of), es in sorted(nights.items()):
            lines.append(f"| {who} | {of} | " + " | ".join(str(mean([e.get(k) for e in es]))
                                                       for k in ("liking", "romantic", "relation", "satisfaction", "annoyed")) + " |")
        lines.append("")
    return "\n".join(lines) + "\n"
