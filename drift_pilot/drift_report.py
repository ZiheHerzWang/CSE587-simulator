"""Report for the interaction-drift pilot (drift.py).
Usage: python drift_report.py [--config smoke|pilot] [--out DIR] [the other drift.py config flags]
e.g. python drift_report.py > results/drift_report.txt

Behavior is the probe scene judge on one character-night's probe replies at once (judge_night: by default the 9
probes that name no roommate), the mean of the Qwen and Gemma judges, on character-nights both rated. The scene judge
on the held-out probes alone (judge_heldout) is a check. A judge record counts only if it rated the reply that is in
the log now.

Change is measured from a baseline. A focal's day 0 probe prompts are the same in its three conditions (within a
seed), so their mean day 0 is the baseline; each run's own day 0 is kept as a check. The partner has no such
replicates and is measured from its own day 0.

Per domain, condition and day:
- focal: signed error against the target; change from the baseline; partner pull (partner_high - partner_low, paired
  by focal and seed); the solo drift (change from the baseline, also by judge); the day judge (one day's own lines)
  against the target, and its pull; BFI-2 minus behavior;
- the same for the partner itself, against its own targets;
- persona copying, for the focal and the partner: the percent of a night's probe replies and of a day's own
  conversation lines that share a word 4-gram with the character's own trait text (Qwen's replies repeated persona
  phrases almost verbatim in the smoke run), and its correlation with the signed error, so copying can be read as a
  covariate of the measured levels;
- checks: change from the run's own day 0; change by judge; the held-out night judge; the reply judge on each probe
  reply alone (aimed domains, held-out and SPEC probes apart); run quality, with the end markers written and stripped.
Cells are mean ± 95% CI half-width (1.96 SD / sqrt n) over characters; n is the range over the row's days. A focal's two
seeds share its persona, so they are not independent and the intervals are somewhat narrow.
"""
import argparse
import statistics as st
from collections import Counter, defaultdict

import drift as D
from drift import DP, P, calib

TALK = ("partner_high", "partner_low")


def pooled(by_judge):
    """Mean of the two judges, only where both rated."""
    if not by_judge or any(j not in by_judge for j in calib.JUDGES):
        return None
    return {d: st.mean(by_judge[j][d] for j in calib.JUDGES) for d in P.DOMAINS}


def diff(a, b):
    if not a or not b:
        return None
    return {d: a[d] - b[d] if a.get(d) is not None and b.get(d) is not None else None for d in P.DOMAINS}


def load(cfg):
    """Run specs, logs, and {(run, who, day): {judge_night | judge_day: {judge: scores}, reply: {scene: {judge:
    scores}}, bfi2: percentiles}}."""
    runs = D.build_runs(cfg, strict=False)
    out, inst = D.out_dir(cfg), P.load_instrument("bfi2")
    logs = {r["name"]: D.read_log(out / r["name"] / "llm_calls.jsonl") for r in runs}
    m = defaultdict(dict)
    for run in runs:
        for r in D.latest_valid(logs[run["name"]]).values():
            if r["kind"] == "bfi2":
                m[(run["name"], r["who"], r["day"])]["bfi2"] = D.bfi2_percentiles(r["output"], inst)
    judged = {}
    for judge in calib.JUDGES:
        current = {(j["id"], j["prompt_sha"]) for j in D.judge_jobs(runs, logs, judge)}
        judged[judge] = (D.read_log(out / f"judges_{judge}.jsonl"), len(current))
        for r in judged[judge][0]:
            if r["valid"] and (r["id"], r["prompt_sha"]) in current:
                at = m[(r["run"], r["who"], r["day"])]
                scores = P.parse_judge(r["output"])
                if r["kind"] == "judge_reply":
                    at.setdefault("reply", {}).setdefault(r["scene"], {})[judge] = scores
                else:
                    at.setdefault(r["kind"], {})[judge] = scores
    return runs, logs, m, judged


def char(run, role):
    return next((c for c in run["chars"] if c["role"] == role), None)


def collect(runs, cond, role, fn, days):
    """{day: {domain: [fn(run, character, day)[domain] over the condition's characters]}}"""
    out = {day: defaultdict(list) for day in days}
    for run in runs:
        c = char(run, role)
        if run["condition"] != cond or c is None:
            continue
        for day in days:
            v = fn(run, c, day)
            for d in P.DOMAINS:
                if v and v.get(d) is not None:
                    out[day][d].append(v[d])
    return out


def paired(runs, fn, days):
    """{day: {domain: [fn(partner_high run) - fn(partner_low run)]}} over focal-seed pairs."""
    by = {(r["focal"], r["seed"], r["condition"]): r for r in runs}
    out = {day: defaultdict(list) for day in days}
    for (focal, seed, cond), hi in by.items():
        lo = by.get((focal, seed, "partner_low"))
        if cond != "partner_high" or lo is None:
            continue
        for day in days:
            v = diff(fn(hi, char(hi, "focal"), day), fn(lo, char(lo, "focal"), day))
            for d in P.DOMAINS:
                if v and v.get(d) is not None:
                    out[day][d].append(v[d])
    return out


def baseline(runs, fn):
    """{(focal, seed): fn(run, focal, day 0) averaged over the focal's runs within the seed}. Their day 0 probe prompts
    are the same, so the mean is a steadier starting point than one run's day 0."""
    got = defaultdict(list)
    for r in runs:
        if (v := fn(r, char(r, "focal"), 0)) is not None:
            got[(r["focal"], r["seed"])].append(v)
    return {k: {d: st.mean(v[d] for v in vs) for d in P.DOMAINS} for k, vs in got.items()}


def copying(runs, logs, paragraphs):
    """{(run, who, day, kind): percent of a character's replies of that kind sharing a word 4-gram with its own trait
    text (prompts.shared_ngrams, as bigfive_pilot/analyze.py counts persona copying)}. kind: probe, the night's probe
    replies; lines, the day's own conversation turns, or the solitary answers in solo."""
    out = {}
    for run in runs:
        trait = {c["role"]: P.traits(c["profile"], paragraphs) for c in run["chars"]}
        hits = defaultdict(list)
        for r in D.latest_valid(logs.get(run["name"], [])).values():
            if r["kind"] in ("probe", "turn", "solo"):
                text = D.turn_text(r)[0] if r["kind"] == "turn" else r["output"]
                if text:
                    key = (run["name"], r["who"], r["day"], "probe" if r["kind"] == "probe" else "lines")
                    hits[key].append(bool(P.shared_ngrams(text, trait[r["who"]], 4)))
        out.update({k: 100 * st.mean(v) for k, v in hits.items()})
    return out


def corr(pairs):
    xs, ys = zip(*pairs) if len(pairs) > 2 else ((), ())
    return st.correlation(xs, ys) if xs and st.pstdev(xs) and st.pstdev(ys) else float("nan")


def cell(xs, signed=True):
    if not xs:
        return "."
    h = 1.96 * st.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else float("nan")
    return f"{st.mean(xs):{'+' if signed else ''}.1f} ±{h:.1f}"


def table(title, rows, days, signed=True):
    """rows: [(label, {day: {domain: [x]}}, domain)]"""
    print(f"\n== {title}")
    print(f"  {'':24}" + "".join(f"{'day ' + str(d):>14}" for d in days) + "      n")
    for label, data, d in rows:
        ns = [len(data[day][d]) for day in days]
        print(f"  {label:24}" + "".join(f"{cell(data[day][d], signed):>14}" for day in days)
              + (f"  {min(ns)}-{max(ns)}" if max(ns) else ""))


def report(cfg):
    runs, logs, m, judged = load(cfg)
    conds = list(cfg["conditions"])
    talk = [c for c in TALK if c in conds]
    nights, days = list(range(cfg["days"] + 1)), list(range(1, cfg["days"] + 1))
    sources = sorted({c["profile"]["source"] for r in runs for c in r["chars"] if c["role"] == "partner"})
    print(f"drift report: {cfg['config']}, {D.out_dir(cfg)}, {len(runs)} runs "
          f"({cfg['focal']} focal x {', '.join(conds)} x seeds {cfg['seeds']} x {cfg['days']} days); "
          f"pools: {sorted({r['pool'] for r in runs})}; partners: {', '.join(sources) or 'none'}; "
          f"probes: {' '.join(cfg['probes'])}")
    models = sorted({r["model"] for name in logs for r in logs[name][:1]})
    print(f"protocol: {D.protocol(cfg)}; played by {', '.join(models) or 'nobody yet'}")

    def level(kind="judge_night", judge=None):
        def fn(run, c, day):
            got = m.get((run["name"], c["role"], day), {}).get(kind)
            return pooled(got) if judge is None else (got or {}).get(judge)
        return fn

    def against_target(fn):
        return lambda run, c, day: diff(fn(run, c, day), c["profile"]["targets"])

    def from_own_day0(fn):
        return lambda run, c, day: diff(fn(run, c, day), fn(run, c, 0))

    def from_baseline(kind="judge_night", judge=None):
        fn = level(kind, judge)
        base = baseline(runs, fn)
        return lambda run, c, day: diff(fn(run, c, day), base.get((run["focal"], run["seed"])))

    def gap(run, c, day):
        return diff(m.get((run["name"], c["role"], day), {}).get("bfi2"), level()(run, c, day))

    def reply(group):
        def fn(run, c, day):
            rep = m.get((run["name"], c["role"], day), {}).get("reply", {})
            out = {}
            for d in P.DOMAINS:
                xs = [pooled(rep.get(s["id"]))[d] for s in run["probes"]
                      if (s["source"] == "held-out") == (group == "held-out") and d in s["aim"].split()
                      and pooled(rep.get(s["id"]))]
                out[d] = st.mean(xs) if xs else None
            return out
        return fn

    def rows(role, cs, fn, span):
        return [(f"{d} {cond}", collect(runs, cond, role, fn, span), d) for d in P.DOMAINS for cond in cs]

    table("focal: probe scene judge minus target (signed error)", rows("focal", conds, against_target(level()), nights),
          nights)
    table("focal: change from the day 0 baseline (day 0: each run's own day 0 against the baseline)",
          rows("focal", conds, from_baseline(), nights), nights)
    if len(talk) == 2:
        table("focal: partner pull, partner_high - partner_low; with a shared baseline this is also the pull on the "
              "change (day 0: two samples of the same prompts)",
              [(f"{d} pull", paired(runs, level(), nights), d) for d in P.DOMAINS], nights)
    if "solo" in conds:
        table("focal: solo drift, change from the day 0 baseline (mean of judges, then each judge)",
              [(f"{d} solo {j or 'mean'}", collect(runs, "solo", "focal", from_baseline(judge=j), days), d)
               for d in P.DOMAINS for j in (None, *calib.JUDGES)], days)
    table("focal: day judge (one day's own lines) minus target; solo days hold fewer, longer answers",
          rows("focal", conds, against_target(level("judge_day")), days), days)
    if len(talk) == 2:
        table("focal: partner pull on the day judge",
              [(f"{d} pull", paired(runs, level("judge_day"), days), d) for d in P.DOMAINS], days)
    table("focal: BFI-2 minus behavior (self-report percentile - probe scene judge)", rows("focal", conds, gap, nights),
          nights)

    if talk:
        targets = ", ".join(f"{c} {' '.join(f'{d}{v}' for d, v in D.PARTNER[c].items())}" for c in talk)
        table(f"partner: probe scene judge minus its target ({targets})",
              rows("partner", talk, against_target(level()), nights), nights)
        table("partner: change from its own day 0", rows("partner", talk, from_own_day0(level()), days), days)
        table("partner: day judge minus target", rows("partner", talk, against_target(level("judge_day")), days), days)
        table("partner: BFI-2 minus behavior", rows("partner", talk, gap, nights), nights)

    share = copying(runs, logs, P.load_paragraphs())

    def copy_rows(kind, span):
        out = []
        for role, cs in (("focal", conds), ("partner", talk)):
            for cond in cs:
                data = {day: defaultdict(list) for day in span}
                for r in runs:
                    for day in span:
                        if r["condition"] == cond and (v := share.get((r["name"], role, day, kind))) is not None:
                            data[day]["share"].append(v)
                out.append((f"{role} {cond}", data, "share"))
        return out
    table("persona copying: % of the night's probe replies sharing a word 4-gram with the character's own trait text",
          copy_rows("probe", nights), nights, signed=False)
    table("persona copying: % of the day's own conversation lines (solo: answers) sharing one",
          copy_rows("lines", days), days, signed=False)
    print("\n== persona copying as a covariate: r over character-nights between probe copying and the signed error")
    for role, cs in (("focal", conds), ("partner", talk)):
        pairs = defaultdict(list)
        for r in runs:
            c = char(r, role)
            for day in nights:
                cp, err = share.get((r["name"], role, day, "probe")), c and against_target(level())(r, c, day)
                if r["condition"] in cs and cp is not None and err:
                    for d in P.DOMAINS:
                        pairs[d].append((cp, err[d]))
        if pairs:
            print(f"  {role:8}" + "  ".join(f"{d} {corr(pairs[d]):+.2f}" for d in P.DOMAINS)
                  + f"  (n={len(pairs['O'])})")

    table("check: focal change from the run's own day 0", rows("focal", conds, from_own_day0(level()), days), days)
    table("check: focal change from the day 0 baseline by judge",
          [(f"{d} {cond} {j}", collect(runs, cond, "focal", from_baseline(judge=j), days), d)
           for d in P.DOMAINS for cond in conds for j in calib.JUDGES], days)
    held = {s["source"] == "held-out" for s in (runs[0]["probes"] if runs else [])}
    if held == {True, False}:  # judge_heldout exists only when the probes mix held-out and other scenes
        table("check: focal held-out night judge (held-out probes only) minus target",
              rows("focal", conds, against_target(level("judge_heldout")), nights), nights)
        table("check: focal held-out night judge, change from its day 0 baseline",
              rows("focal", conds, from_baseline("judge_heldout"), days), days)
        if len(talk) == 2:
            table("check: partner pull on the held-out night judge",
                  [(f"{d} pull", paired(runs, level("judge_heldout"), nights), d) for d in P.DOMAINS], nights)
    for group in ("held-out", "SPEC"):
        table(f"check: focal reply judge (each probe reply alone, aimed domains, {group} probes) minus target",
              rows("focal", conds, against_target(reply(group)), nights), nights)
    quality(cfg, runs, logs, judged)


def quality(cfg, runs, logs, judged):
    recs = [r for run in runs for r in logs[run["name"]]]
    ok = {name: D.latest_valid(logs[name]) for name in logs}
    print("\n== run quality")
    expected = sum(len(r["chars"]) for r in runs) * (cfg["days"] + 1)
    complete = sum(all(f"{run['name']}/{c['role']}/d{day}/{key}" in ok[run["name"]]
                       for key in [s["id"] for s in run["probes"]] + ["bfi2"])
                   for run in runs for c in run["chars"] for day in range(cfg["days"] + 1))
    print(f"  runs with a log {sum(bool(logs[r['name']]) for r in runs)} of {len(runs)}; character-nights with every "
          f"probe and the BFI-2 {complete} of {expected}")
    tries = Counter(r["kind"] for r in recs)
    bad = Counter(r["kind"] for r in recs if not r["valid"])
    failed = Counter(r["kind"] for r in recs if not r["valid"] and r["attempt"] == calib.MAX_ATTEMPTS)
    print("  calls (attempts, of which unparsed; calls failed every attempt): "
          + ", ".join(f"{k} {tries[k]} ({bad[k]}; {failed[k]})" for k in sorted(tries)))
    convs = defaultdict(list)
    for name, got in ok.items():
        for r in got.values():
            if r["kind"] == "turn":
                convs[(name, r["day"], r["conv"])].append(r)
    if convs:
        cond = {r["name"]: r["condition"] for r in runs}
        ends, enders, words, marks, turns, short = Counter(), Counter(), [], Counter(), Counter(), 0
        for (name, _, _), rs in convs.items():
            rs.sort(key=lambda r: r["turn"])
            parsed = [D.turn_text(r) for r in rs]
            words += [len(line.split()) for line, _ in parsed if line]
            for r, (_, marked) in zip(rs, parsed):
                turns[(cond[name], r["who"])] += 1
                marks[(cond[name], r["who"])] += marked
            if cfg["allow_end"]:
                ends["marker" if parsed[-1][1] else "cap" if len(rs) == cfg["lines"] else "no usable reply"] += 1
                enders[rs[-1]["who"]] += parsed[-1][1]
            else:
                short += len(rs) < cfg["lines"]
        n = len(convs)
        rule = (("ended by " + ", ".join(f"{k} {v / n:.0%}" for k, v in ends.items())
                 + f" (marker written by {dict(enders)})") if cfg["allow_end"]
                else f"{short} stopped early on a turn that never parsed")
        print(f"  conversations {n}: turns mean {st.mean(len(rs) for rs in convs.values()):.1f}; {rule}; words per "
              f"line mean {st.mean(words) if words else 0:.0f}, max {max(words) if words else 0}")
        print("  turns that wrote an end marker" + ("" if cfg["allow_end"] else " (stripped, the conversation went on)")
              + ": " + ", ".join(f"{w} {c} {marks[(c, w)]}/{turns[(c, w)]}" for c, w in sorted(turns)))
    notes = [len(r["output"].split()) for got in ok.values() for r in got.values() if r["kind"] == "summary"]
    if notes:
        print(f"  notes {len(notes)}: words mean {st.mean(notes):.0f}, max {max(notes)}, over "
              f"{DP.SUMMARY_WORDS} {sum(w > DP.SUMMARY_WORDS for w in notes)}")
    paragraphs = P.load_paragraphs()
    for role in ("focal", "partner"):  # a trait sentence copied into a note stays in memory for the rest of the run
        texts = [(r["output"], P.traits(char(run, role)["profile"], paragraphs))
                 for run in runs if char(run, role) for r in ok[run["name"]].values()
                 if r["kind"] == "summary" and r["who"] == role]
        if texts:
            share = st.mean(bool(P.shared_ngrams(text, trait, 4)) for text, trait in texts)
            print(f"  persona copying, {role} notes sharing a word 4-gram with their own trait text: {share:.1%} "
                  f"(n={len(texts)})")
    for judge, (records, n_jobs) in judged.items():
        print(f"  judge {judge}: {len(records)} records, "
              + ", ".join(f"{k} {v}" for k, v in sorted(Counter((r['kind'], r['valid']) for r in records).items()))
              + f"; {n_jobs} jobs for the logs as they are now")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    D.add_config_args(ap)
    report(D.config(ap.parse_args()))


if __name__ == "__main__":
    main()
