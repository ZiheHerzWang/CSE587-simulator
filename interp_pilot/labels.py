"""Label tables (PLAN2 Task 5). Every missing or invalid rating stops; nothing is dropped.

Constructs (PLAN2, user decisions 2026-11-28):
- t_d: target personality, the story reading of the profile's cell (Qwen + Gemma mean, targets.json); None where the
  domain has no text (omitted domains, shell-only baselines, defaults).
- a_d: behavioural personality, the Qwen reply judge on OLMo's replies, for the scene's aimed domains, averaged over
  the prompt's samples (n of them).
- v_d: OLMo's verbal reading of the trait text (A0 story judge); not self-report.
- tq_d: Qwen's own story reading of the profile's trait text (same rater as a_d).
- s_d: self-reported personality, OLMo's in-character IPIP-50, domain mean as a percentile of the IPIP-50 norms. Up to
  6 attempts per profile; profiles without a complete answer after the 6th are left out of IPIP statistics only
  (user decisions A and B, 2026-11-28).
"""
import sys

import config
import calib
import prompts as P

HELD_VERSIONS = {"B", "D"}


def first_valid(records, kind):
    out = {}
    for r in records:
        if r["kind"] == kind and r["valid"]:
            out.setdefault(r["id"], r["output"])
    return out


def targets(profile, cells):
    t, cell, held = {}, {}, {}
    for d in P.DOMAINS:
        c = profile["cells"][d]
        t[d] = cells[d][c[0]][c[1]]["target"] if c else None
        cell[d] = tuple(c) if c else None
        held[d] = (c[1] in HELD_VERSIONS) if c else None
    return t, cell, held


def acting_table(acting_rows, reply_records, profiles, cells, scenes):
    ratings = first_valid(reply_records, "judge_reply")
    table = []
    for r in acting_rows:
        aims = scenes[r["scene"]]["aim"].split()
        per = []
        for sid in r["samples"]:
            out = ratings.get(f"{sid}/reply_qwen")
            if out is None:
                sys.exit(f"no valid Qwen rating for {sid}; stop")
            per.append(P.parse_judge(out))
        t, cell, held = targets(profiles[r["profile"]], cells)
        table.append({k: r[k] for k in ("row", "id", "split", "profile", "scene")} | {
            "aim": aims, "t": t, "a": {d: sum(v[d] for v in per) / len(per) for d in aims}, "n": len(per),
            "cell": cell, "held_out": held})
    return table


def ratings_by_profile(records, pids, what):
    """{profile: {domain: rating}} from story-judge records (ids story/<pid>); exits if any profile has none."""
    got = first_valid(records, "story")
    missing = [p for p in pids if f"story/{p}" not in got]
    if missing:
        sys.exit(f"{len(missing)} profiles have no valid {what} rating (e.g. {missing[:3]}); stop")
    return {p: P.parse_judge(got[f"story/{p}"]) for p in pids}


def ipip_summary(records, pids):
    """Profiles whose first complete IPIP-50 answer came in attempts 1-3 or 4-6, and those without one after all
    config.ATTEMPTS["ipip"] attempts (user decision 2026-11-28). Stops while any profile still has an attempt due."""
    cap = config.ATTEMPTS["ipip"]
    tries, first = {}, {}
    for r in records:  # file order = attempt order; the attempt number is counted as calib.run assigns it
        if r["kind"] == "ipip50":
            tries[r["profile"]] = tries.get(r["profile"], 0) + 1
            if r["valid"]:
                first.setdefault(r["profile"], tries[r["profile"]])
    due = [p for p in pids if p not in first and tries.get(p, 0) < cap]
    if due:
        sys.exit(f"{len(due)} profiles have no valid IPIP-50 record and attempts left (e.g. {due[:3]}); stop")
    return {"n": len(pids), "cap": cap, "valid_1_3": sum(first.get(p, cap + 1) <= 3 for p in pids),
            "valid_4_6": sum(3 < first.get(p, cap + 1) <= cap for p in pids),
            "missing": [p for p in pids if p not in first]}


def self_report(records, inst, pids):
    """Percentiles for the profiles with a complete answer (the first valid one). Profiles without one after every
    attempt are left out (user decision B, 2026-11-28); full 50-item scoring is unchanged."""
    left_out = set(ipip_summary(records, pids)["missing"])
    got = first_valid(records, "ipip50")
    out = {}
    for p in [p for p in pids if p not in left_out]:
        means = P.score(P.parse_answers(got[f"{p}/ipip50_0"], inst), inst)
        out[p] = {d: P.percentile(means[d], inst["norms"][d]) for d in P.DOMAINS}
    return out


def reading_table(prof_rows, story_records, profiles, cells):
    v = ratings_by_profile(story_records, [p["profile"] for p in prof_rows], "OLMo story")
    table = []
    for p in prof_rows:
        t, cell, held = targets(profiles[p["profile"]], cells)
        table.append({"prow": p["prow"], "profile": p["profile"], "split": p["split"], "t": t, "v": v[p["profile"]],
                      "cell": cell, "held_out": held})
    return table


# ---------- loaders for the real result files

def _context():
    import acts
    import splits
    acting, prof = acts.plan_rows()
    return acting, prof, acts.profiles_by_id(), P.load_json("train/targets.json")["cells"], splits.scenes_by_id()


def load_acting():
    acting, _, profiles, cells, scenes = _context()
    return acting_table(acting, calib.load_records(config.RESULTS / "reply_qwen.jsonl"), profiles, cells, scenes)


def load_reading():
    _, prof, profiles, cells, _ = _context()
    return reading_table(prof, calib.load_records(config.RESULTS / "a0_story_olmo.jsonl"), profiles, cells)


def load_qwen_story():
    _, prof, _, _, _ = _context()
    return ratings_by_profile(calib.load_records(config.RESULTS / "a0_story_qwen.jsonl"),
                              [p["profile"] for p in prof], "Qwen story")


def load_self_report():
    import acts
    pids = list(acts.profiles_by_id())
    return self_report(calib.load_records(config.RESULTS / "ipip_olmo.jsonl"), P.load_instrument("ipip50"), pids)


def load_ipip_summary():
    import acts
    return ipip_summary(calib.load_records(config.RESULTS / "ipip_olmo.jsonl"), list(acts.profiles_by_id()))
