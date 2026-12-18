"""A0 (DESIGN.md): does OLMo 3 7B read the trait text at the level the Qwen and Gemma story judges read it?
Writes results/a0_report.txt from results/a0_story_olmo.jsonl. Gate: Pearson r >= 0.80 per domain, pooled over
probe-train and probe-val. CPU only."""
from collections import defaultdict

import numpy as np

import config
import splits
import prompts as P

GATE_R = 0.80


def first_valid(records):
    first = {}
    for r in records:
        if r["kind"] == "story" and r["valid"] and r["profile"] not in first:
            first[r["profile"]] = r
    return first


def parse_rate(records):
    """(profiles with a parsable story rating, profiles with a story record)."""
    return len(first_valid(records)), len({r["profile"] for r in records if r["kind"] == "story"})


def coverage_line(ok, expected):
    """Against the expected story count, not the records present, so an unfinished run cannot read as complete."""
    warn = " WARNING: below 95% of the expected ratings; check that gen reported 0 pending" if ok < 0.95 * expected else ""
    return f"Parsable: {ok}/{expected}.{warn}"


def gate_verdict(table, ok, expected):
    """INCOMPLETE unless every expected story rating parsed; then PASS only if every pooled domain reaches GATE_R."""
    if ok < expected:
        return "INCOMPLETE"
    pooled = [table[("all", d)]["r"] >= GATE_R for d in P.DOMAINS if ("all", d) in table]
    return "PASS" if len(pooled) == len(P.DOMAINS) and all(pooled) else "FAIL"


def stats(pairs):
    rating, target = np.array(pairs, dtype=float).T
    r = float(np.corrcoef(rating, target)[0, 1]) if len(pairs) > 1 and rating.std() and target.std() else float("nan")
    return {"n": len(pairs), "r": r, "bias": float((rating - target).mean()), "mae": float(abs(rating - target).mean())}


def a0_table(records, profiles, cells):
    """{(split or "all", domain): n, r, bias (OLMo - story reading), mae}; written domains only."""
    by_id = {p["id"]: p for p in profiles}
    pairs = defaultdict(list)
    for pid, r in first_valid(records).items():
        vals = P.parse_judge(r["output"])
        for d, c in by_id[pid]["cells"].items():
            if c:
                pair = (vals[d], cells[d][c[0]][c[1]]["target"])
                pairs[(r["split"], d)].append(pair)
                pairs[("all", d)].append(pair)
    return {k: stats(v) for k, v in pairs.items()}


def main():
    import calib
    records = calib.load_records(config.RESULTS / "a0_story_olmo.jsonl")
    profiles = splits.probe_train_profiles() + splits.probe_val_profiles()
    table = a0_table(records, profiles, P.load_json("train/targets.json")["cells"])
    ok, _ = parse_rate(records)
    expected = len(splits.gen_jobs(P.load_paragraphs())[0])
    lines = [f"A0: OLMo 3 7B as story judge vs the Qwen/Gemma story reading (targets.json). {coverage_line(ok, expected)}",
             f"{'split':<12} {'dom':<3} {'n':>4} {'r':>6} {'bias':>7} {'mae':>6}  gate r>={GATE_R}"]
    for split in ("probe_train", "probe_val", "all"):
        for d in P.DOMAINS:
            s = table.get((split, d))
            if s:
                verdict = "PASS" if s["r"] >= GATE_R else "FAIL"
                lines.append(f"{split:<12} {d:<3} {s['n']:>4} {s['r']:>6.2f} {s['bias']:>+7.1f} {s['mae']:>6.1f}  {verdict}")
    lines.append(f"A0 gate (pooled, every domain): {gate_verdict(table, ok, expected)}")
    (config.RESULTS / "a0_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
