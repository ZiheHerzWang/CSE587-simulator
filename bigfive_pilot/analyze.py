"""Report for the calibration pilot (DESIGN.md, Analysis).
Usage: python analyze.py [results/calib.jsonl] [profiles.json]; stage 3: results/calib_s3.jsonl profiles_s3.json.

Measures per profile, all as percentiles: BFI-2 and IPIP-50 (domain means against human norms), the scene judge on
all scenes and on the held-out scenes, the judge-filled observer form (BFI-2 items, rated items only, against the
self-report norms; a domain with too few rated items is None), and the story judge (per judge model). Per domain and preamble condition:
the curve (mean per cell), the default point (omit) and the middle (M), the asymmetry around M, and r between the
written step (-4..4, the lean steps at -0.5 and 0.5) and the measure. Then the cross-domain table, the leakage gap
and the paired preamble effect. Cells of the stage 3 pole versions C and D are shown apart, starred (L4*).
"""
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import prompts as P

VALUE = dict(zip(P.SCALE, (-4, -3, -2, -1, -0.5, 0, 0.5, 1, 2, 3, 4)))
STRONG = ("C", "D")  # stage 3 pole versions (writing_brief_v2.md)
COLUMNS = ("omit", "L4*", "L3*", "L2*", "L1*") + P.SCALE + ("H1*", "H2*", "H3*", "H4*")


def cell_key(c):
    return "omit" if not c else c[0] + ("*" if c[1] in STRONG else "")


def load(path):
    import json
    records = [json.loads(line) for line in Path(path).open()]
    return [r for r in records if r["valid"]]


def measures(records, insts):
    """{profile: {measure: {domain: percentile}}}; questionnaire administrations are averaged before scoring."""
    out = defaultdict(dict)
    answers = defaultdict(list)
    for r in records:
        if r["kind"] in insts:
            answers[(r["profile"], r["kind"])].append(P.parse_answers(r["output"], insts[r["kind"]]))
        elif r["kind"] in ("judge_all", "judge_heldout", "story"):
            out[r["profile"]][f"{r['kind']}_{r['judge']}"] = P.parse_judge(r["output"])
        elif r["kind"] == "observer":
            inst = insts["bfi2"]
            means = P.score_observer(P.parse_observer(r["output"], inst), inst)
            out[r["profile"]][f"observer_{r['judge']}"] = {
                d: None if v is None else P.percentile(v, inst["norms"][d]) for d, v in means.items()}
    for (pid, name), admins in answers.items():
        inst = insts[name]
        means = [P.score(a, inst) for a in admins]
        out[pid][name] = {d: P.percentile(st.mean(m[d] for m in means), inst["norms"][d]) for d in P.DOMAINS}
    return out


def has(meas, p, m, d):
    """The profile has measure m, and a value on domain d (the observer form leaves a sparse domain None)."""
    return m in meas[p["id"]] and meas[p["id"]][m][d] is not None


def mean_of(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else float("nan")


def ci(xs):
    m = st.mean(xs)
    return m, (1.96 * st.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else float("nan"))


def r(xs, ys):
    return st.correlation(xs, ys) if len(xs) > 2 and st.pstdev(xs) and st.pstdev(ys) else float("nan")


def report(records, profiles):
    insts = {name: P.load_instrument(name) for name in ("bfi2", "ipip50")}
    meas = measures(records, insts)
    names = sorted({m for v in meas.values() for m in v})
    main = [p for p in profiles if not p["id"].startswith("B_") and p["id"] in meas]
    lines = [f"profiles with data: {len(meas)} of {len(profiles)}; measures: {', '.join(names)}"]

    base = [p for p in profiles if p["id"].startswith("B_") and p["id"] in meas]
    lines.append("\n== shell-only baselines (no trait text): mean percentile")
    for pre in (False, True):
        for m in names:
            rows = [meas[p["id"]][m] for p in base if p["preamble"] == pre and m in meas[p["id"]]]
            if rows:
                lines.append(f"  preamble={pre!s:5} {m:20} " + "  ".join(
                    f"{d} {mean_of(x[d] for x in rows):5.1f}" for d in P.DOMAINS) + f"  (n={len(rows)})")

    lines.append("\n== persona copying: share of scene replies sharing a word n-gram with their own trait text "
                 "(SPEC 16.3 band: 4-gram share <= 5%)")
    paragraphs, by_pid = P.load_paragraphs(), {p["id"]: p for p in profiles}
    replies = [(rec, P.traits(by_pid[rec["profile"]], paragraphs)) for rec in records if rec["kind"] == "scene"]
    replies = [(rec, t) for rec, t in replies if t]
    for n in (4, 5):
        for label, rows in (("all scenes", replies), ("held-out", [x for x in replies if "/h" in x[0]["id"]])):
            if rows:
                share = sum(bool(P.shared_ngrams(rec["output"], t, n)) for rec, t in rows) / len(rows)
                lines.append(f"  {n}-gram {label:10} {share:6.1%}  (n={len(rows)})")

    for d in P.DOMAINS:
        lines.append(f"\n== {d}: mean percentile by written step (95% CI half-width); r = step vs measure")
        for m in names:
            for pre in (False, True):
                ps = [p for p in main if p["preamble"] == pre and has(meas, p, m, d)]
                cells = defaultdict(list)
                for p in ps:
                    cells[cell_key(p["cells"][d])].append(meas[p["id"]][m][d])
                if not cells:
                    continue
                row = "  ".join(f"{k} {ci(cells[k])[0]:4.0f}±{ci(cells[k])[1]:<3.0f}" for k in COLUMNS if cells[k])
                xs = [VALUE[p["cells"][d][0]] for p in ps if p["cells"][d]]
                ys = [meas[p["id"]][m][d] for p in ps if p["cells"][d]]
                asym = ""
                if all(cells[k] for k in ("L4", "M", "H4")):
                    lo, mid, hi = (st.mean(cells[k]) for k in ("L4", "M", "H4"))
                    asym = f"  M-L4 {mid - lo:4.0f}  H4-M {hi - mid:4.0f}"
                lines.append(f"  {m:20} pre={'y' if pre else 'n'}  r {r(xs, ys):5.2f}{asym}\n      {row}")

    lines.append("\n== cross-domain r (written step of row domain vs measured column domain), no preamble")
    for m in names:
        lines.append(f"  {m}")
        ps = [p for p in main if not p["preamble"] and m in meas[p["id"]]]
        for d in P.DOMAINS:
            have = {e: [p for p in ps if p["cells"][d] and has(meas, p, m, e)] for e in P.DOMAINS}
            lines.append(f"    {d}: " + "  ".join(
                f"{e} {r([VALUE[p['cells'][d][0]] for p in have[e]], [meas[p['id']][m][e] for p in have[e]]):5.2f}"
                for e in P.DOMAINS))

    lines.append("\n== leakage gap (SPEC D9): r(BFI-2) - r(IPIP), no preamble")
    ps = [p for p in main if not p["preamble"] and "bfi2" in meas[p["id"]] and "ipip50" in meas[p["id"]]]
    for d in P.DOMAINS:
        have = [p for p in ps if p["cells"][d]]
        xs = [VALUE[p["cells"][d][0]] for p in have]
        rb, ri = (r(xs, [meas[p["id"]][m][d] for p in have]) for m in ("bfi2", "ipip50"))
        lines.append(f"  {d}: BFI-2 {rb:5.2f}  IPIP {ri:5.2f}  gap {rb - ri:5.2f}")

    lines.append("\n== preamble effect: mean paired difference (with - without), by domain; omit, M and all cells")
    by_id = {p["id"]: p for p in main}
    for m in names:
        parts = []
        for d in P.DOMAINS:
            diffs = defaultdict(list)
            for p in main:
                twin = by_id.get(p["id"][:-1] + "n")
                if p["preamble"] and twin and has(meas, p, m, d) and has(meas, twin, m, d):
                    diff = meas[p["id"]][m][d] - meas[twin["id"]][m][d]
                    c = p["cells"][d]
                    diffs["all"].append(diff)
                    diffs["omit" if not c else c[0]].append(diff)
            if diffs["all"]:
                parts.append(f"{d} omit {st.mean(diffs['omit']) if diffs['omit'] else float('nan'):+5.1f} "
                             f"M {st.mean(diffs['M']) if diffs['M'] else float('nan'):+5.1f} "
                             f"all {st.mean(diffs['all']):+5.1f}")
        if parts:
            lines.append(f"  {m:20} " + " | ".join(parts))
    return "\n".join(lines)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else P.HERE / "results" / "calib.jsonl"
    records = load(path)
    kinds = defaultdict(int)
    for rec in records:
        kinds[rec["kind"]] += 1
    print(f"{path}: valid records {dict(kinds)}")
    print(report(records, P.load_json(sys.argv[2] if len(sys.argv) > 2 else "profiles.json")))


if __name__ == "__main__":
    main()
