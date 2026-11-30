"""Validity of the evaluation-only third judge (calib.EVAL_JUDGES: gpt-oss-120b, 2026-11-22).
Usage: python judge3_report.py [--judge gptoss] [results.jsonl:profiles.json ...]
       (default: the gate and the four methods runs below; paths relative to bigfive_pilot/. The gate's reply ratings
       by Qwen and Gemma are in reply_gate.jsonl, a copy of its scene replies, so judge_reply is compared there)

The DPO pairs were picked with the Qwen and Gemma reply judges, the same two that measure the fine-tuned model's gain.
A judge of a third family, which never picked, weighted or rewarded training data, tells a change in behavior from
the model having learned those two judges' taste. On files both old judges rated, per file:
- calls: the third judge's parse rate per kind (a completion without a final-channel answer is invalid) and the length
  of its reasoning (characters in the analysis channel; about 4 per token, against calib.REASONING_TOKENS);
- agreement, per profile and domain (judge_all, judge_heldout, observer, story), or per reply on the domains its scene
  aims at (judge_reply): r of the third judge with Qwen and with Gemma, r of Qwen with Gemma for scale, and the mean
  signed difference (third - Qwen, third - Gemma). The "all" row pools the five domains;
- fidelity: r of each judge's scene judge (judge_all) with the targets, per domain and over all five (profile x domain,
  as methods_report.py pools them), with the mean |error|; for the methods runs also by method. Only profiles that all
  three judges rated count, so every column describes the same people.
"""
import argparse
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

import analyze
import calib
import prompts as P

RUNS = ["results/gate.jsonl:profiles_gate.json", "results/reply_gate.jsonl:profiles_gate.json"] + [
    f"results/{name}.jsonl:profiles_methods.json"
    for name in ("methods_olmo3", "methods_olmo3_pf_sft_first", "methods_olmo3_pf_dpo_first-lr5e5", "methods_qwen")]
PROFILE_KINDS = ("judge_all", "judge_heldout", "observer", "story")
METHODS = ("calibrated", "num", "adj", "personallm", "items", "none")  # methods_report.py's order
Q, G = calib.JUDGES
NAN = float("nan")
ANALYSIS = re.compile(r"<\|channel\|>\s*analysis\s*<\|message\|>(.*?)(?=<\|(?:end|return|call|start)\|>|$)", re.S)


def load(path):
    """Every record. A last line that a running job is still writing is skipped; calib.load_records would rewrite
    the file instead, which a report must never do."""
    out = []
    with path.open() as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def num(x, spec):
    return f"{x:{spec}}" if x == x else "-".rjust(len(f"{0:{spec}}"))


def mean(xs):
    xs = list(xs)
    return st.mean(xs) if xs else NAN


def calls(records, judge):
    """One line per kind: valid calls, attempts, completions without a final answer, and reasoning length."""
    by = defaultdict(list)
    for r in records:
        if r.get("judge") == judge:
            by[r["kind"]].append(r)
    lines = []
    for kind, rs in sorted(by.items()):
        ids, ok = {r["id"] for r in rs}, {r["id"] for r in rs if r["valid"]}
        no_final = sum("raw" in r and not r["output"] for r in rs)
        think = sorted(sum(map(len, ANALYSIS.findall(r["raw"]))) for r in rs if "raw" in r)
        at = lambda q: think[min(len(think) - 1, int(q * len(think)))] if think else "-"
        lines.append(f"  {kind:<14}{len(ok):6d} of {len(ids):<6d} valid ({len(rs)} attempts, {no_final} without a "
                     f"final answer); reasoning chars median {at(0.5)}, p90 {at(0.9)}, max {at(1.0)}")
    return lines


def agreement_table(title, per_domain):
    """per_domain: {domain: [(third, qwen, gemma)]}."""
    lines = [f"  {title}", f"    {'':<4}{'n':>6}{'r(3,Q)':>8}{'r(3,G)':>8}{'r(Q,G)':>8}{'3-Q':>8}{'3-G':>8}"]
    for d, rows in [*per_domain.items(), ("all", [x for v in per_domain.values() for x in v])]:
        t, q, g = zip(*rows) if rows else ((), (), ())
        rs = [analyze.r(t, q), analyze.r(t, g), analyze.r(q, g)]
        diffs = [mean(a - b for a, b in zip(t, q)), mean(a - b for a, b in zip(t, g))]
        lines.append(f"    {d:<4}{len(rows):>6}" + "".join(num(x, "8.2f") for x in rs)
                     + "".join(num(x, "+8.1f") for x in diffs))
    return lines


def profile_triples(meas, kind, judge, ids):
    """{domain: [(third, qwen, gemma)]} over the profiles all three rated (a sparse observer domain is left out)."""
    keys = (f"{kind}_{judge}", f"{kind}_{Q}", f"{kind}_{G}")
    out = {d: [] for d in P.DOMAINS}
    for p in ids:
        if all(k in meas[p] for k in keys):
            for d in P.DOMAINS:
                vals = tuple(meas[p][k][d] for k in keys)
                if None not in vals:
                    out[d].append(vals)
    return out


def reply_triples(records, judge, scenes):
    """{domain: [(third, qwen, gemma)]} over single replies all three rated, on the domains the scene aims at (a reply
    shows a domain or two; the rest come back as the no-evidence 50)."""
    got = defaultdict(dict)
    for r in records:
        if r["kind"] == "judge_reply" and r["valid"]:
            got[(r["profile"], r["scene"])][r["judge"]] = P.parse_judge(r["output"])
    out = {d: [] for d in P.DOMAINS}
    for (_, sid), by in got.items():
        if all(j in by for j in (judge, Q, G)):
            for d in scenes[sid]["aim"].split():
                out[d].append((by[judge][d], by[Q][d], by[G][d]))
    return out


def readers(judge):
    """The scene-judge columns: each judge alone, the mean of the two training judges (methods_report.py's measure),
    and the third judge."""
    one = lambda j: lambda m, d: m[f"judge_all_{j}"][d]
    return {Q: one(Q), G: one(G), f"{Q}+{G}": lambda m, d: (m[f"judge_all_{Q}"][d] + m[f"judge_all_{G}"][d]) / 2,
            judge: one(judge)}


def fit(ps, meas, read, domains=P.DOMAINS):
    """(r, mean |error|) of read against the targets, over profile x domain."""
    pairs = [(p["targets"][d], read(meas[p["id"]], d)) for p in ps for d in domains]
    if not pairs:
        return NAN, NAN
    return analyze.r(*zip(*pairs)), mean(abs(b - a) for a, b in pairs)


def fidelity(meas, have, judge):
    cols = readers(judge)
    lines = [f"  fidelity, judge_all against the targets ({len(have)} profiles all three judges rated)",
             f"    {'judge':<13}" + "".join(f"{d:>7}" for d in P.DOMAINS) + f"{'all':>7}{'|err|':>7}"]
    for name, read in cols.items():
        per = [fit(have, meas, read, (d,))[0] for d in P.DOMAINS]
        r, err = fit(have, meas, read)
        lines.append(f"    {name:<13}" + "".join(num(x, "7.2f") for x in per) + num(r, "7.2f") + num(err, "7.1f"))
    by = defaultdict(list)
    for p in have:
        if "method" in p:
            by[p["method"]].append(p)
    if by:
        lines.append(f"  by method: r over all five domains (|error| for the two-judge mean and the third judge)")
        lines.append(f"    {'method':<13}{'n':>4}" + "".join(f"{c:>13}" for c in cols)
                     + f"{'|err| ' + Q + '+' + G:>18}{'|err| ' + judge:>13}")
        for meth in [m for m in METHODS if m in by] + sorted(set(by) - set(METHODS)):
            fits = {c: fit(by[meth], meas, read) for c, read in cols.items()}
            lines.append(f"    {meth:<13}{len(by[meth]):>4}" + "".join(num(fits[c][0], "13.2f") for c in cols)
                         + num(fits[f"{Q}+{G}"][1], "18.1f") + num(fits[judge][1], "13.1f"))
    return lines


def report(path, profiles, judge, insts, scenes):
    records = load(path)
    lines = calls(records, judge)
    if not lines:
        return [f"  no calls by {judge} yet"]
    meas = analyze.measures([r for r in records if r["valid"]], insts)
    ids = [p["id"] for p in profiles if p["id"] in meas]
    for kind in PROFILE_KINDS:
        per = profile_triples(meas, kind, judge, ids)
        if any(per.values()):
            lines += agreement_table(f"agreement, {kind} (n = profiles; all = profile x domain)", per)
    per = reply_triples(records, judge, scenes)
    if any(per.values()):
        lines += agreement_table("agreement, judge_reply (n = replies, on the domains each scene aims at)", per)
    have = [p for p in profiles if "targets" in p and p["id"] in meas
            and all(f"judge_all_{j}" in meas[p["id"]] for j in (judge, Q, G))]
    if have:
        lines += fidelity(meas, have, judge)
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", default=RUNS, help="results.jsonl:profiles.json")
    ap.add_argument("--judge", choices=calib.EVAL_JUDGES, default=calib.EVAL_JUDGES[0])
    args = ap.parse_args()
    insts = {name: P.load_instrument(name) for name in ("bfi2", "ipip50")}
    scenes = {s["id"]: s for s in P.load_scenes()}
    for run in args.runs:
        res, prof = run.rsplit(":", 1)
        path = Path(res) if Path(res).is_absolute() else P.HERE / res
        print(f"\n== {res} ({prof}): third judge {args.judge}, against {Q} (Q) and {G} (G)")
        if not path.exists():
            print("  not there")
            continue
        print("\n".join(report(path, P.load_json(prof), args.judge, insts, scenes)))


if __name__ == "__main__":
    main()
