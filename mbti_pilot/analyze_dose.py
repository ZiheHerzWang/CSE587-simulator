"""Report for run_dose.py.

1. Questionnaire format, same 32 v1 stories: v1 (left/right labels) vs v2 (anchored, sides randomized).
2. Behavior evidence, same 32 v1 stories: judge on 6 scenes vs judge on 12 scenes.
3. Writing strength: per dimension, pole and level 0-4, how often each measure lands on the written pole.
4. The lowest level at which each pole reaches the 0.9 bar (the strength to use when writing the roommates).
5. Length control: level 2, level 2 padded with neutral text to level-4 length, and level 4.
"""
import statistics
from collections import defaultdict

import run_pilot as v1
from analyze import wilson
from oejts import DIMS, KEY, POLES, letter, parse_answers, parse_judge, raw_scores, to_unit, unswap
from run_dose import OUT, load_dose_profiles

BAR = 0.9


def answers(r):
    a = parse_answers(r["output"])
    return unswap(a, set(r["swaps"])) if r["kind"] == "oejts2" else a


def questionnaire(records, kind):
    """profile -> (0-1 values from the mean raw score over administrations, list of per-administration answers)."""
    runs = defaultdict(list)
    for r in records:
        if r["valid"] and r["kind"] == kind:
            runs[r["profile"]].append(answers(r))
    return {p: to_unit({s: statistics.mean(raw_scores(a)[s] for a in A) for s in KEY}) for p, A in runs.items()}, runs


def judged(records, kind):
    return {r["profile"]: parse_judge(r["output"]) for r in records if r["valid"] and r["kind"] == kind}


def flip_rate(runs):
    """Share of (persona, item) pairs answered both 1 and 5 across administrations: a reversed scale, not a lean."""
    pairs = [(A, i) for A in runs.values() if len(A) > 1 for i in A[0]]
    return sum({1, 5} <= {a[i] for a in A} for A, i in pairs) / len(pairs)


def compare(name, measured, targets):
    print(f"  {name}")
    for d in DIMS:
        ids = [p for p in targets if p in measured]
        k = sum(letter(d, measured[p][d]) == letter(d, targets[p][d]) for p in ids)
        r = statistics.correlation([targets[p][d] for p in ids], [measured[p][d] for p in ids])
        pull = [statistics.mean(measured[p][d] - targets[p][d] for p in ids if (targets[p][d] > 0.5) == side)
                for side in (True, False)]
        print(f"    {d}: {k}/{len(ids)} = {k / len(ids):.2f}   r {r:.2f}   signed error "
              f"{POLES[d][0]}-side {pull[0]:+.2f}, {POLES[d][1]}-side {pull[1]:+.2f}")


def dose_table(name, measured, profiles):
    print(f"\n  {name}")
    lowest, acc = {}, {}
    for d in DIMS:
        zero = [measured[p["id"]][d] for p in profiles if p["dims"][d] is None and p["id"] in measured]
        print(f"    {d}  level 0 (not written): n={len(zero)} mean {statistics.mean(zero):.2f}")
        for pole in POLES[d]:
            for level in (1, 2, 3, 4):
                vals = [measured[p["id"]][d] for p in profiles
                        if p["dims"][d] and p["dims"][d][:2] == [pole, level] and p["id"] in measured]
                k = sum(letter(d, v) == pole for v in vals)
                lo, hi = wilson(k, len(vals))
                print(f"       {pole}{level}: {k:>2}/{len(vals):<2} = {k / len(vals):.2f} [{lo:.2f}, {hi:.2f}]"
                      f"   mean {statistics.mean(vals):.2f}")
                acc[pole, level] = k / len(vals)
    # Lowest level from which this and every stronger level clear the bar, so one lucky cell does not count.
    for d in DIMS:
        for pole in POLES[d]:
            ok = [level for level in (1, 2, 3, 4) if all(acc[pole, m] >= BAR for m in range(level, 5))]
            if ok:
                lowest[pole] = ok[0]
    return lowest


def main():
    old = v1.load_records()
    new = v1.load_records(OUT)
    targets = {p["id"]: p["target"] for p in v1.load_profiles() if p["target"]}

    print("== 1. questionnaire format on the 32 v1 stories")
    q1, runs1 = questionnaire(old, "oejts")
    q2, runs2 = questionnaire(new, "oejts2")
    print(f"  answered both 1 and 5 on the same item: v1 {flip_rate(runs1):.2f}, v2 {flip_rate(runs2):.2f}")
    compare("v1 format (left/right)", q1, targets)
    compare("v2 format (anchored, sides randomized)", q2, targets)
    base = {p: {d: round(q2[p][d], 2) for d in DIMS} for p in q2 if p.startswith("B_")}
    print("  v2 baselines (no story):", base)

    print("\n== 2. behavior evidence on the 32 v1 stories")
    compare("judge on 6 scenes", judged(old, "judge"), targets)
    compare("judge on 12 scenes", judged(new, "judge12"), targets)

    print(f"\n== 3. writing strength (160 composed personas); bar = {BAR}")
    everyone = load_dose_profiles()
    profiles = [p for p in everyone if not p.get("pad")]
    padded = [p for p in everyone if p.get("pad")]
    qd, _ = questionnaire(new, "oejts2")
    measures = {"questionnaire": qd, "story judge": judged(new, "story_judge"), "scene judge": judged(new, "judge12")}
    lowest = {m: dose_table(m, v, profiles) for m, v in measures.items()}

    print(f"\n== 4. lowest level reaching {BAR} (- = never)")
    print("  pole  " + "".join(f"{m:>15}" for m in lowest))
    for d in DIMS:
        for pole in POLES[d]:
            print(f"  {pole:<6}" + "".join(f"{lowest[m].get(pole, '-'):>15}" for m in lowest))

    print("\n== 5. length control: share on the written pole (n)")
    print("  pole  measure          L2              L2 + filler     L4")
    for d in DIMS:
        for pole in POLES[d]:
            for m, vals in measures.items():
                cells = []
                for group, level in ((profiles, 2), (padded, 2), (profiles, 4)):
                    v = [vals[p["id"]][d] for p in group if p["dims"][d] and p["dims"][d][:2] == [pole, level] and p["id"] in vals]
                    cells.append(f"{sum(letter(d, x) == pole for x in v) / len(v):.2f} ({len(v)})" if v else "-")
                print(f"  {pole:<6}{m:<17}" + "".join(f"{c:<16}" for c in cells))


if __name__ == "__main__":
    main()