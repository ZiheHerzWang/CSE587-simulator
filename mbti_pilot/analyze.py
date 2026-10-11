"""Compare measured E/N/T/J with the targets: questionnaire (mean of three administrations) and blind judge.

Accuracy = same letter as the target (0.5 counts as wrong); r = Pearson correlation of the 0-1 values.
Every dimension has 16 targets on each side, so always answering one letter scores 50%.
"""
import math
import statistics
from collections import Counter, defaultdict

from oejts import DIMS, KEY, letter, parse_answers, parse_judge, raw_scores, to_unit
from run_pilot import N_ADMIN, load_profiles, load_records


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p + z * z / (2 * n)) / d - half, (p + z * z / (2 * n)) / d + half


def type_code(u):
    return "".join(letter(d, u[d]) or "?" for d in DIMS)


def report(name, measured, targets):
    ids = [p for p in targets if p in measured]
    print(f"\n== {name}: {len(ids)} of {len(targets)} profiles measured")
    if not ids:
        return
    print(f"{'dim':<4}{'accuracy':>10}{'95% CI':>16}{'r':>8}")
    for d in DIMS:
        k = sum(letter(d, measured[p][d]) == letter(d, targets[p][d]) for p in ids)
        lo, hi = wilson(k, len(ids))
        m = [measured[p][d] for p in ids]
        # A judge that gives everyone the same value on a dimension has no correlation to report.
        r = statistics.correlation([targets[p][d] for p in ids], m) if len(set(m)) > 1 else float("nan")
        print(f"{d:<4}{k:>4}/{len(ids):<3} {k / len(ids):.2f}  [{lo:.2f}, {hi:.2f}]{r:>8.2f}")
    exact = sum(type_code(measured[p]) == type_code(targets[p]) for p in ids)
    print(f"all four letters right: {exact}/{len(ids)}")


def main():
    profiles = load_profiles()
    records = load_records()
    print("calls:", dict(Counter((r["kind"], "ok" if r["valid"] else "failed") for r in records)))

    admins = defaultdict(list)
    judge, story_judge = {}, {}
    for r in records:
        if r["valid"] and r["kind"] == "oejts":
            admins[r["profile"]].append(raw_scores(parse_answers(r["output"])))
        elif r["valid"] and r["kind"] == "judge":
            judge[r["profile"]] = parse_judge(r["output"])
        elif r["valid"] and r["kind"] == "story_judge":
            story_judge[r["profile"]] = parse_judge(r["output"])
    oejts = {p: to_unit({s: statistics.mean(a[s] for a in runs) for s in KEY}) for p, runs in admins.items()}
    short = [p for p, runs in admins.items() if len(runs) < N_ADMIN]
    if short:
        print("profiles with fewer than", N_ADMIN, "valid administrations:", short)
    # Retest spread: SD of one profile's 0-1 value across its administrations, averaged over profiles.
    spread = {d: statistics.mean(statistics.pstdev([to_unit(a)[d] for a in runs]) for runs in admins.values())
              for d in DIMS}
    print("mean SD across administrations:", {d: round(v, 3) for d, v in spread.items()})

    targets = {p["id"]: p["target"] for p in profiles if p["target"]}
    report("questionnaire (OEJTS, in character)", oejts, targets)
    report("judge reads the story (can the judge read type? no acting)", story_judge, targets)
    report("behavior (blind judge on six scenes)", judge, targets)

    cols = [("target", None), ("questionnaire", oejts), ("story judge", story_judge), ("scene judge", judge)]
    print(f"\n{'profile':<10}" + "".join(f"{c:<26}" for c, _ in cols))
    fmt = lambda u: f"{type_code(u)} " + " ".join(f"{u[d]:.2f}" for d in DIMS) if u else "-"
    for p in profiles:
        vals = [p["target"]] + [m.get(p["id"]) for _, m in cols[1:]]
        print(f"{p['id']:<10}" + "".join(f"{fmt(v):<26}" for v in vals))


if __name__ == "__main__":
    main()
