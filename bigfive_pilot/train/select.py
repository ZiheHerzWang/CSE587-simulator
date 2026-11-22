"""Pick the training replies from the best-of-n samples (DECISIONS.md, 2026-11-21, step 4): one SFT target per
(profile, scene) and the DPO pairs, with a report of how much the samples give to choose from.

Usage: python3 train/select.py --run train/results/first [--margin 15] [--tol 10] [--out <dir>]
Reads the run's profiles.json (targets), scenes.json (aims), samples*.jsonl and reply_{qwen,gemma}*.jsonl (bon.py).
For an amplified run (bon.py gen --amplify) the SFT and DPO prompt is the sample's train_prompt (the plain text), and
the target stays the plain cell's, from profiles.json.
Writes <run>/select/ (or --out): items.jsonl (every item's numbers, no text), sft.jsonl, dpo.jsonl and report.txt.

Scoring
- A sample's rating on a domain is the mean of the two judges' reply ratings (prompts.reply_judge_prompt).
- Its error is the mean absolute difference between rating and target over the scene's aimed domains (the scene's
  "aim"). The target is the story judge's reading of the profile's cell (make_profiles_train.py).
- Only samples that both judges rated count.

SFT (sft.jsonl)
- Per (profile, scene) with at least --min-samples rated samples, the sample with the smallest error is picked. Ties
  go to the sample the judges agree on most (smallest |Qwen - Gemma| summed over the aimed domains), then to the lower
  sample index.
- An item is kept when its pick is on target (error <= --tol, default 10, the gate's +-10-point bar for bias in
  DESIGN.md) or better than the item's average sample.
- Dropped are items whose samples are all equally far off target. There the pick is arbitrary, and training on it
  would teach the pull itself.

DPO (dpo.jsonl)
- Per kept item, the picked sample is paired with the worst one (largest error; ties to the most agreed-on). The pair
  is kept when
  1. the margin (worst error - best error) is at least --margin (default 15 points), and
  2. each judge alone ranks the pair the same way (its own error is lower for the chosen reply).
- Why 15: a pair has to reflect a difference in behavior, not judge noise or a rounding step.
  - The judges answer in steps of 5 to 10 points, so 15 is at least two steps on one aimed domain.
  - 15 is larger than the gate's +-10 bar, so a kept pair never contrasts two replies that are both on target.
  - Check 2 guards against one judge's quirks: the chosen reply must win under either judge alone.
- The report shows, for margins 5 to 30, how many pairs pass and how often the two judges agree on their order. Its
  noise estimate (judge disagreement on single replies, and the range n samples of equal quality would show from it)
  tells whether the margin clears the noise in a given run.
"""
import argparse
import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

import common
import prompts as P

BANDS = ("low", "mid", "high")  # the gate's levels (make_profiles_gate.level): low < 35 <= mid <= 65 < high
MARGINS = (5, 10, 15, 20, 25, 30)


def files(run, stem):  # as bon.files, without importing calib's loaders twice
    return sorted(run.glob(f"{stem}.jsonl")) + sorted(run.glob(f"{stem}.*of*.jsonl"))


def band(t):
    return "low" if t < 35 else "high" if t > 65 else "mid"


def load(run):
    """(profiles, scenes, items, prompts, n): items maps (profile, scene) to its samples
    [{"k", "output", "ratings": {judge: {domain: percentile}}}], prompts maps it to the prompt the samples answered."""
    profiles = {p["id"]: p for p in json.loads((run / "profiles.json").read_text())}
    scenes = {s["id"]: s for s in json.loads((run / "scenes.json").read_text())}
    samples, prompts = {}, {}
    for f in files(run, "samples"):
        for r in common.read_jsonl(f):
            if r["kind"] == "scene" and r["valid"] and r["id"] not in samples:
                samples[r["id"]] = {"key": (r["profile"], r["scene"]), "k": r["sample"], "output": r["output"],
                                    "ratings": {}}
                # an amplified run (bon.py --amplify) generated from stronger text; training uses the plain prompt
                prompts.setdefault((r["profile"], r["scene"]), r.get("train_prompt", r["prompt"]))
    for judge in common.JUDGES:
        for f in files(run, f"reply_{judge}"):
            for r in common.read_jsonl(f):
                sid = r.get("sample_id", r["id"].rsplit("/", 1)[0])
                if r["kind"] == "judge_reply" and r["valid"] and sid in samples:
                    samples[sid]["ratings"].setdefault(judge, P.parse_judge(r["output"]))
    items = defaultdict(list)
    for s in samples.values():
        items[s["key"]].append(s)
    versions = sorted(run.glob("versions_gen*.json"))  # one per gen shard
    n = json.loads(versions[0].read_text())["args"]["n"] if versions else max(
        (s["k"] + 1 for s in samples.values()), default=0)
    return profiles, scenes, items, prompts, n


def score(item, targets, dom):
    """Adds rating, error, per-judge error and judge disagreement to every sample both judges rated; returns those."""
    rated = [s for s in item if all(j in s["ratings"] for j in common.JUDGES)]
    for s in rated:
        s["rating"] = common.mean_rating(s["ratings"], dom)
        s["error"] = common.error(s["rating"], targets, dom)
        s["error_j"] = {j: common.error(s["ratings"][j], targets, dom) for j in common.JUDGES}
        s["disagree"] = sum(abs(s["ratings"]["qwen"][d] - s["ratings"]["gemma"][d]) for d in dom)
    return sorted(rated, key=lambda s: s["k"])


def choose(rated):
    best = min(rated, key=lambda s: (s["error"], s["disagree"], s["k"]))
    worst = max(rated, key=lambda s: (s["error"], -s["disagree"], -s["k"]))
    return best, worst


def range_constants(n, draws=20000, seed=0):
    """Mean and 95th percentile of the range of n independent standard normal draws (Monte Carlo, fixed seed)."""
    rng = random.Random(seed)
    ranges = sorted(max(x) - min(x) for x in ([rng.gauss(0, 1) for _ in range(n)] for _ in range(draws)))
    return st.mean(ranges), ranges[int(0.95 * draws)]


def quantiles(xs, qs=(0, 0.25, 0.5, 0.75, 0.9, 1)):
    xs = sorted(xs)
    return [xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))] for q in qs] if xs else []


def mean(xs):
    xs = list(xs)
    return st.mean(xs) if xs else float("nan")


def fmt(v, spec="6.1f"):
    return format(v, spec) if v == v else f"{'-':>{int(spec.split('.')[0])}}"


def stale_scenes(scenes):
    """Ids of the run's frozen scenes whose text the reviewed pool (scenes_train.json) no longer has. The first run froze
    its copy before the adversarial review of 2026-11-22 replaced 26 items, two of them paraphrases of measurement
    scenes (t050 ~ s13, t059 ~ s02) and three sharing a drift seed's core; their samples must never train."""
    if not common.SCENES_TRAIN.exists():
        return set()
    now = {s["id"]: s["text"] for s in json.loads(common.SCENES_TRAIN.read_text())}
    return {sid for sid, s in scenes.items() if sid in now and now[sid] != s["text"]}


def select(run, margin=15.0, tol=10.0, min_samples=2, drop_stale=True):
    """(items, sft, dpo, report lines)."""
    profiles, scenes, groups, prompts, n = load(run)
    stale = stale_scenes(scenes) if drop_stale else set()
    rows, sft, dpo, rated_all = [], [], [], []
    counts = defaultdict(int)
    for (pid, sid), item in sorted(groups.items()):
        if sid in stale:
            counts["stale"] += 1
            continue
        targets, dom = profiles[pid]["targets"], common.aim(scenes[sid])
        rated = score(item, targets, dom)
        counts["items"] += 1
        counts["samples"] += len(item)
        counts["rated"] += len(rated)
        counts["all n rated"] += len(rated) == n
        if len(rated) < min_samples:
            counts["too few rated"] += 1
            continue
        rated_all += [(dom, s) for s in rated]
        best, worst = choose(rated)
        e_mean = mean(s["error"] for s in rated)
        keep = best["error"] <= tol or best["error"] < e_mean - 1e-9
        spread = worst["error"] - best["error"]
        agree = all(best["error_j"][j] < worst["error_j"][j] for j in common.JUDGES)
        pair = keep and spread >= margin and agree and best["output"] != worst["output"]
        row = {"id": f"{pid}/{sid}", "profile": pid, "scene": sid, "aim": dom,
               "targets": {d: targets[d] for d in dom}, "n": len(item), "rated": len(rated),
               "errors": [round(s["error"], 2) for s in rated], "best": best["k"], "worst": worst["k"],
               "error_best": round(best["error"], 2), "error_worst": round(worst["error"], 2),
               "error_mean": round(e_mean, 2), "spread": round(spread, 2),
               "rating_best": {d: best["rating"][d] for d in dom},
               "rating_mean": {d: round(mean(s["rating"][d] for s in rated), 2) for d in dom},
               "agree": agree, "keep_sft": keep, "pair": pair}
        rows.append(row)
        if keep:
            sft.append({"id": row["id"], "profile": pid, "scene": sid, "aim": dom, "targets": row["targets"],
                        "sample": best["k"], "error": row["error_best"], "error_mean": row["error_mean"],
                        "prompt": prompts[(pid, sid)], "reply": best["output"]})
        if pair:
            dpo.append({"id": row["id"], "profile": pid, "scene": sid, "aim": dom, "targets": row["targets"],
                        "chosen_sample": best["k"], "rejected_sample": worst["k"], "margin": row["spread"],
                        "error_chosen": row["error_best"], "error_rejected": row["error_worst"],
                        "prompt": prompts[(pid, sid)], "chosen": best["output"], "rejected": worst["output"]})
    lines = report(run, rows, rated_all, counts, n, len(profiles), len(scenes), margin, tol)
    if stale:
        lines.insert(1, f"dropped {counts['stale']} items on {len(stale)} scenes whose text the reviewed "
                        f"scenes_train.json no longer has: {' '.join(sorted(stale))}")
    return rows, sft, dpo, lines


def report(run, rows, rated_all, counts, n, n_profiles, n_scenes, margin, tol):
    L = [f"== {run}: {n_profiles} profiles, {n_scenes} scenes, n = {n} samples per item",
         f"items (profile, scene) with samples: {counts['items']}; with >= 2 rated samples: {len(rows)}; "
         f"with all {n} rated: {counts['all n rated']}",
         f"samples: {counts['samples']} valid, {counts['rated']} rated by both judges"]
    if not rows:
        return L + ["nothing to select yet (no item has two samples rated by both judges)"]
    spread = [r["spread"] for r in rows]
    usable = [r for r in rows if r["spread"] >= margin and r["agree"]]
    L += [f"usable spread: {len(usable)} of {len(rows)} items ({len(usable) / len(rows):.0%}) have worst - best "
          f">= {margin:g} points with both judges agreeing on the order (DPO); {sum(r['spread'] > 0 for r in rows)} "
          f"have any spread, and {sum(r['keep_sft'] for r in rows)} give an SFT target (pick on target or better than "
          f"the item's average)"]

    L.append("\n== spread: worst - best error over an item's samples, percentile points")
    L.append("  quantiles 0/25/50/75/90/100%: " + " ".join(fmt(q, "5.1f") for q in quantiles(spread)))
    share = {m: mean(s >= m for s in spread) for m in (5, 10, margin)}
    L.append(f"  share of items with spread 0: {mean(s == 0 for s in spread):.0%}, >= 5: {share[5]:.0%}, "
             f">= 10: {share[10]:.0%}, >= {margin:g}: {share[margin]:.0%}")

    L.append("\n== what the pick gains: mean |error| and mean signed error (rating - target), an average sample vs the"
             " pick, by aimed domain and target band (low < 35 <= mid <= 65 < high)")
    L.append(f"  {'':10}{'items':>7}{'|err| avg':>11}{'|err| pick':>11}{'signed avg':>12}{'signed pick':>12}")
    for d in P.DOMAINS:
        for name in BANDS:
            rs = [r for r in rows if d in r["aim"] and band(r["targets"][d]) == name]
            if rs:
                L.append(f"  {d} {name:<8}{len(rs):>7}"
                         f"{fmt(mean(abs(r['rating_mean'][d] - r['targets'][d]) for r in rs), '11.1f')}"
                         f"{fmt(mean(abs(r['rating_best'][d] - r['targets'][d]) for r in rs), '11.1f')}"
                         f"{fmt(mean(r['rating_mean'][d] - r['targets'][d] for r in rs), '+12.1f')}"
                         f"{fmt(mean(r['rating_best'][d] - r['targets'][d] for r in rs), '+12.1f')}")
    L.append(f"  all{'':7}{len(rows):>7}{fmt(mean(r['error_mean'] for r in rows), '11.1f')}"
             f"{fmt(mean(r['error_best'] for r in rows), '11.1f')}   (item error: mean over its aimed domains)")

    L.append("\n== judge noise on single replies, aimed domains: Qwen - Gemma")
    sd_by_d = {}
    for d in P.DOMAINS:
        diffs = [s["ratings"]["qwen"][d] - s["ratings"]["gemma"][d] for dom, s in rated_all if d in dom]
        if len(diffs) > 1:
            sd_by_d[d] = st.pstdev(diffs)
            L.append(f"  {d}: mean {mean(diffs):+5.1f}, SD {sd_by_d[d]:5.1f} -> noise SD of the two-judge mean "
                     f"{sd_by_d[d] / 2:4.1f} (if the judges' errors are independent)  (n={len(diffs)})")
    if sd_by_d and n >= 2:
        sig = sorted((sum((sd_by_d.get(d, 0) / 2) ** 2 for d in r["aim"]) ** 0.5 / len(r["aim"])) for r in rows)
        s_med = sig[len(sig) // 2]
        m_range, q_range = range_constants(n)
        L.append(f"  an item's error then has noise SD about {s_med:.1f} (median over items); {n} samples of equal "
                 f"quality would spread {m_range * s_med:.1f} on average and {q_range * s_med:.1f} at the 95th "
                 f"percentile, against the margin {margin:g}")

    L.append("\n== DPO margin: pairs (best vs worst) that pass the margin, and how often both judges alone agree")
    for m in MARGINS:
        rs = [r for r in rows if r["keep_sft"] and r["spread"] >= m]
        L.append(f"  margin >= {m:2d}: {len(rs):6d} pairs, judges agree on {fmt(100 * mean(r['agree'] for r in rs), '5.1f')}%"
                 f"  -> {sum(r['agree'] for r in rs)} kept with the agreement check")

    L.append("\n== kept, by aimed domain (an item with two aims counts for both)")
    L.append(f"  {'':4}{'items':>7}{'SFT':>7}{'on target':>11}{'better':>8}{'dropped':>9}{'DPO':>7}")
    for d in P.DOMAINS:
        rs = [r for r in rows if d in r["aim"]]
        on = sum(r["error_best"] <= tol for r in rs)
        kept = sum(r["keep_sft"] for r in rs)
        L.append(f"  {d:4}{len(rs):>7}{kept:>7}{on:>11}{kept - on:>8}{len(rs) - kept:>9}{sum(r['pair'] for r in rs):>7}")
    kept = sum(r["keep_sft"] for r in rows)
    L.append(f"  all {len(rows):>7}{kept:>7}{sum(r['error_best'] <= tol for r in rows):>11}"
             f"{kept - sum(r['error_best'] <= tol for r in rows):>8}{len(rows) - kept:>9}{sum(r['pair'] for r in rows):>7}")
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory (relative to bigfive_pilot/)")
    ap.add_argument("--margin", type=float, default=15.0, help="minimum DPO margin, percentile points")
    ap.add_argument("--tol", type=float, default=10.0, help="an SFT pick within this error is on target")
    ap.add_argument("--min-samples", type=int, default=2, help="rated samples an item needs")
    ap.add_argument("--out", help="output directory (default <run>/select)")
    ap.add_argument("--keep-stale", action="store_true",
                    help="keep items on scenes whose text the reviewed scenes_train.json no longer has (default: drop)")
    args = ap.parse_args()
    run = common.path(args.run)
    out = common.path(args.out) if args.out else run / "select"
    rows, sft, dpo, lines = select(run, args.margin, args.tol, args.min_samples, drop_stale=not args.keep_stale)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("items.jsonl", rows), ("sft.jsonl", sft), ("dpo.jsonl", dpo)):
        with (out / name).open("w") as f:
            for x in data:
                f.write(json.dumps(x) + "\n")
    lines.append(f"\nwrote {len(rows)} items, {len(sft)} SFT examples and {len(dpo)} DPO pairs to {out}")
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
