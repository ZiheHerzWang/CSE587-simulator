"""Mapping from a target percentile to persona text (DESIGN.md, Analysis: each cell gets its measured scene-judge
percentile, and a target takes the nearest cell). Usage: python mapping.py

Data:
- Stage 2 (no-preamble arm only, since the preamble was dropped) and stage 3 results.
- Measure: the scene judge over all 21 scenes, both judge models.

Why a model and not raw cell means:
- Cells are assigned independently per domain, but the text of one domain also moves the judged score of others.
  For example, stage 3's low O version D raised judged C by about 20 points.
- In stage 3 every profile carried new O text, and a v1 cell there has only 7-8 profiles, so a raw mean depends on
  which neighbours a cell happened to get.
- So each judged domain is fitted with an additive least-squares model: one term per (domain, step, version) cell
  of every domain, plus the judge model.
- A cell's level is its own-domain prediction with every other domain at the average of its v1 cells and the two
  judges averaged. Its off-domain effects are the coefficients on the other judged domains, relative to that
  domain's M.

A cell is a step with its versions: A/B for v1 and the lean paragraphs, C/D for the stage 3 pole versions, minus
any version listed in EXCLUDE. Writes mapping.json and prints, per domain, the levels, the off-domain
effects of 10 points or more, and the nearest-cell error for targets 5, 10, ..., 95.
"""
import json
import statistics as st

import numpy as np

import prompts as P

SOURCES = (("results/calib.jsonl", "profiles.json"), ("results/calib_s3.jsonl", "profiles_s3.json"))
KIND = "judge_all"
TARGETS = range(5, 100, 5)
# Off-domain effects of 15-30 points in stage 3 (DECISIONS.md): O version D moved judged C opposite to O.
EXCLUDE = {("O", "D")}


def observations():
    """[(cells, judge, scores)], one per profile and judge model."""
    out = []
    for results, profiles in SOURCES:
        if not (P.HERE / results).exists():
            print(f"(no {results} yet)")
            continue
        by_id = {p["id"]: p for p in P.load_json(profiles) if not p["preamble"] and not p["id"].startswith("B_")}
        for line in (P.HERE / results).open():
            r = json.loads(line)
            if r["valid"] and r["kind"] == KIND and r["profile"] in by_id:
                out.append((by_id[r["profile"]]["cells"], r["judge"], P.parse_judge(r["output"])))
    return out


def fit(obs):
    """Least squares per judged domain. Returns (terms, {judged domain: coefficients}); the reference cell of each
    domain is M A, and the last two coefficients are the intercept and the Gemma offset."""
    key = lambda d, c: (d, "omit") if not c else (d, c[0], c[1])
    terms = sorted({key(d, c) for cells, _, _ in obs for d, c in cells.items()} - {(d, "M", "A") for d in P.DOMAINS},
                   key=str)
    col = {t: i for i, t in enumerate(terms)}
    x = np.zeros((len(obs), len(terms) + 2))
    for i, (cells, judge, _) in enumerate(obs):
        x[i, -2], x[i, -1] = 1, judge == "gemma"
        for d, c in cells.items():
            if key(d, c) in col:
                x[i, col[key(d, c)]] = 1
    return terms, {e: np.linalg.lstsq(x, np.array([s[e] for _, _, s in obs], float), rcond=None)[0]
                   for e in P.DOMAINS}


def effect(terms, b, d, step, version):
    return 0.0 if (step, version) == ("M", "A") else b[terms.index((d, step, version))]


def main():
    obs = observations()
    terms, coef = fit(obs)
    v1 = {d: [(t[1], t[2]) for t in terms if t[0] == d and len(t) == 3 and t[2] in "AB"] + [("M", "A")]
          for d in P.DOMAINS}
    pairs = {d: sorted({(t[1], "".join(v for v in ("CD" if t[2] in "CD" else "AB") if (d, v) not in EXCLUDE))
                        for t in terms if t[0] == d and len(t) == 3} | {("M", "AB")},
                       key=lambda p: (P.SCALE.index(p[0]), p[1])) for d in P.DOMAINS}
    n = {}
    for cells, _, _ in obs:
        for d, c in cells.items():
            if c:
                k = (d, c[0], c[1])
                n[k] = n.get(k, 0) + 1
    mapping = {}
    for d in P.DOMAINS:
        b = coef[d]
        context = sum(st.mean(effect(terms, b, e, s, v) for s, v in v1[e]) for e in P.DOMAINS if e != d)
        base = b[-2] + b[-1] / 2 + context
        cells = []
        for step, pair in pairs[d]:
            own = st.mean(effect(terms, b, d, step, v) for v in pair)
            off = {e: round(st.mean(effect(terms, coef[e], d, step, v) for v in pair)
                            - st.mean(effect(terms, coef[e], d, "M", v) for v in "AB")) for e in P.DOMAINS if e != d}
            cells.append({"step": step, "versions": list(pair), "measured": round(base + own, 1),
                          "n": sum(n.get((d, step, v), 0) for v in pair), "off_domain": off})
        mapping[d] = cells
        use = cells
        name = lambda c: c["step"] + ("*" if c["versions"][0] in "CD" else "")
        print(f"\n== {d}: level in average v1 context (n = profile x judge); off-domain effects of 10 or more")
        for c in sorted(cells, key=lambda c: c["measured"]):
            big = {e: v for e, v in c["off_domain"].items() if abs(v) >= 10}
            print(f"  {name(c):4} {''.join(c['versions']):2} {c['measured']:5.1f}  n={c['n']:3}"
                  + (f"  off {big}" if big else ""))
        errs = [(t, min(use, key=lambda c: abs(c["measured"] - t))) for t in TARGETS]
        print("  target → cell (error): " + "  ".join(f"{t}→{name(c)}({c['measured'] - t:+.0f})" for t, c in errs))
        print(f"  largest error {max(abs(c['measured'] - t) for t, c in errs):.0f}; "
              f"mean |error| {st.mean(abs(c['measured'] - t) for t, c in errs):.1f}")
    (P.HERE / "mapping.json").write_text(json.dumps(mapping, indent=1) + "\n")


if __name__ == "__main__":
    main()
