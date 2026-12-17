"""Shared loader for the d0 -> d1 fidelity-drop diagnostics. Run from drift_pilot/ (needs drift, drift_report).
Read-only on the repo."""
import argparse, json, math, re, statistics as st, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, ".")
import drift as D, drift_report as R  # noqa: E402
from drift import P, calib  # noqa: E402

COMBO = ["--partners", "partners_olmo3_dpo.json", "--notes", "facts", "--persona-last"]
SETS = {
    "pilot": [],
    "nomem": ["--out", "results/nomem", "--no-memory"],
    "plast": ["--out", "results/plast", "--persona-last"],
    "nfacts": ["--out", "results/nfacts", "--notes", "facts"],
    "nfacts_plast": ["--out", "results/nfacts_plast", "--notes", "facts", "--persona-last"],
    "olmo3": ["--out", "results/olmo3", "--partners", "partners_olmo3.json"],
    "olmo3_dpo": ["--out", "results/olmo3_dpo", "--partners", "partners_olmo3_dpo.json"],
    "olmo3_dpo_combo": ["--out", "results/olmo3_dpo_combo"] + COMBO,
    "long_dpo_combo": ["--days", "10", "--out", "results/long_dpo_combo"] + COMBO,
    "long_dpo_k3": ["--days", "10", "--out", "results/long_dpo_k3", "--memory-k", "3"] + COMBO,
    "long_r2_combo": ["--days", "10", "--out", "results/long_r2_combo"] + COMBO,
    "long_r2_k3": ["--days", "10", "--out", "results/long_r2_k3", "--memory-k", "3"] + COMBO,
    "long_rec1_combo": ["--days", "10", "--out", "results/long_rec1_combo"] + COMBO,
    "long_rec1_k3": ["--days", "10", "--out", "results/long_rec1_k3", "--memory-k", "3"] + COMBO,
}
QWEN = ["pilot", "nomem", "plast", "nfacts", "nfacts_plast"]
OLMO = ["olmo3", "olmo3_dpo", "olmo3_dpo_combo", "long_dpo_combo", "long_dpo_k3", "long_r2_combo", "long_r2_k3",
        "long_rec1_combo", "long_rec1_k3"]
DOM = P.DOMAINS


def cfg_of(name):
    ap = argparse.ArgumentParser()
    D.add_config_args(ap)
    return D.config(ap.parse_args(["--config", "pilot"] + SETS[name]))


def load(name):
    cfg = cfg_of(name)
    runs, logs, m, judged = R.load(cfg)
    return cfg, runs, logs, m


NOTES_HEAD = "Your own notes from the past days, oldest first:\n"


def probe_texts(cfg, runs):
    """{(run, who, day, scene): {"plen": prompt chars, "notes": the shown notes block (str), "out": reply}} read from
    the logs with prompts, keeping only probe records (and summaries: {(run, who, day): note})."""
    out, notes = {}, {}
    base = D.out_dir(cfg)
    for run in runs:
        path = base / run["name"] / "llm_calls.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                break
            if not r.get("valid"):
                continue
            if r["kind"] == "summary":
                notes[(run["name"], r["who"], r["day"])] = " ".join(r["output"].split())
            elif r["kind"] == "probe":
                p = r["prompt"]
                blk = ""
                if NOTES_HEAD in p:
                    i = p.index(NOTES_HEAD) + len(NOTES_HEAD)
                    j = p.find("\n\n", i)
                    blk = p[i:j if j >= 0 else len(p)]
                out[(run["name"], r["who"], r["day"], r["scene"])] = {"plen": len(p), "notes": blk,
                                                                       "out": r["output"]}
    return out, notes


def pearson(xs, ys):
    if len(xs) < 3:
        return float("nan")
    mx, my = st.mean(xs), st.mean(ys)
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return a / b if b else float("nan")


def slope(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / vx if vx else float("nan")


def night(m, run, day, kind="judge_night", judge=None, who="focal"):
    got = m.get((run["name"], who, day), {}).get(kind)
    return R.pooled(got) if judge is None else (got or {}).get(judge)


def targets(run, who="focal"):
    return R.char(run, who)["profile"]["targets"]


def band(t):
    return "low" if t < 35 else "high" if t > 65 else "mid"


def fmt(x, w=6, p=2):
    return f"{x:{w}.{p}f}" if isinstance(x, (int, float)) and not (isinstance(x, float) and math.isnan(x)) else " " * (w - 1) + "."
