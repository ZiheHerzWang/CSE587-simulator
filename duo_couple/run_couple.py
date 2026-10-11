"""Couple pilot on the GPU: the duo v2 engine, starting with the two as a couple of two weeks (user, 2026-10-10).

  --part sims    2 pairs x 2 seeds over three days (Sat-Mon); writes results/<run>/{llm_calls.jsonl, events.jsonl,
                 state.csv, transcript.md, versions.json} and results/report.md.

Every driver step is logged when it ends, so a job that times out is resubmitted and continues where it stopped.
"""
import argparse
import hashlib
import json
from pathlib import Path

import driver
import report
import sim
import world as W
from driver import Run, drive, hf_embed, hf_generate

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
SEEDS = (1, 2)


def versions():
    """Template and code hashes, sampling and model, logged with every result (C35)."""
    from run_pilot import MODEL_DIR
    code = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()[:12]
            for f in ("prompts.py", "sim.py", "world.py", "memory.py", "driver.py")}
    revision = (MODEL_DIR / ".cache/huggingface/download/config.json.metadata").read_text().split()[0]  # commit
    return {"code": code, "sampling": driver.SAMPLING, "model": str(MODEL_DIR), "revision": revision,
            "embedding": W.BGE_M3}


def jobs(part):
    return [(f"{pair}_s{seed}", sim.Sim(pair, seed)) for pair in W.PAIRS for seed in SEEDS]


def write(part, done):
    v = versions()
    for name, run in done:
        report.write_run(OUT / name, run.result)
        (OUT / name / "versions.json").write_text(json.dumps(v, indent=1))
    (OUT / "report.md").write_text(report.summarize([OUT / name for name, _ in done]))


def main(generate=None, embed=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=["sims"], default="sims")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    if generate is None:  # bge-m3 first (about 1 GB on GPU 0), so the character model takes what is left
        from run_pilot import load_model
        embed = hf_embed(W.BGE_M3, "cuda:0")
        generate = hf_generate(*load_model())
    named = jobs(args.part)
    runs = []
    for name, obj in named:
        (OUT / name).mkdir(parents=True, exist_ok=True)
        runs.append(Run(name, obj.run(), OUT / name / "llm_calls.jsonl"))
    drive(runs, generate, args.batch, embed)
    write(args.part, [(name, run) for (name, _), run in zip(named, runs)])
    print(f"[done] {args.part}: " + ", ".join(f"{r.name} {r.n} calls" for r in runs), flush=True)
    (OUT / f"{args.part}.DONE").write_text("done\n")  # tells relay_until_done.sh to stop resubmitting


if __name__ == "__main__":
    main()
