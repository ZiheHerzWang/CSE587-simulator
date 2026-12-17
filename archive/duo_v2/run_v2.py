"""Duo pilot v2 on the GPU (the town's clock, plans and memory; four days).

  --part sims    2 pairs x 3 seeds over days 1-4, plus a day-1 control per pair (no persona text, no speech
                 instruction); writes results/<run>/{llm_calls.jsonl, events.jsonl, state.csv, transcript.md,
                 versions.json} and results/report.md, results/blind_read.md, results/blind_key.json.
  --part probes  probes A, B and C (probes.py); writes results/probes/<A|B|C>.jsonl, results/probes/report.md, and
                 a copy named by the template hash in results/probe_reports/, so every version's report is kept (C35).

Every driver step is logged when it ends, so a job that times out is resubmitted and continues where it stopped.
"""
import argparse
import hashlib
import json
from pathlib import Path

import driver
import probes
import report
import sim
import world as W
from driver import Run, drive, hf_embed, hf_generate

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
SEEDS = (1, 2, 3)


def versions():
    """Template and code hashes, sampling and model, logged with every result (C35)."""
    from run_pilot import MODEL_DIR
    code = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()[:12]
            for f in ("prompts.py", "sim.py", "world.py", "memory.py", "probes.py", "driver.py")}
    revision = (MODEL_DIR / ".cache/huggingface/download/config.json.metadata").read_text().split()[0]  # commit
    return {"code": code, "sampling": driver.SAMPLING, "model": str(MODEL_DIR), "revision": revision,
            "embedding": W.BGE_M3}


def jobs(part):
    if part == "sims":
        out = [(f"{pair}_s{seed}", sim.Sim(pair, seed)) for pair in W.PAIRS for seed in SEEDS]
        return out + [(f"{pair}_control", sim.Sim(pair, 101, control=True)) for pair in W.PAIRS]
    return [(f"probes/{name}", probes.Probe(name)) for name in ("A", "B", "C")]


def write(part, done):
    v = versions()
    if part == "sims":
        for name, run in done:
            report.write_run(OUT / name, run.result)
            (OUT / name / "versions.json").write_text(json.dumps(v, indent=1))
        (OUT / "report.md").write_text(report.summarize([OUT / name for name, _ in done]))
        return
    for name, run in done:  # every result file first, so a report error cannot lose the others (analysis-7)
        with (OUT / f"{name}.jsonl").open("w") as f:
            f.writelines(json.dumps(r) + "\n" for r in run.result)
    lines = ["# Duo pilot probes", "", f"Versions: {json.dumps(v)}", ""]
    for name, run in done:
        lines += {"probes/A": probes.report_a, "probes/B": probes.report_b, "probes/C": probes.report_c}[name](run.result)
    text = "\n".join(lines) + "\n"
    (OUT / "probes" / "report.md").write_text(text)
    kept = OUT / "probe_reports"
    kept.mkdir(exist_ok=True)
    (kept / f"report_prompts-{v['code']['prompts.py']}_probes-{v['code']['probes.py']}.md").write_text(text)


def main(generate=None, embed=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=["sims", "probes"], required=True)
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
