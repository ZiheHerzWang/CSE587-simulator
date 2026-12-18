"""Completion and integrity checks for run_plan2_all.sh (login node, CPU). Each check calls the pipeline's own
validation code (run.py status, audit.audit, the tokval gate line, provenance.verify_manifest, acts.validate,
probes.nonfinite_units, the recorded run configs); nothing here defines a looser pass rule.

  status <stage>              one line: state<TAB>done<TAB>total<TAB>message; state = complete | incomplete | failed
  freeze <dir> [--fast]       first call: write <dir>/fingerprint.json (code, inputs, model files incl. weights);
                              later calls: recompute and compare (--fast: code and inputs only); prints the fingerprint
  refreeze <dir>              keep the old fingerprint file under its own name, write a new one (explicit user step)
  record <stage> <dir> <jobs> write-once <dir>/state/<stage>.json with the stage's artifact hashes; later calls verify
  run-cpu <stage> <log>       run audit.py or report_a123.py with its output in <log>
Exit codes: 0 ran (read the state), 3 integrity or version mismatch (stop).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

import config

STAGES = ("qstory", "ipip", "audit", "tokval", "acts", "probes", "report")
EXPECTED = {"qstory": 760, "ipip": 780, "acts": 142, "probes": 220}  # the user's stage targets (2026-11-28)
REPORT_MUST = ("status: COMPLETE", "[decodability only] A1.", "A2 validation preview", "[decodability only] A3.",
               "Task 6b probe-effect check", "D3 verdict:", "acts self-check", "Limitations")
STATUS = re.compile(r"\[status\] \w+: (\d+) calls pending, (\d+) valid, (\d+) failed")


def phase_state(total, status_line, expected, exhausted_ok=False):
    """exhausted_ok (IPIP, user decision B of 2026-11-28): a call that used all its attempts without a valid answer
    is resolved, not a stop; done then counts valid + exhausted calls."""
    m = STATUS.search(status_line)
    if not m:
        return "failed", 0, expected, f"no status line: {status_line!r}"
    pending, valid, failed = map(int, m.groups())
    if total != expected:
        return "failed", valid, expected, f"plan has {total} calls, expected {expected}"
    if exhausted_ok:
        import config
        state = "complete" if pending == 0 and valid + failed == total else "incomplete"
        return state, valid + failed, total, (f"{valid} valid, {failed} without a complete answer after "
                                              f"{config.ATTEMPTS['ipip']} attempts, {pending} pending")
    if failed:
        return "failed", valid, total, f"{failed} calls failed every attempt"
    if pending == 0 and valid == total:
        return "complete", valid, total, "all calls valid"
    return "incomplete", valid, total, f"{pending} calls pending"


def run_phase_status(phase):
    """run.py's dry run: the same prompt and model guards as a real run, then its status line."""
    import contextlib
    import io
    import run
    run.set_cache_env()
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            run.PHASES[phase](True)
    except SystemExit as e:
        return "failed", 0, EXPECTED[phase], f"run.py stopped: {e}"
    text = out.getvalue()
    plan = re.search(rf"\[plan\] {phase}: (\d+) ", text)
    status = next((line for line in text.splitlines() if line.startswith("[status]")), "")
    return phase_state(int(plan.group(1)) if plan else -1, status, EXPECTED[phase], exhausted_ok=phase == "ipip")


def audit_state():
    import audit
    try:
        audit.audit(write=True)  # write-once: a rerun must reproduce results/audit.txt exactly
    except SystemExit as e:
        return "failed", 0, 1, f"audit stopped: {e}"
    return "complete", 1, 1, "no held-out wording leakage; results/audit.txt reproduced"


def tokval_state(out):
    import acts
    report = out / "report.txt"
    if not report.exists():
        return "incomplete", int((out / "samples.jsonl").exists()), 2, "report.txt not written yet"
    first = report.read_text().splitlines()[0]
    if not first.startswith("Token-reconstruction check (PLAN2 Task 1). Gate: PASS"):
        return "failed", 1, 2, f"tokval gate did not pass: {first}"
    try:
        acts.check_tokval_identity(report, config.OLMO)
    except SystemExit as e:
        return "failed", 2, 2, str(e)
    return "complete", 2, 2, "Gate: PASS"


def _runs(root):
    return sorted(p for p in root.glob("run_*") if (p / "config.json").exists()) if root.exists() else []


def _diff_keys(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def acts_state(root, plan_ids, current_config, validate):
    """current_config(stored) rebuilds the run config with this code (GPU name taken from the stored one);
    validate(run) is acts.validate on the stored arrays."""
    import acts
    import provenance
    total = len(plan_ids)
    runs = _runs(root)
    if not runs:
        return "incomplete", 0, total, "no acts run yet"
    if len(runs) > 1:
        return "failed", 0, total, f"several acts runs {[r.name for r in runs]}: versions would mix; the user decides"
    run = runs[0]
    done = len(set(plan_ids) & acts.done_chunks(run))
    stored = json.loads((run / "config.json").read_text())
    diff = _diff_keys(stored, current_config(stored))
    if diff:
        return "failed", done, total, f"{run.name}: config differs from the current code and inputs in {diff}"
    if not provenance.is_complete(run):
        return "incomplete", done, total, f"{run.name}: {done}/{total} chunks"
    try:
        manifest = provenance.verify_manifest(run)
    except SystemExit as e:
        return "failed", done, total, str(e)
    if manifest.get("chunks") != total or done != total:
        return "failed", done, total, f"manifest lists {manifest.get('chunks')} chunks, progress {done}, plan {total}"
    if not any(f.startswith("self_check_") and f.endswith(".json") for f in manifest["files"]):
        return "failed", done, total, "the manifest lists no batched-vs-single self-check record"
    bad = validate(run)
    if bad:
        return "failed", done, total, f"{len(bad)} validation problems, e.g. {bad[:3]}"
    return "complete", done, total, f"{run.name}: manifest, sha256, config and values verified"


def probes_state(root, acts_run, units, current_config, nonfinite):
    import provenance
    total = len(units)
    runs = _runs(root)
    if not runs:
        return "incomplete", 0, total, "no probes run yet"
    if len(runs) > 1:
        return "failed", 0, total, f"several probes runs {[r.name for r in runs]}: versions would mix; the user decides"
    run = runs[0]
    stored = json.loads((run / "config.json").read_text())
    if stored.get("acts_run") != acts_run:
        return "failed", 0, total, f"{run.name} was fitted on {stored.get('acts_run')}, not {acts_run}"
    diff = _diff_keys(stored, current_config(stored))
    if diff:
        return "failed", 0, total, f"{run.name}: config differs from the current code and inputs in {diff}"
    done = sum((run / "units" / f"{u['name']}.npz").exists() for u in units)
    if not provenance.is_complete(run):
        return "incomplete", done, total, f"{run.name}: {done}/{total} units"
    try:
        manifest = provenance.verify_manifest(run)
    except SystemExit as e:
        return "failed", done, total, str(e)
    missing = [u["name"] for u in units if f"units/{u['name']}.npz" not in manifest["files"]]
    if missing or done != total:
        return "failed", done, total, f"manifest misses units {missing[:3]}; {done}/{total} unit files"
    bad = nonfinite(run, units)
    if bad:
        return "failed", done, total, f"non-finite values in {bad[:5]}"
    return "complete", done, total, f"{run.name}: manifest, sha256, config and values verified"


def report_problems(out, stem, acts_run, probes_run):
    text = (out / f"report_a123_{stem}.txt").read_text()
    probs = [f"missing {m!r}" for m in REPORT_MUST + (f"inputs: acts {acts_run}, probes {probes_run}",) if m not in text]
    if "INCOMPLETE" in text:
        probs.append("the report says INCOMPLETE")
    for name in (f"a1_metrics_{stem}.tsv", f"tokval_probe_effect_{stem}.tsv"):
        p = out / name
        if not p.exists() or len(p.read_text().splitlines()) < 2:
            probs.append(f"{name} missing or empty")
    fig = out / f"fig_a1_layers_{stem}.png"
    if not fig.exists() or fig.stat().st_size == 0:
        probs.append(f"{fig.name} missing or empty")
    return probs


def report_state(out, acts_run, probes_run):
    """complete if one report for this probes run (and acts run) has every expected part."""
    stems = sorted((p.stem[len("report_a123_"):] for p in out.glob(f"report_a123_{probes_run}_*.txt")),
                   key=lambda s: int(s.rsplit("_", 1)[1])) if out.exists() else []
    last = None
    for stem in reversed(stems):
        probs = report_problems(out, stem, acts_run, probes_run)
        if not probs:
            return "complete", 1, 1, f"report_a123_{stem}.txt and its tables and figure"
        last = last or f"report_a123_{stem}.txt: {probs[:3]}"
    return "incomplete", 0, 1, last or "no report for this probes run yet"


# ---------- fingerprint, records

def fingerprint_files():
    import splits  # noqa: F401  (puts bigfive_pilot, where prompts.py lives, on sys.path)
    import prompts as P
    here = config.HERE
    code = sorted(p for p in here.glob("*.py") if not p.name.startswith("test_") and p.name not in ("conftest.py", "testutil.py"))
    code += sorted(here.glob("*.slurm")) + [here / "run_plan2_all.sh", P.HERE / "prompts.py", P.HERE / "calib.py"]
    inputs = [P.HERE / f for f in ("profiles_pull.json", "train/profiles_train.json", "train/targets.json", "scenes.json",
                                   "scenes_train.json", "scenes_heldout.json", "profiles_gate.json", "data/ipip50.json")]
    inputs += sorted(P.PARAGRAPH_DIR.glob("[OCEAN].json")) + sorted(P.PARAGRAPH_V2.glob("[OCEAN].json"))
    inputs += [config.RESULTS / f for f in ("scenes_olmo.jsonl", "reply_qwen.jsonl", "a0_story_olmo.jsonl")]
    return code, inputs


def fingerprint(code, inputs, models):
    import provenance
    return {"code": {str(p): provenance.sha256_file(p) for p in code},
            "inputs": {str(p): provenance.sha256_file(p) for p in inputs}, "models": models}


def real_fingerprint(fast=False):
    import provenance
    code, inputs = fingerprint_files()
    models = {} if fast else {
        "olmo3": provenance.model_identity(config.OLMO, config.REVISIONS["olmo3"], weights=True),
        "qwen": provenance.model_identity(config.QWEN, config.REVISIONS["qwen"], weights=True)}
    return fingerprint(code, inputs, models)


def fp_id(fp):
    import provenance
    return provenance.config_hash(fp)[:16]


def diff(a, b, parts=("code", "inputs", "models")):
    return sorted(k for part in parts for k in set(a.get(part, {})) | set(b.get(part, {}))
                  if a.get(part, {}).get(k) != b.get(part, {}).get(k))


def freeze(d, make, fast=False):
    d = Path(d)
    path = d / "fingerprint.json"
    now = make()
    if not path.exists():
        d.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(now | {"id": fp_id(now)}, indent=1, sort_keys=True) + "\n")
        return fp_id(now)
    old = json.loads(path.read_text())
    changed = diff(old, now, ("code", "inputs") if fast else ("code", "inputs", "models"))
    if changed:
        sys.exit(f"code, inputs or model files changed since the freeze ({old['id']}): {changed[:8]}")
    return old["id"]


def refreeze(d, make):
    import time
    d = Path(d)
    old = json.loads((d / "fingerprint.json").read_text())
    (d / "fingerprint.json").rename(d / f"fingerprint_{old['id']}_{time.strftime('%Y%m%d-%H%M%S')}.json")
    return freeze(d, make)


def record(d, stage, artifacts, fp, jobs):
    import provenance
    import time
    path = Path(d) / "state" / f"{stage}.json"
    now = {str(p): provenance.sha256_file(p) for p in artifacts}
    if path.exists():
        old = json.loads(path.read_text())
        changed = sorted(k for k in set(old["artifacts"]) | set(now) if old["artifacts"].get(k) != now.get(k))
        if changed:
            sys.exit(f"{stage}: artifacts changed since they were recorded complete: {changed}")
        return old
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"stage": stage, "fingerprint": fp, "jobs": [j for j in jobs.split(",") if j],
           "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "artifacts": now}
    path.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


# ---------- the real stages

def complete_acts_run():
    import provenance
    runs = [r for r in _runs(config.RESULTS / "acts") if provenance.is_complete(r)]
    return runs[0] if len(runs) == 1 else None


def complete_probes_run():
    import provenance
    runs = [r for r in _runs(config.RESULTS / "probes") if provenance.is_complete(r)]
    return runs[0] if len(runs) == 1 else None


def acts_plan():
    """Sequences, plan chunk ids and index lines exactly as acts.main builds them."""
    import acts
    import calib
    import prompts as P
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(config.OLMO)
    acting, prof = acts.plan_rows()
    seqs = acts.build_sequences(tok, acting, prof, calib.load_records(config.RESULTS / "scenes_olmo.jsonl"),
                                P.load_paragraphs())
    return tok, seqs, [cid for cid, _ in acts.chunks(seqs)], acts.index_lines(acting, prof, seqs)


def status(stage):
    import run
    run.set_cache_env()
    if stage in ("qstory", "ipip"):
        return run_phase_status(stage)
    if stage == "audit":
        return audit_state()
    if stage == "tokval":
        return tokval_state(config.RESULTS / "tokval")
    if stage == "acts":
        import acts
        tok, seqs, plan_ids, lines = acts_plan()
        if len(plan_ids) != EXPECTED["acts"]:
            return "failed", 0, EXPECTED["acts"], f"plan has {len(plan_ids)} chunks, expected {EXPECTED['acts']}"
        validate = lambda r: acts.validate({n: np.load(r / f"{n}.npy", mmap_mode="r") for n in
                                            json.loads((r / "manifest.json").read_text())["shapes"]}, seqs)
        return acts_state(config.RESULTS / "acts", plan_ids, lambda s: acts.run_config(tok, seqs, lines, s["gpu"]),
                          validate)
    acts_run = complete_acts_run()
    if acts_run is None:
        return "failed", 0, 1, "no single COMPLETE acts run"
    if stage == "probes":
        import probes
        shapes = json.loads((acts_run / "manifest.json").read_text())["shapes"]
        units = probes.unit_list(shapes["reading_dp"][1], shapes["reading_pend"][2])
        if len(units) != EXPECTED["probes"]:
            return "failed", 0, EXPECTED["probes"], f"{len(units)} units planned, expected {EXPECTED['probes']}"
        return probes_state(config.RESULTS / "probes", acts_run.name, units,
                            lambda s: probes.run_config(acts_run, s["device"]), probes.nonfinite_units)
    probes_run = complete_probes_run()
    if probes_run is None:
        return "failed", 0, 1, "no single COMPLETE probes run"
    return report_state(config.RESULTS / "reports", acts_run.name, probes_run.name)


def artifacts(stage):
    r = config.RESULTS
    if stage in ("qstory", "ipip"):
        import run
        return [run.OUT[stage]]
    if stage == "audit":
        return [r / "audit.txt"]
    if stage == "tokval":
        return [r / "tokval" / f for f in ("samples.jsonl", "gen_meta.json", "metrics.jsonl", "states.npz", "report.txt")]
    if stage in ("acts", "probes"):
        run = complete_acts_run() if stage == "acts" else complete_probes_run()
        return [run / "config.json", run / "manifest.json"]
    acts_run, probes_run = complete_acts_run(), complete_probes_run()
    _, _, _, msg = report_state(r / "reports", acts_run.name, probes_run.name)
    stem = msg.split()[0][len("report_a123_"):-len(".txt")]
    return [r / "reports" / f for f in (f"report_a123_{stem}.txt", f"a1_metrics_{stem}.tsv",
                                         f"tokval_probe_effect_{stem}.tsv", f"fig_a1_layers_{stem}.png")]


def run_cpu(stage, log):
    import os
    import subprocess
    script = {"audit": "audit.py", "report": "report_a123.py"}[stage]
    env = os.environ | {v: "4" for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    with open(log, "a") as f:  # login node: a lower priority and few threads (1,000 threads per user)
        return subprocess.run(["nice", "-n", "10", sys.executable, "-u", script], cwd=config.HERE, stdout=f,
                              stderr=subprocess.STDOUT, env=env).returncode


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "status":
        print("\t".join(str(x) for x in status(args[0])).replace("\n", " "))
    elif cmd == "freeze":
        print(freeze(args[0], lambda: real_fingerprint(fast="--fast" in args), fast="--fast" in args))
    elif cmd == "refreeze":
        print(refreeze(args[0], real_fingerprint))
    elif cmd == "record":
        fp = json.loads((Path(args[1]) / "fingerprint.json").read_text())["id"]
        record(args[1], args[0], artifacts(args[0]), fp, args[2] if len(args) > 2 else "")
    elif cmd == "run-cpu":
        sys.exit(run_cpu(args[0], args[1]))
    else:
        sys.exit(f"unknown command {cmd}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        if isinstance(e.code, str):  # an integrity or version stop: message on stderr, exit 3
            print(e.code, file=sys.stderr)
            sys.exit(3)
        raise
