"""relay_check.py: the completion and integrity checks behind run_plan2_all.sh. Every check here runs on files in
pytest's tmp directory or on pure inputs; nothing reads or writes results/."""
import json

import numpy as np
import pytest

import relay_check as RC


# ---------- qstory / ipip: run.py's own status line

def test_phase_state_complete():
    assert RC.phase_state(760, "[status] qstory: 0 calls pending, 760 valid, 0 failed", 760)[:3] == ("complete", 760, 760)


def test_phase_state_pending_counts_valid_calls():
    assert RC.phase_state(780, "[status] ipip: 300 calls pending, 480 valid, 0 failed", 780)[:3] == ("incomplete", 480, 780)


def test_phase_state_failed_calls_stop():
    assert RC.phase_state(760, "[status] qstory: 0 calls pending, 758 valid, 2 failed", 760)[0] == "failed"


def test_phase_state_unexpected_count_stops():
    state, _, _, msg = RC.phase_state(759, "[status] qstory: 0 calls pending, 759 valid, 0 failed", 760)
    assert state == "failed" and "760" in msg


# ---------- tokval

def tokval_report(path, verdict="PASS"):
    import config
    import provenance
    h = lambda f: provenance.sha256_file(config.OLMO / f)[:16]
    path.write_text(f"Token-reconstruction check (PLAN2 Task 1). Gate: {verdict}\nmodel x@y; tokenizer.json "
                    f"{h('tokenizer.json')}; chat_template.jinja {h('chat_template.jinja')}; {{}}\n")


def test_tokval_state(tmp_path):
    assert RC.tokval_state(tmp_path)[:3] == ("incomplete", 0, 2)
    (tmp_path / "samples.jsonl").write_text("{}\n")
    assert RC.tokval_state(tmp_path)[:3] == ("incomplete", 1, 2)
    tokval_report(tmp_path / "report.txt")
    assert RC.tokval_state(tmp_path)[:3] == ("complete", 2, 2)


def test_tokval_fail_stops(tmp_path):
    tokval_report(tmp_path / "report.txt", "FAIL (failed: reply ids)")
    assert RC.tokval_state(tmp_path)[0] == "failed"


def test_tokval_other_tokenizer_stops(tmp_path):
    tokval_report(tmp_path / "report.txt")
    (tmp_path / "report.txt").write_text((tmp_path / "report.txt").read_text().replace("tokenizer.json ", "tokenizer.json 0"))
    assert RC.tokval_state(tmp_path)[0] == "failed"


# ---------- acts and probes run directories

def fake_run(root, name, cfg, files=("a.npy",), complete=True):
    import provenance
    run = root / name
    provenance.begin(run, cfg)
    for f in files:
        (run / f).write_bytes(f.encode())
    if complete:
        provenance.finish(run, {"status": "COMPLETE", "chunks": 2, "shapes": {"a": [3]},
                                "files": {f: provenance.sha256_file(run / f) for f in files}})
    return run


def test_acts_state_no_run(tmp_path):
    assert RC.acts_state(tmp_path, ["acting/0", "acting/1"], lambda s: s, lambda r: [])[:3] == ("incomplete", 0, 2)


def test_acts_state_counts_done_chunks(tmp_path):
    import acts
    run = fake_run(tmp_path, "run_x", {"k": 1}, complete=False)
    acts.mark_done(run, "acting/0")
    acts.mark_done(run, "acting/9")  # not in the plan: must not count
    assert RC.acts_state(tmp_path, ["acting/0", "acting/1"], lambda s: s, lambda r: [])[:3] == ("incomplete", 1, 2)


def test_acts_state_complete_and_checked(tmp_path):
    import acts
    run = fake_run(tmp_path, "run_x", {"k": 1}, files=("a.npy", "self_check_1.json", "self_check_1.npz"))
    for c in ("acting/0", "acting/1"):
        acts.mark_done(run, c)
    assert RC.acts_state(tmp_path, ["acting/0", "acting/1"], lambda s: s, lambda r: [])[:3] == ("complete", 2, 2)
    assert RC.acts_state(tmp_path, ["acting/0", "acting/1"], lambda s: s, lambda r: ["a holds NaN"])[0] == "failed"
    assert RC.acts_state(tmp_path, ["acting/0", "acting/1"], lambda s: s | {"k": 2}, lambda r: [])[0] == "failed"


def test_acts_state_needs_self_check_record(tmp_path):
    import acts
    run = fake_run(tmp_path, "run_x", {"k": 1})
    for c in ("acting/0", "acting/1"):
        acts.mark_done(run, c)
    assert RC.acts_state(tmp_path, ["acting/0", "acting/1"], lambda s: s, lambda r: [])[0] == "failed"


def test_acts_state_tampered_file_fails(tmp_path):
    import acts
    run = fake_run(tmp_path, "run_x", {"k": 1}, files=("a.npy", "self_check_1.json", "self_check_1.npz"))
    for c in ("acting/0", "acting/1"):
        acts.mark_done(run, c)
    (run / "a.npy").write_bytes(b"edited")
    assert RC.acts_state(tmp_path, ["acting/0", "acting/1"], lambda s: s, lambda r: [])[0] == "failed"


def test_two_runs_are_a_version_mix(tmp_path):
    fake_run(tmp_path, "run_x", {"k": 1})
    fake_run(tmp_path, "run_y", {"k": 2})
    assert RC.acts_state(tmp_path, ["acting/0", "acting/1"], lambda s: s, lambda r: [])[0] == "failed"


def test_probes_state(tmp_path):
    units = [{"name": "u0"}, {"name": "u1"}]
    import provenance
    run = tmp_path / "run_p"
    provenance.begin(run, {"acts_run": "run_a", "device": "gpu"})
    (run / "units").mkdir()
    np.savez(run / "units" / "u0.npz", x=np.ones(2))
    assert RC.probes_state(tmp_path, "run_a", units, lambda s: s, lambda r, u: [])[:3] == ("incomplete", 1, 2)
    assert RC.probes_state(tmp_path, "run_other", units, lambda s: s, lambda r, u: [])[0] == "failed"
    np.savez(run / "units" / "u1.npz", x=np.ones(2))
    files = ["units/u0.npz", "units/u1.npz"]
    provenance.finish(run, {"status": "COMPLETE", "files": {f: provenance.sha256_file(run / f) for f in files}})
    assert RC.probes_state(tmp_path, "run_a", units, lambda s: s, lambda r, u: [])[:3] == ("complete", 2, 2)
    assert RC.probes_state(tmp_path, "run_a", units, lambda s: s, lambda r, u: ["u1"])[0] == "failed"


# ---------- report

def fake_report(out, acts_run="run_a", probes_run="run_p", k=1, drop=None, extra=""):
    stem = f"{probes_run}_{k}"
    text = "\n".join(line for line in [
        "PLAN2 report A1-A3.", "status: COMPLETE", f"inputs: acts {acts_run}, probes {probes_run}; tokval",
        "[decodability only] A1. Best layer", "A2 validation preview", "[decodability only] A3. Default",
        "Task 6b probe-effect check", "  D3 verdict: PASS", "acts self-check (batched vs single)", "Limitations (all"]
        if line != drop) + extra + "\n"
    out.mkdir(exist_ok=True)
    (out / f"report_a123_{stem}.txt").write_text(text)
    for name in (f"a1_metrics_{stem}.tsv", f"tokval_probe_effect_{stem}.tsv"):
        (out / name).write_text("h\n1\n")
    (out / f"fig_a1_layers_{stem}.png").write_bytes(b"png")
    return stem


def test_report_state(tmp_path):
    assert RC.report_state(tmp_path, "run_a", "run_p")[:3] == ("incomplete", 0, 1)
    fake_report(tmp_path)
    assert RC.report_state(tmp_path, "run_a", "run_p")[:3] == ("complete", 1, 1)
    assert RC.report_state(tmp_path, "run_b", "run_p")[0] == "incomplete"  # another acts run: not this report


def test_report_state_missing_parts(tmp_path):
    fake_report(tmp_path, drop="acts self-check (batched vs single)")
    assert RC.report_state(tmp_path, "run_a", "run_p")[0] == "incomplete"
    fake_report(tmp_path, k=2, extra="\n  INCOMPLETE: the acts run has no self-check record")
    assert RC.report_state(tmp_path, "run_a", "run_p")[0] == "incomplete"
    stem = fake_report(tmp_path, k=3)
    (tmp_path / f"fig_a1_layers_{stem}.png").write_bytes(b"")
    assert RC.report_state(tmp_path, "run_a", "run_p")[0] == "incomplete"
    fake_report(tmp_path, k=4)
    assert RC.report_state(tmp_path, "run_a", "run_p")[:3] == ("complete", 1, 1)


# ---------- audit (the real audit code, writing into a tmp results folder)

def test_audit_state(tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    assert RC.audit_state()[0] == "complete" and (tmp_path / "audit.txt").exists()
    assert RC.audit_state()[0] == "complete"  # a rerun reproduces the same text
    (tmp_path / "audit.txt").write_text("edited\n")
    assert RC.audit_state()[0] == "failed"


# ---------- fingerprint and stage records

def test_fingerprint_detects_changes(tmp_path):
    a, b = tmp_path / "a.py", tmp_path / "b.json"
    a.write_text("x")
    b.write_text("{}")
    fp = RC.fingerprint([a], [b], {})
    assert RC.fingerprint([a], [b], {}) == fp
    a.write_text("y")
    assert RC.diff(fp, RC.fingerprint([a], [b], {})) == [str(a)]


def test_freeze_is_write_once_and_verified(tmp_path):
    a = tmp_path / "a.py"
    a.write_text("x")
    d = tmp_path / "relay"
    make = lambda: RC.fingerprint([a], [], {})
    fp = RC.freeze(d, make)
    assert len(fp) == 16 and RC.freeze(d, make) == fp
    a.write_text("y")
    with pytest.raises(SystemExit):
        RC.freeze(d, make)


def test_fast_verify_skips_models(tmp_path):
    a = tmp_path / "a.py"
    a.write_text("x")
    d = tmp_path / "relay"
    fp = RC.freeze(d, lambda: RC.fingerprint([a], [], {"m": {"files": {"w": "1"}}}))
    assert RC.freeze(d, lambda: RC.fingerprint([a], [], {}), fast=True) == fp


def test_refreeze_keeps_the_old_fingerprint(tmp_path):
    a = tmp_path / "a.py"
    a.write_text("x")
    d = tmp_path / "relay"
    old = RC.freeze(d, lambda: RC.fingerprint([a], [], {}))
    a.write_text("y")
    new = RC.refreeze(d, lambda: RC.fingerprint([a], [], {}))
    assert new != old and any(old in p.name for p in d.glob("fingerprint_*.json"))
    assert RC.freeze(d, lambda: RC.fingerprint([a], [], {})) == new


def test_real_fingerprint_lists(tmp_path):
    code, inputs = RC.fingerprint_files()
    names = {p.name for p in code}
    assert {"probes.py", "acts.py", "tokval.py", "relay_check.py", "run_plan2_all.sh", "probes.slurm",
            "prompts.py", "calib.py"} <= names
    assert not any(n.startswith("test_") or n in ("conftest.py", "testutil.py") for n in names)
    assert {"scenes_olmo.jsonl", "reply_qwen.jsonl", "targets.json", "ipip50.json"} <= {p.name for p in inputs}


def test_record_is_write_once_and_detects_edits(tmp_path):
    f = tmp_path / "out.jsonl"
    f.write_text("1\n")
    d = tmp_path / "relay"
    RC.record(d, "qstory", [f], "fp1", "111")
    RC.record(d, "qstory", [f], "fp1", "111")  # same artifacts: fine
    f.write_text("2\n")
    with pytest.raises(SystemExit):
        RC.record(d, "qstory", [f], "fp1", "111")
    assert json.loads((d / "state" / "qstory.json").read_text())["fingerprint"] == "fp1"


def test_cli_works_in_a_fresh_process():
    """The relay calls relay_check.py as its own process; imports must not depend on what pytest loaded first."""
    import subprocess
    import sys
    code = "import relay_check as RC; c, i = RC.fingerprint_files(); print(len(c), len(i))"
    r = subprocess.run([sys.executable, "-c", code], cwd=RC.config.HERE, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-500:]
    r = subprocess.run([sys.executable, "relay_check.py", "status", "tokval"], cwd=RC.config.HERE, capture_output=True,
                       text=True)
    assert r.returncode == 0 and r.stdout.split("\t")[0] in ("incomplete", "complete", "failed"), r.stderr[-500:]


def test_ipip_complete_when_every_profile_is_valid_or_exhausted():
    st = RC.phase_state(780, "[status] ipip: 0 calls pending, 777 valid, 3 failed", 780, exhausted_ok=True)
    assert st[:3] == ("complete", 780, 780) and "3 without a complete answer after 6 attempts" in st[3]
    st = RC.phase_state(780, "[status] ipip: 71 calls pending, 709 valid, 0 failed", 780, exhausted_ok=True)
    assert st[:3] == ("incomplete", 709, 780)
    assert RC.phase_state(760, "[status] qstory: 0 calls pending, 758 valid, 2 failed", 760)[0] == "failed"


def ipip_records(path, bad_attempts, open_=()):
    """Records for the real 780 IPIP jobs: profile k gets bad_attempts.get(k, 0) invalid attempts, then a valid
    answer, unless all 6 were used or k is in open_ (its next attempt is still due)."""
    import splits
    import prompts as P
    jobs = splits.all_ipip_jobs(P.load_paragraphs(), P.load_instrument("ipip50"))
    good = "\n".join(f"Q{n}: 3" for n in range(1, 51))
    rows = []
    for k, j in enumerate(jobs):
        n_bad = bad_attempts.get(k, 0)
        base = {"id": j["id"], "kind": "ipip50", "profile": j["profile"], "model": "olmo3/vllm", "prompt": j["prompt"]}
        rows += [base | {"attempt": a, "valid": False, "output": "Q1: 3"} for a in range(1, n_bad + 1)]
        if n_bad < 6 and k not in open_:
            rows.append(base | {"attempt": n_bad + 1, "valid": True, "output": good})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_ipip_stage_passes_after_the_sixth_failure(tmp_path, monkeypatch):
    """The relay may go on to audit only when every profile is valid or has used all 6 attempts."""
    import run
    monkeypatch.setitem(run.OUT, "ipip", tmp_path / "ipip.jsonl")
    ipip_records(tmp_path / "ipip.jsonl", {0: 6, 1: 6, 2: 6, 3: 4})
    assert RC.run_phase_status("ipip")[:3] == ("complete", 780, 780)
    ipip_records(tmp_path / "ipip.jsonl", {0: 6, 1: 5}, open_={1})  # profile 1 still has its 6th attempt
    assert RC.run_phase_status("ipip")[:3] == ("incomplete", 779, 780)
