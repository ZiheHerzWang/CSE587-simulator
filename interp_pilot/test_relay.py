"""run_plan2_all.sh against a simulated cluster. Fake sbatch/squeue/sacct and a fake relay_check live in pytest's
tmp directory; the relay runs in test mode (RELAY_TEST=1) with its own state folder, so nothing here can submit a
job or touch results/ or relay/."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
RELAY = HERE / "run_plan2_all.sh"
FP = "f" * 16
TOTALS = {"qstory": 760, "ipip": 780, "audit": 1, "tokval": 2, "acts": 142, "probes": 220, "report": 1}
NAMES = {"judge.slurm": "ip_judge", "gen.slurm": "ip_gen", "tokval.slurm": "ip_tokval", "acts.slurm": "ip_acts",
         "probes.slurm": "ip_probes"}

FAKE = textwrap.dedent('''\
    import json, os, sys
    from pathlib import Path
    SIM = Path(os.environ["RELAY_SIM"])
    sim = json.loads(SIM.read_text())
    def save():
        SIM.write_text(json.dumps(sim))
    def log(name, line):
        with open(SIM.parent / name, "a") as f:
            f.write(line + "\\n")
    tool, args = Path(sys.argv[0]).name, sys.argv[1:]
    jobs = SIM.parent / "jobs"
    if tool == "sbatch":
        script = Path(args[-1]).name
        stage = {"judge.slurm": "qstory", "gen.slurm": "ipip"}.get(script, script.split(".")[0])
        out = sim["jobs"][stage].pop(0)
        if "sbatch_error" in out:
            save()
            print(out["sbatch_error"], file=sys.stderr)
            sys.exit(1)
        sim["next_id"] += 1
        jid = sim["next_id"]
        log("submits.log", f"{stage} {jid} PHASE={os.environ.get('PHASE', '-')}")
        (jobs / f"{jid}.json").write_text(json.dumps(out | {"stage": stage, "name": sim["names"][script],
                                                              "partition": sim["parts"][script]}))
        sim["submits"] = sim.get("submits", 0) + 1
        if sim.get("change_fp_after") == sim["submits"]:
            sim["fp"] = "e" * 16
        save()
        print(jid)
    elif tool == "squeue":
        for p in sorted(jobs.glob("*.json")):
            j = json.loads(p.read_text())
            if j.get("polls", 1) <= 0:
                continue
            print(f"{p.stem}|{j['name']}|{j['partition']}")
            j["polls"] = j.get("polls", 1) - 1
            if j["polls"] <= 0:  # the job ends: its effect becomes visible
                st = sim["stages"][j["stage"]]
                st["done"] = j.get("done", st["done"])
                if "fail" in j:
                    st["fail"] = j["fail"]
                save()
            p.write_text(json.dumps(j))
    elif tool == "sacct":
        jid = args[args.index("-j") + 1]
        print(json.loads((jobs / f"{jid}.json").read_text()).get("slurm", "COMPLETED") + "|0:0")
    else:  # relay_check
        cmd = args[0]
        log("checks.log", " ".join(args))
        if cmd == "status":
            st = sim["stages"][args[1]]
            state = "failed" if st.get("fail") else "complete" if st["done"] == st["total"] else "incomplete"
            print(f"{state}\\t{st['done']}\\t{st['total']}\\t{st.get('fail') or 'fake'}")
        elif cmd == "freeze":
            f = Path(args[1]) / "fingerprint.json"
            if f.exists() and json.loads(f.read_text())["id"] != sim["fp"]:
                print("code, inputs or model files changed since the freeze", file=sys.stderr)
                sys.exit(3)
            Path(args[1]).mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"id": sim["fp"]}))
            print(sim["fp"])
        elif cmd == "record":
            if sim.get("record_fail") == args[1]:
                print(f"{args[1]}: artifacts changed since they were recorded complete", file=sys.stderr)
                sys.exit(3)
            d = Path(args[2]) / "state"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{args[1]}.json").write_text(json.dumps({"jobs": args[3] if len(args) > 3 else ""}))
        elif cmd == "run-cpu":
            out = sim["cpu"][args[1]]
            Path(args[2]).write_text("fake output\\n")
            log("cpu.log", args[1])
            sim["stages"][args[1]]["done"] = out["done"]
            save()
            sys.exit(out["rc"])
''')


def make_sim(tmp, **over):
    sim = {"fp": FP, "next_id": 1000, "names": NAMES,
           "parts": {s: subprocess.run(["sed", "-n", "s/^#SBATCH --partition=//p", HERE / s], capture_output=True,
                                       text=True).stdout.strip() for s in NAMES},
           "stages": {s: {"done": 0, "total": t} for s, t in TOTALS.items()},
           "jobs": {"qstory": [{"slurm": "COMPLETED", "done": 760}], "ipip": [{"slurm": "COMPLETED", "done": 780}],
                    "tokval": [{"slurm": "COMPLETED", "done": 2}],
                    "acts": [{"slurm": "TIMEOUT", "done": 80}, {"slurm": "COMPLETED", "done": 142}],
                    "probes": [{"slurm": "COMPLETED", "done": 120}, {"slurm": "COMPLETED", "done": 220}]},
           "cpu": {"audit": {"rc": 0, "done": 1}, "report": {"rc": 0, "done": 1}}}
    for k, v in over.items():
        if k in ("jobs", "stages", "cpu"):
            sim[k] |= v
        else:
            sim[k] = v
    (tmp / "jobs").mkdir(exist_ok=True)
    for j in sim.pop("preexisting", []):
        (tmp / "jobs" / f"{j['id']}.json").write_text(json.dumps(j))
    (tmp / "sim.json").write_text(json.dumps(sim))
    bin_ = tmp / "bin"
    bin_.mkdir(exist_ok=True)
    for tool in ("sbatch", "squeue", "sacct", "relay_check"):
        (bin_ / tool).write_text(f"#!{sys.executable}\n" + FAKE)
        (bin_ / tool).chmod(0o755)
    return tmp


def relay(tmp, *args, test_mode=True, extra_env=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("RELAY_") and k != "PHASE"}
    env |= {"RELAY_SIM": str(tmp / "sim.json"), "RELAY_DIR": str(tmp / "relay"), "RELAY_POLL": "0",
            "RELAY_CHECK": str(tmp / "bin" / "relay_check"), "RELAY_SBATCH": str(tmp / "bin" / "sbatch"),
            "RELAY_SQUEUE": str(tmp / "bin" / "squeue"), "RELAY_SACCT": str(tmp / "bin" / "sacct")}
    if test_mode:
        env["RELAY_TEST"] = "1"
    env |= extra_env or {}
    return subprocess.run(["bash", str(RELAY), *args], env=env, capture_output=True, text=True, timeout=120)


def lines(tmp, name):
    p = tmp / name
    return p.read_text().splitlines() if p.exists() else []


def submits(tmp):
    return [line.split()[0] for line in lines(tmp, "submits.log")]


def events(tmp):
    rows = [line.split("\t") for line in lines(tmp, "relay/events.tsv")]
    return [dict(zip(rows[0], r)) for r in rows[1:]]


def test_normal_order_pauses_before_probes(tmp_path):
    make_sim(tmp_path)
    r = relay(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert submits(tmp_path) == ["qstory", "ipip", "tokval", "acts", "acts"]
    assert lines(tmp_path, "cpu.log") == ["audit"]
    phases = [line.split()[2] for line in lines(tmp_path, "submits.log")]
    assert phases == ["PHASE=qstory", "PHASE=ipip", "PHASE=-", "PHASE=-", "PHASE=-"]
    ev = events(tmp_path)
    assert ev[-1]["stage"] == "probes" and ev[-1]["event"] == "gate" and FP in ev[-1]["message"]
    done = [e["stage"] for e in ev if e["event"] == "complete"]
    assert done == ["qstory", "ipip", "audit", "tokval", "acts"]
    assert {e["job"] for e in ev if e["event"] == "job_end"} == {"1001", "1002", "1003", "1004", "1005"}


def test_resume_probes_with_fingerprint_finishes_without_recomputing(tmp_path):
    make_sim(tmp_path)
    assert relay(tmp_path).returncode == 0
    r = relay(tmp_path, "--resume-probes", FP)
    assert r.returncode == 0, r.stdout + r.stderr
    assert submits(tmp_path) == ["qstory", "ipip", "tokval", "acts", "acts", "probes", "probes"]
    assert lines(tmp_path, "cpu.log") == ["audit", "report"]
    assert events(tmp_path)[-1]["event"] == "done"


def test_wrong_authorization_refused(tmp_path):
    make_sim(tmp_path)
    r = relay(tmp_path, "--resume-probes", "0" * 16)
    assert r.returncode == 1 and "probes" not in submits(tmp_path)
    assert "authoriz" in events(tmp_path)[-1]["message"]


def test_stale_authorization_after_code_change_refused(tmp_path):
    make_sim(tmp_path)
    assert relay(tmp_path).returncode == 0
    sim = json.loads((tmp_path / "sim.json").read_text())
    sim["fp"] = "e" * 16  # the code changed after the audit
    (tmp_path / "sim.json").write_text(json.dumps(sim))
    r = relay(tmp_path, "--resume-probes", FP)
    assert r.returncode == 1 and "probes" not in submits(tmp_path)


def test_timeouts_resume_from_progress(tmp_path):
    make_sim(tmp_path, jobs={"acts": [{"slurm": "TIMEOUT", "done": 40}, {"slurm": "TIMEOUT", "done": 90},
                                      {"slurm": "COMPLETED", "done": 142}]})
    assert relay(tmp_path).returncode == 0
    assert submits(tmp_path).count("acts") == 3


def test_two_submissions_without_progress_stop(tmp_path):
    make_sim(tmp_path, jobs={"acts": [{"slurm": "TIMEOUT", "done": 50}, {"slurm": "TIMEOUT", "done": 50},
                                      {"slurm": "TIMEOUT", "done": 50}, {"slurm": "COMPLETED", "done": 142}]})
    r = relay(tmp_path)
    assert r.returncode == 1 and submits(tmp_path).count("acts") == 3
    assert "without progress" in events(tmp_path)[-1]["message"]


@pytest.mark.parametrize("state", ["FAILED", "OUT_OF_MEMORY", "CANCELLED"])
def test_failed_job_stops_without_retry(tmp_path, state):
    make_sim(tmp_path, jobs={"acts": [{"slurm": state, "done": 10}, {"slurm": "COMPLETED", "done": 142}]})
    r = relay(tmp_path)
    assert r.returncode == 1 and submits(tmp_path).count("acts") == 1
    assert state in events(tmp_path)[-1]["message"]


def test_integrity_failure_stops(tmp_path):
    make_sim(tmp_path, jobs={"acts": [{"slurm": "COMPLETED", "done": 142, "fail": "a.npy differs from its manifest hash"}]})
    r = relay(tmp_path)
    assert r.returncode == 1 and "manifest hash" in events(tmp_path)[-1]["message"]
    assert not any(e["stage"] == "acts" and e["event"] == "complete" for e in events(tmp_path))


def test_tokval_gate_fail_stops_before_acts(tmp_path):
    make_sim(tmp_path, jobs={"tokval": [{"slurm": "COMPLETED", "done": 2, "fail": "tokval gate did not pass"}]})
    r = relay(tmp_path)
    assert r.returncode == 1 and "acts" not in submits(tmp_path)


def test_audit_failure_stops(tmp_path):
    make_sim(tmp_path, cpu={"audit": {"rc": 1, "done": 0}})
    r = relay(tmp_path)
    assert r.returncode == 1 and "tokval" not in submits(tmp_path)


def test_changed_artifacts_stop(tmp_path):
    make_sim(tmp_path, record_fail="ipip")
    r = relay(tmp_path)
    assert r.returncode == 1 and "audit" not in lines(tmp_path, "cpu.log")


def test_waits_for_a_queued_job_instead_of_duplicating(tmp_path):
    make_sim(tmp_path, preexisting=[{"id": 999, "name": "ip_judge", "partition": "gpuA40x4-interactive", "polls": 3,
                                     "stage": "qstory", "done": 760, "slurm": "COMPLETED"}])
    assert relay(tmp_path).returncode == 0
    assert submits(tmp_path)[0] == "ipip"  # the queued qstory job finished it; no second qstory job


def test_qos_refusal_is_retried(tmp_path):
    make_sim(tmp_path, jobs={"qstory": [{"sbatch_error": "sbatch: error: QOSMaxSubmitJobPerUserLimit"},
                                        {"slurm": "COMPLETED", "done": 760}]})
    assert relay(tmp_path).returncode == 0
    assert submits(tmp_path)[0] == "qstory"


def test_other_sbatch_error_stops(tmp_path):
    make_sim(tmp_path, jobs={"qstory": [{"sbatch_error": "sbatch: error: Invalid account"}]})
    r = relay(tmp_path)
    assert r.returncode == 1 and submits(tmp_path) == []


def test_code_change_during_the_run_stops_before_the_next_submission(tmp_path):
    make_sim(tmp_path, change_fp_after=1)  # the code changes while the qstory job runs
    r = relay(tmp_path)
    assert r.returncode == 1 and submits(tmp_path) == ["qstory"]


def test_second_relay_is_refused(tmp_path):
    make_sim(tmp_path)
    (tmp_path / "relay").mkdir()
    holder = subprocess.Popen(["flock", str(tmp_path / "relay" / "relay.lock"), "sleep", "20"])
    try:
        import time
        time.sleep(0.5)
        r = relay(tmp_path)
    finally:
        holder.kill()
    assert r.returncode == 3 and submits(tmp_path) == []


def test_overrides_need_test_mode(tmp_path):
    make_sim(tmp_path)
    r = relay(tmp_path, test_mode=False)
    assert r.returncode == 3 and submits(tmp_path) == []


def test_dry_run_submits_and_writes_nothing(tmp_path):
    make_sim(tmp_path)
    r = relay(tmp_path, "--dry-run")
    assert r.returncode == 0, r.stdout + r.stderr
    assert submits(tmp_path) == [] and lines(tmp_path, "cpu.log") == [] and not (tmp_path / "relay").exists()
    assert "next: submit judge.slurm (PHASE=qstory)" in r.stdout


def test_status_reads_only(tmp_path):
    make_sim(tmp_path)
    assert relay(tmp_path).returncode == 0
    before = (tmp_path / "relay" / "events.tsv").read_text()
    r = relay(tmp_path, "--status")
    assert r.returncode == 0 and FP in r.stdout and (tmp_path / "relay" / "events.tsv").read_text() == before


def test_ipip_with_missing_answers_after_six_attempts_goes_on(tmp_path):
    """relay_check reports ipip complete once every profile is valid or exhausted (user decision B); the relay then
    continues to the audit (the decision itself is tested in test_relay_check)."""
    make_sim(tmp_path, stages={"ipip": {"done": 0, "total": 780}},
             jobs={"ipip": [{"slurm": "COMPLETED", "done": 780}]})
    assert relay(tmp_path).returncode == 0
    ev = events(tmp_path)
    assert [e["stage"] for e in ev if e["event"] == "complete"][:3] == ["qstory", "ipip", "audit"]


def test_dry_run_does_not_rerun_the_recorded_audit(tmp_path):
    """audit.audit() rewrites results/audit.txt (same text); a dry run must not call it once audit is recorded."""
    make_sim(tmp_path)
    assert relay(tmp_path).returncode == 0  # pauses at the probes gate, audit recorded
    before = lines(tmp_path, "checks.log")
    r = relay(tmp_path, "--dry-run")
    assert r.returncode == 0 and "audit: recorded complete" in r.stdout
    assert "status audit" not in lines(tmp_path, "checks.log")[len(before):]


def test_completed_stages_do_not_wait_for_other_jobs_in_their_partition(tmp_path):
    """Found on the real run (2026-11-29): qstory was complete, but the relay waited for an unrelated job of the user
    in qstory's partition. Only a submission has to wait for the partition; a check waits only for this relay's jobs."""
    make_sim(tmp_path, stages={"qstory": {"done": 760, "total": 760}, "ipip": {"done": 780, "total": 780}},
             preexisting=[{"id": 777, "name": "enes_bb_video", "partition": "gpuA40x4-interactive", "polls": 10 ** 6,
                           "stage": "qstory", "done": 760, "slurm": "COMPLETED"}])
    r = relay(tmp_path)
    assert r.returncode == 0 and submits(tmp_path) == ["tokval", "acts", "acts"]
