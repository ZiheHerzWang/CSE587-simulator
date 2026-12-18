import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import calib
import run

HERE = Path(__file__).resolve().parent


def test_cache_env(monkeypatch):
    names = [v for v, _ in run.CACHE_VARS] + ["HF_HOME"]
    for v in names:
        monkeypatch.delenv(v, raising=False)
    run.set_cache_env()
    assert all(os.environ[v].startswith("/work/nvme/bbmr/zwang60") for v in names)


def test_refuses_other_model():
    with pytest.raises(SystemExit):
        run.check_model([{"kind": "scene", "model": "qwen/vllm"}], "olmo3")
    run.check_model([{"kind": "scene", "model": "olmo3/vllm"}], "olmo3")


def test_resume_skips_done(tmp_path):
    out = tmp_path / "x.jsonl"
    done = {"id": "a", "kind": "scene", "profile": "p", "attempt": 1, "valid": True, "model": "fake", "output": "ok"}
    out.write_text(json.dumps(done) + "\n" + '{"id": "b", "ki')
    records = calib.load_records(out)
    assert [r["id"] for r in records] == ["a"]
    jobs = [{"id": i, "kind": "scene", "profile": "p", "prompt": "hi", "max_new_tokens": 5} for i in ("a", "b")]
    asked = []

    def fake(part, sampling):
        asked.extend(j["id"] for j in part)
        return ["ok"] * len(part), 10 * len(part), "fake"
    calib.run(jobs, records, fake, 8, calib.GREEDY, out, {}, "fake")
    assert asked == ["b"]
    assert [json.loads(line)["id"] for line in out.read_text().splitlines()] == ["a", "b"]


def dry(phase):
    p = subprocess.run([sys.executable, str(HERE / "run.py"), phase, "--dry-run"], capture_output=True, text=True,
                       timeout=900, env=os.environ | {"OMP_NUM_THREADS": "4"})
    assert p.returncode == 0, p.stderr[-2000:]
    return p.stdout


def test_dry_run_gen():
    out = dry("gen")
    assert "[plan] gen: 760 story calls, 24672 scene calls" in out
    assert "<|im_start|>assistant\\n" in out  # the rendered prompt is printed with repr()
    assert "[status] gen:" in out


def test_dry_run_judge():
    out = dry("judge")
    assert "[status] judge:" in out


def test_cache_env_overrides_foreign(monkeypatch):
    monkeypatch.setenv("HF_HOME", "/scratch/bbmr/someone_else/hf")
    monkeypatch.setenv("TORCH_HOME", "/scratch/bbmr/someone_else/torch")
    run.set_cache_env()
    for v in ("HF_HOME", "TORCH_HOME", "CUDA_CACHE_PATH", "PYTORCH_KERNEL_CACHE_PATH"):
        assert os.environ[v].startswith("/work/nvme/bbmr/zwang60"), v
    assert os.environ["VLLM_NO_USAGE_STATS"] == "1"


def test_tokenizer_guard(tmp_path):
    import shutil
    import config
    for f in ("config.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt",
              "chat_template.jinja"):
        shutil.copy(config.OLMO / f, tmp_path / f)
    with pytest.raises(SystemExit):
        run.check_tokenizer(tmp_path)
    run.check_tokenizer(config.OLMO)


def test_tokenizer_matches_file():
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    import config
    import splits
    import prompts as P
    tok = AutoTokenizer.from_pretrained(config.OLMO)
    raw = Tokenizer.from_file(str(config.OLMO / "tokenizer.json"))
    stories, scenes = splits.gen_jobs(P.load_paragraphs())
    for job in stories[:20] + scenes[::2000]:
        text = calib.chats(tok, [job], calib.SYSTEM["olmo3"])[0]
        assert tok(text)["input_ids"] == raw.encode(text).ids


def test_status_counts():
    jobs = [{"id": i} for i in "abc"]
    records = [{"id": "a", "valid": True}] + [{"id": "b", "valid": False}] * 3
    assert run.status("gen", [(None, jobs, None, records)]) == "[status] gen: 1 calls pending, 1 valid, 1 failed"


def test_refuses_changed_prompt():
    jobs = [{"id": "a", "prompt": "new text"}]
    with pytest.raises(SystemExit):
        run.check_prompts(jobs, [{"id": "a", "prompt": "old text"}])
    run.check_prompts(jobs, [{"id": "a", "prompt": "new text"}, {"id": "zzz", "prompt": "other"}])


def test_judge_waits_for_gen(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(run.OUT, "scene", tmp_path / "scenes.jsonl")
    monkeypatch.setitem(run.OUT, "reply", tmp_path / "reply.jsonl")
    run.judge_phase(dry_run=True)
    assert "[wait] gen: 24672 scene calls pending" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        run.judge_phase(dry_run=False)


def test_gen_blockers():
    jobs = [{"id": i} for i in "abc"]
    records = [{"id": "a", "valid": True}] + [{"id": "b", "valid": False}] * 3
    msgs = run.gen_blockers(jobs, records)
    assert any("1 scene calls pending" in m for m in msgs) and any("1 scene calls failed" in m for m in msgs)
    assert run.gen_blockers(jobs[:1], records) == []


def test_dry_run_qstory():
    out = dry("qstory")
    assert "[plan] qstory: 760 story calls" in out and "[status] qstory:" in out


def test_dry_run_ipip():
    out = dry("ipip")
    assert "[plan] ipip: 780 questionnaire calls" in out and "[status] ipip:" in out


def test_ipip_record_validity():
    import prompts as P
    inst = P.load_instrument("ipip50")
    good = "\n".join(f"Q{n}: 3" for n in range(1, 51))
    assert calib.is_valid("ipip50", good, {"ipip50": inst})
    assert not calib.is_valid("ipip50", good.replace("Q50: 3", ""), {"ipip50": inst})


def test_attempt_caps_ipip_six_others_three():
    """User decision 2026-11-28: only IPIP gets up to 6 attempts; every other phase keeps calib's 3."""
    assert run.cap("ipip") == 6
    assert calib.MAX_ATTEMPTS == 3 and all(run.cap(p) == 3 for p in ("gen", "judge", "qstory"))


def test_ipip_status_counts_with_six_attempts():
    jobs = [{"id": i} for i in "abcd"]
    records = ([{"id": "a", "valid": True}] + [{"id": "b", "valid": False}] * 3 + [{"id": "c", "valid": False}] * 5
               + [{"id": "d", "valid": False}] * 6)
    assert run.status("ipip", [(None, jobs, None, records)]) == "[status] ipip: 2 calls pending, 1 valid, 1 failed"
    assert run.status("qstory", [(None, jobs, None, records)]) == "[status] qstory: 0 calls pending, 1 valid, 3 failed"


def test_ipip_retries_continue_from_the_disk_count_and_stop_at_first_valid(tmp_path):
    out = tmp_path / "ipip.jsonl"
    rec = lambda i, k, ok: {"id": i, "kind": "scene", "profile": "p", "attempt": k, "valid": ok, "model": "fake",
                            "prompt": "hi", "output": "ok" if ok else ""}
    old = [rec("a", k, False) for k in (1, 2, 3)] + [rec("b", k, False) for k in range(1, 6)] + [rec("c", 1, True)]
    out.write_text("".join(json.dumps(r) + "\n" for r in old))
    jobs = [{"id": i, "kind": "scene", "profile": "p", "prompt": "hi", "max_new_tokens": 5} for i in "abc"]
    script = {"a": ["", "ok"], "b": [""]}  # a: invalid on attempt 4, valid on 5; b: invalid on its 6th and last

    def fake(part, sampling):
        return [script[j["id"]].pop(0) for j in part], 10 * len(part), "fake"
    with run.attempt_cap(run.cap("ipip")):
        calib.run(jobs, calib.load_records(out), fake, 8, calib.GREEDY, out, {}, "fake")
    assert calib.MAX_ATTEMPTS == 3  # restored after the phase
    new = [json.loads(line) for line in out.read_text().splitlines()][len(old):]
    assert [(r["id"], r["attempt"], r["valid"]) for r in new] == [("a", 4, False), ("b", 6, False), ("a", 5, True)]
