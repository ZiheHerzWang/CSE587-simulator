import hashlib

import provenance


def test_sha256_file(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc" * 1000)
    assert provenance.sha256_file(f) == hashlib.sha256(b"abc" * 1000).hexdigest()


def test_model_identity_lists_every_file(tmp_path):
    for name in ("config.json", "tokenizer.json", "model-00001-of-00001.safetensors"):
        (tmp_path / name).write_text(name)
    ident = provenance.model_identity(tmp_path, "rev123", weights=True)
    assert ident["revision"] == "rev123"
    assert set(ident["files"]) == {"config.json", "tokenizer.json", "model-00001-of-00001.safetensors"}
    light = provenance.model_identity(tmp_path, "rev123", weights=False)
    assert "model-00001-of-00001.safetensors" not in light["files"]


def test_begin_refuses_config_change(tmp_path):
    import pytest
    run = tmp_path / "run_x"
    provenance.begin(run, {"a": 1})
    provenance.begin(run, {"a": 1})  # same config: resume allowed
    with pytest.raises(SystemExit):
        provenance.begin(run, {"a": 2})


def test_finish_write_once(tmp_path):
    import pytest
    run = tmp_path / "run_x"
    provenance.begin(run, {"a": 1})
    provenance.finish(run, {"status": "COMPLETE"})
    assert provenance.is_complete(run)
    with pytest.raises(SystemExit):
        provenance.finish(run, {"status": "COMPLETE"})


def test_unfinished_other_run_stops(tmp_path):
    import pytest
    provenance.begin(tmp_path / "run_a", {"a": 1})
    with pytest.raises(SystemExit):
        provenance.begin(tmp_path / "run_b", {"a": 2})


def test_config_hash_is_order_independent():
    assert provenance.config_hash({"a": 1, "b": [1, 2]}) == provenance.config_hash({"b": [1, 2], "a": 1})
    assert provenance.config_hash({"a": 1}) != provenance.config_hash({"a": 2})


def test_verify_manifest_detects_changed_file(tmp_path):
    import pytest
    run = tmp_path / "run_x"
    provenance.begin(run, {"a": 1})
    (run / "x.npy").write_bytes(b"abc")
    provenance.finish(run, {"status": "COMPLETE", "files": {"x.npy": provenance.sha256_file(run / "x.npy")}})
    provenance.verify_manifest(run)
    (run / "x.npy").write_bytes(b"abd")
    with pytest.raises(SystemExit):
        provenance.verify_manifest(run)
