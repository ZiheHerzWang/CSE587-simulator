"""Identity records for models, tokenizers and code (PLAN2 amendment 10): every artifact names exactly what made it."""
import hashlib
from importlib import metadata
from pathlib import Path


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def model_identity(model_dir, revision, weights=True):
    """sha256 of every top-level file of a model directory; weights=False skips the safetensors shards (fast checks)."""
    files = sorted(p for p in Path(model_dir).iterdir() if p.is_file() and (weights or p.suffix != ".safetensors"))
    return {"path": str(model_dir), "revision": revision, "files": {p.name: sha256_file(p) for p in files}}


def package_versions(names=("torch", "transformers", "vllm", "tokenizers", "numpy")):
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


def config_hash(cfg):
    import json
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def is_complete(run_dir):
    return (Path(run_dir) / "manifest.json").exists()


def begin(run_dir, cfg):
    """Start or resume a run. A resume must carry exactly the recorded config; another run in the same parent that
    is not complete stops the start (never mix versions, never leave a half run unnoticed)."""
    import json
    import sys
    run_dir = Path(run_dir)
    others = [p for p in run_dir.parent.glob("run_*") if p != run_dir and (p / "config.json").exists()
              and not is_complete(p)]
    if others:
        sys.exit(f"unfinished run(s) with another config: {[p.name for p in others]}; finish or retire them first")
    path = run_dir / "config.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old != cfg:
            diff = sorted(k for k in set(old) | set(cfg) if old.get(k) != cfg.get(k))
            sys.exit(f"{run_dir.name}: config differs from the recorded one in {diff}; resume refused")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=1, sort_keys=True) + "\n")


def finish(run_dir, manifest):
    import json
    import sys
    path = Path(run_dir) / "manifest.json"
    if path.exists():
        sys.exit(f"{path} exists; manifests are write-once")
    path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")


def verify_manifest(run_dir):
    """A COMPLETE manifest is trusted only if every file it lists still has the recorded sha256 (file existence alone
    is not proof of a successful computation)."""
    import json
    import sys
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    if manifest.get("status") != "COMPLETE" or "files" not in manifest:
        sys.exit(f"{run_dir.name}: manifest is not COMPLETE or lists no file hashes")
    for name, sha in manifest["files"].items():
        if not (run_dir / name).exists() or sha256_file(run_dir / name) != sha:
            sys.exit(f"{run_dir.name}/{name} is missing or differs from its manifest hash; stop")
    return manifest
