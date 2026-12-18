"""Paths and constants for the interpretability pilot (DESIGN.md). Everything heavy lives on /work/nvme: the home
directory is at 95% of its quota."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
BIGFIVE = HERE.parent / "bigfive_pilot"
RESULTS = HERE / "results"

WORK = Path("/work/nvme/bbmr/zwang60")
OLMO = WORK / "models" / "olmo3-7b-instruct"
QWEN = Path("/scratch/bbmr/zwang60/w2v_video/IST574/qwen36/model")  # verified copy (installation.json)
REVISIONS = {"olmo3": "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc", "qwen": "995ad96"}
ENV = WORK / "envs" / "vllm"
CACHE = WORK / "cache"
HF_HOME = WORK / "hf-home"

# Probe-train has 4 samples per prompt: the decision-point state is fixed before sampling, so analyses that tie it to
# behaviour use the prompt mean of the acted level.
SAMPLES = {"probe_train": 4, "probe_val": 1, "default": 4}
N_TRAIN_SCENES = 8

# Attempts per call before it counts as failed. User decision 2026-11-28, made after the first IPIP run gave a complete
# answer for 709/780 profiles within 3 attempts: IPIP gets up to 6 (attempts 4-6 only for the 71 without one); every
# other phase keeps calib.MAX_ATTEMPTS (3). PLAN2.md, "User decision 2026-11-28 (3)".
ATTEMPTS = {"ipip": 6}
