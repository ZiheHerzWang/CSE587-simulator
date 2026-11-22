#!/bin/bash
# Builds the training env /work/nvme/bbmr/kseo1/envs/train on the login node (CPU-only work; no GPU needed).
#
# - Python: the uv-managed standalone CPython 3.12.15 that the vLLM env uses (/work/nvme/bbmr/kseo1/uv-python). The
#   system miniforge Python's sqlite3 needs a newer libstdc++ than the GPU nodes have (DECISIONS.md, vLLM env).
# - torch 2.13.0+cu130, the vLLM env's build. Its wheel is compiled for sm_75 sm_80 sm_86 sm_90 sm_100 sm_120, so it
#   covers the A100 (sm_80) and the A40 (sm_86); CUDA 13.0 needs driver >= 580, and the GPU nodes run 595.71.
# - The uv cache is the one the vLLM env was installed from (/work/nvme/bbmr/kseo1/uv-cache), on the same file system,
#   so uv hard-links torch and the CUDA wheels from it instead of copying them: the env costs a few hundred MB, not 8 GB.
# - Every package the two envs share is held at the vLLM env's version (constraints from its freeze).
# - The exact result is written to requirements.lock next to this script and to the env directory.
#
# Usage: bash env_setup.sh      (rerunning it on an existing env only reinstalls what changed)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ENV=/work/nvme/bbmr/kseo1/envs/train
VLLM_ENV=/work/nvme/bbmr/kseo1/envs/vllm
export UV_CACHE_DIR=/work/nvme/bbmr/kseo1/uv-cache UV_PYTHON_INSTALL_DIR=/work/nvme/bbmr/kseo1/uv-python
export UV_LINK_MODE=hardlink UV_PYTHON_PREFERENCE=only-managed
export PIP_CACHE_DIR=/work/nvme/bbmr/kseo1/cache/pip HF_HOME=/work/nvme/bbmr/kseo1/hf-home  # never the home quota
UV=${UV:-$(command -v uv)}

[ -x "$ENV/bin/python" ] || "$UV" venv "$ENV" --python 3.12.15
CONSTRAINTS=$(mktemp)
trap 'rm -f "$CONSTRAINTS"' EXIT
"$UV" pip freeze --python "$VLLM_ENV/bin/python" > "$CONSTRAINTS"
"$UV" pip install --python "$ENV/bin/python" -r "$HERE/requirements.in" --constraint "$CONSTRAINTS"
{
    echo "# $ENV, built by env_setup.sh on $(date -u +%Y-%m-%dT%H:%MZ) with $("$UV" --version)"
    echo "# python $("$ENV/bin/python" -c 'import platform; print(platform.python_version())')"
    "$UV" pip freeze --python "$ENV/bin/python"
} > "$HERE/requirements.lock"
cp "$HERE/requirements.lock" "$ENV/requirements.lock"
"$ENV/bin/python" -I -c "
import torch, transformers, peft, trl, datasets, accelerate
from transformers import Olmo3ForCausalLM  # noqa: F401  (OLMo 3 support)
print('torch', torch.__version__, 'cuda', torch.version.cuda, torch._C._cuda_getArchFlags())
print('transformers', transformers.__version__, 'peft', peft.__version__, 'trl', trl.__version__,
      'datasets', datasets.__version__, 'accelerate', accelerate.__version__)"
du -sh --apparent-size "$ENV"
