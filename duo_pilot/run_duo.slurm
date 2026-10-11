#!/bin/bash
#SBATCH --account=bbmr-delta-gpu
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=00:55:00
#SBATCH --job-name=duo
#SBATCH --output=/scratch/bbmr/zwang60/w2v_video/CSE587/project/duo_pilot/duo-%j.log

# Qwen3.6-35B-A3B BF16 on 4 GPUs, runtime from IST574/qwen36 (transformers 5.19, torch 2.9).
# DUO_PART=sims or DUO_PART=probes (required; not PART, which relay_until_done.sh uses for the partition). Every driver step is logged when it ends, so after a timeout resubmit the
# same command (relay_until_done.sh does this). The partition can be overridden with sbatch -p.
set -euo pipefail
cd /scratch/bbmr/zwang60/w2v_video/CSE587/project/duo_pilot
Q=/scratch/bbmr/zwang60/w2v_video/IST574/qwen36
PYTHON_BIN="$Q/venv/bin/python"
export OMP_NUM_THREADS=8 PYTHONNOUSERSITE=1 PYTHONPATH=
export HF_HOME="$Q/cache" HF_HUB_CACHE="$Q/cache/hub" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TORCH_HOME="$Q/cache/torch" TORCHINDUCTOR_CACHE_DIR="$Q/cache/torchinductor" TRITON_CACHE_DIR="$Q/cache/triton"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

nvidia-smi --query-gpu=name,memory.total --format=csv
"$PYTHON_BIN" -u run_duo.py --part "${DUO_PART:?set DUO_PART=sims or DUO_PART=probes}" --batch "${BATCH:-16}"
