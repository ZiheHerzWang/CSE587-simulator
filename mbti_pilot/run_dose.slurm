#!/bin/bash
#SBATCH --account=bbmr-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=00:55:00
#SBATCH --job-name=mbti_dose
#SBATCH --output=mbti_dose-%j.log

# Qwen3.6-35B-A3B BF16 on 4x A100-40GB (more room per card for batch 16 with long persona prompts).
# Finished calls are skipped, so after a timeout just resubmit: sbatch run_dose.slurm
set -euo pipefail
cd /scratch/bbmr/zwang60/w2v_video/CSE587/project/mbti_pilot
Q=/scratch/bbmr/zwang60/w2v_video/IST574/qwen36
PYTHON_BIN="$Q/venv/bin/python"
export OMP_NUM_THREADS=8 PYTHONNOUSERSITE=1 PYTHONPATH=
export HF_HOME="$Q/cache" HF_HUB_CACHE="$Q/cache/hub" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TORCH_HOME="$Q/cache/torch" TORCHINDUCTOR_CACHE_DIR="$Q/cache/torchinductor" TRITON_CACHE_DIR="$Q/cache/triton"
# Weights leave a few GB per 40 GB card; batch 16 ran out of memory in prefill (job 22783779), and
# expandable segments let the fragmented reserve be used.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

nvidia-smi --query-gpu=name,memory.total --format=csv
"$PYTHON_BIN" -u run_dose.py --batch "${BATCH:-16}"
"$PYTHON_BIN" -u analyze_dose.py | tee results/report_dose.txt
date > results/dose.DONE  # tells relay_until_done.sh to stop resubmitting
