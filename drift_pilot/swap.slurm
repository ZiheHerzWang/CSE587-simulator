#!/bin/bash
#SBATCH --account=bbmr-delta-gpu
#SBATCH --partition=gpuA100x8-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=00:58:00
#SBATCH --job-name=swap
#SBATCH --output=/scratch/bbmr/kseo1/course/cse587/CSE587-simulator/drift_pilot/logs/swap-%j.log

# Memory swap probes (swap.py) on a finished drift set: the character phase, then the Qwen and Gemma judges, each its
# own process. Every call is appended when its batch is done and finished calls are never redone, so the next job
# continues where this one stopped. Writes $DONE when both judges have nothing left.
#   CHARACTER=olmo3-7b-pf-dpo-r2 SRC="--days 10 --source-out results/long_r2_combo --partners partners_olmo3_dpo.json \
#       --notes facts --persona-last" NIGHTS="1 5 10" DONE=$PWD/results/swap_r2.DONE sbatch swap.slurm
set -euo pipefail
cd /scratch/bbmr/kseo1/course/cse587/CSE587-simulator/drift_pilot
PYTHON_BIN=/work/nvme/bbmr/kseo1/envs/vllm/bin/python
export OMP_NUM_THREADS=8 PYTHONNOUSERSITE=1 PYTHONPATH= TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export HF_HOME=/work/nvme/bbmr/kseo1/hf-home
export PYTORCH_ALLOC_CONF=expandable_segments:True
: "${CHARACTER:?}" "${SRC:?}" "${NIGHTS:?}" "${DONE:?}"
# shellcheck disable=SC2086  # SRC and NIGHTS are word-split on purpose
ARGS=(--config pilot $SRC --nights $NIGHTS)
nvidia-smi --query-gpu=name,memory.total --format=csv
"$PYTHON_BIN" -u swap.py character --character "$CHARACTER" "${ARGS[@]}"
for j in qwen gemma; do "$PYTHON_BIN" -u swap.py judge --judge "$j" "${ARGS[@]}"; done
OUT=$("$PYTHON_BIN" -c "import sys; sys.argv=['x', *sys.argv[1:]]; import drift as D, swap as S, argparse; ap=argparse.ArgumentParser(); ap.add_argument('--source-out'); ap.add_argument('--nights', nargs='+'); D.add_config_args(ap); a=ap.parse_args(); a.out=a.source_out; print(S.swap_dir(D.config(a)))" "${ARGS[@]}")
for f in character judge_qwen judge_gemma; do [ -e "$OUT/$f.DONE" ] || { echo "$OUT: $f not done yet"; exit 0; }; done
"$PYTHON_BIN" -u swap.py report "${ARGS[@]}" || true
date > "$DONE"
