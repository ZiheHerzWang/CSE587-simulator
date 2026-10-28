#!/bin/bash
#SBATCH --account=bbmr-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=16:00:00
#SBATCH --job-name=bf_calib
#SBATCH --output=logs/bf_calib-%j.log

# Big Five calibration pilot (DESIGN.md): Qwen characters, then the Qwen judge, then the Gemma judge, each a separate
# process so one model leaves the GPUs before the next loads. A40 is what duo_town runs on, 4 x 48 GB holds either
# model, and its batch partition bills half the A100 batch rate for up to 2 days, so one job replaces a relay of
# 1-hour interactive jobs. Finished calls are skipped, so after a timeout just resubmit.
# Smoke test: LIMIT=1 OUT=results/smoke.jsonl sbatch -p gpuA40x4-interactive --time=00:55:00 calib.slurm
set -euo pipefail
cd /scratch/bbmr/kseo1/course/cse587/CSE587-simulator/bigfive_pilot
PYTHON_BIN=/scratch/bbmr/kseo1/envs/qwen36/bin/python
export OMP_NUM_THREADS=8 PYTHONNOUSERSITE=1 PYTHONPATH= TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export HF_HOME=/work/nvme/bbmr/kseo1/hf-home  # never the home quota
# Weights leave a few GB per 40 GB card; expandable segments let the fragmented reserve be used (mbti_pilot).
export PYTORCH_ALLOC_CONF=expandable_segments:True  # torch 2.9 name
COMMON=()
[ -n "${BATCH:-}" ] && COMMON+=(--batch "$BATCH")  # unset: calib.py picks the engine's default (vLLM 512)
[ -n "${LIMIT:-}" ] && COMMON+=(--limit "$LIMIT")
[ -n "${SEED:-}" ] && COMMON+=(--seed "$SEED")  # test-retest: SEED=1 OUT=results/gate_retest.jsonl
# One output file (OUT, PROFILES; stage 3: PROFILES=profiles_s3.json OUT=results/calib_s3.jsonl), or several in one
# job, since an interactive partition takes one queued job per user: RUNS="out:profiles out:profiles ...".
RUNS=${RUNS:-"${OUT:-results/calib.jsonl}:${PROFILES:-profiles.json}"}

nvidia-smi --query-gpu=name,memory.total,clocks.sm,power.limit --format=csv
for step in ${PHASES:-character judge:qwen judge:gemma}; do  # e.g. PHASES="judge:gemma" for one step
    for run in $RUNS; do
        ARGS=(--out "${run%%:*}" --profiles "${run#*:}" "${COMMON[@]}")
        case $step in
            character) "$PYTHON_BIN" -u calib.py --phase character "${ARGS[@]}" ;;
            judge:*) "$PYTHON_BIN" -u calib.py --phase judge --judge "${step#judge:}" "${ARGS[@]}" ;;
        esac
    done
done
date
