#!/bin/bash
#SBATCH --account=bbmr-delta-gpu
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=00:58:00
#SBATCH --job-name=drift
#SBATCH --output=/scratch/bbmr/kseo1/course/cse587/CSE587-simulator/drift_pilot/logs/drift-%j.log

# Interaction-drift pilot (drift.py): the characters, then the Qwen judge, then the Gemma judge, each its own process
# so one model leaves the GPUs before the next loads. 4 x A40 holds Qwen3.6 or Gemma 4 31B; an interactive job ends
# after 58 minutes. Every call is logged when its round finishes and finished calls are never redone, so the next job
# continues where this one stopped; a phase with nothing left skips loading its model.
#
# Each phase writes <out>/<phase>.DONE when nothing is left (character.DONE, judge_qwen.DONE, judge_gemma.DONE), and
# this script writes <out>/drift.DONE once every phase in PHASES has, which stops relay_until_done.sh (it resubmits
# while the partition holds no job of ours; an interactive partition takes one queued job per user). From drift_pilot/,
# after mkdir -p logs (Slurm opens the log before the script runs):
#   RELAY=/scratch/bbmr/zwang60/w2v_video/IST574/slurm/relay_until_done.sh
#   CONFIG=smoke nohup bash $RELAY gpuA40x4-interactive $PWD/drift.slurm $PWD/results/smoke/drift.DONE > logs/relay_smoke.log 2>&1 &
#   CONFIG=pilot MAX_JOBS=10 nohup bash $RELAY gpuA40x4-interactive $PWD/drift.slurm $PWD/results/drift.DONE > logs/relay_pilot.log 2>&1 &
# One job by hand: CONFIG=smoke sbatch drift.slurm (sbatch -p gpuA100x4-interactive for A100s; on the batch partition,
# sbatch -p gpuA40x4 --time=08:00:00 drift.slurm runs everything in one job).
# Check first, on the login node: python3 drift.py --dry-run --config pilot
# Partners: measure them before the pilot (select_partners.py, then calib.py on partner_candidates.json, then
# choose_partners.py writes partners.json); without partners.json drift.py warns and takes the nearest mapping cells.
# They are measured with the character model, so another CHARACTER needs its own measurement.
#
# Variables: CONFIG (smoke | pilot), OUT (default results/smoke or results), PHASES (default all three, e.g.
# PHASES="judge:gemma"), BATCH, SEED (the engine's sampling seed). Another character model (calib.MODELS) needs its own
# OUT, e.g. CHARACTER=olmo3 OUT=results/olmo3 (one GPU is enough for the 7B character phase, not for the judges).
# More seeds or focal characters later (--seeds, --focal) add runs; delete <out>/drift.DONE before relaying again, and
# the phases clear their own DONE files while anything is pending. More days do not extend a run: the seeds are
# stratified over the whole run, so a longer run deals them anew and its replay stops on the first changed prompt.
set -euo pipefail
cd /scratch/bbmr/kseo1/course/cse587/CSE587-simulator/drift_pilot
PYTHON_BIN=/work/nvme/bbmr/kseo1/envs/vllm/bin/python  # drift.py re-executes itself with the env of --engine anyway
export OMP_NUM_THREADS=8 PYTHONNOUSERSITE=1 PYTHONPATH= TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export HF_HOME=/work/nvme/bbmr/kseo1/hf-home  # never the home quota
export PYTORCH_ALLOC_CONF=expandable_segments:True
CONFIG=${CONFIG:-pilot}
if [ "$CONFIG" = smoke ]; then OUT=${OUT:-results/smoke}; else OUT=${OUT:-results}; fi
CHARACTER=${CHARACTER:-qwen}
PHASES=${PHASES:-character judge:qwen judge:gemma}
COMMON=(--config "$CONFIG" --out "$OUT")
[ -n "${BATCH:-}" ] && COMMON+=(--batch "$BATCH")
[ -n "${SEED:-}" ] && COMMON+=(--sampling-seed "$SEED")
# shellcheck disable=SC2206  # other config flags, word-split on purpose, e.g. EXTRA="--days 7"
[ -n "${EXTRA:-}" ] && COMMON+=($EXTRA)

nvidia-smi --query-gpu=name,memory.total,clocks.sm,power.limit --format=csv
for step in $PHASES; do
    case $step in
        character) "$PYTHON_BIN" -u drift.py --phase character --character "$CHARACTER" "${COMMON[@]}" ;;
        judge:*) "$PYTHON_BIN" -u drift.py --phase judge --judge "${step#judge:}" "${COMMON[@]}" ;;
        *) echo "unknown phase $step"; exit 1 ;;
    esac
done
for step in $PHASES; do
    [ -e "$OUT/${step/:/_}.DONE" ] || { echo "$step not done yet"; exit 0; }
done
date > "$OUT/drift.DONE"
date
