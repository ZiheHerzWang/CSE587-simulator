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
# Another character model (calib.py MODELS), e.g. the OLMo 3 7B default-pull check on one GPU:
# CHARACTER=olmo3 PHASES=character PROFILES=profiles_pull.json OUT=results/pull_olmo3.jsonl sbatch --gpus-per-node=1 calib.slurm
CHARACTER=${CHARACTER:-qwen}
[ -n "${KINDS:-}" ] && COMMON+=(--kinds "$KINDS")  # judge kinds only, e.g. KINDS=judge_reply (reply_judge.py)
# One output file (OUT, PROFILES; stage 3: PROFILES=profiles_s3.json OUT=results/calib_s3.jsonl), or several in one
# job, since an interactive partition takes one queued job per user: RUNS="out:profiles out:profiles ...".
# Each step runs all of them in one process, so a model loads once per step. A third field picks the character model
# per run, one process each, e.g. the OLMo stages in one job:
# RUNS="results/pull_olmo3.jsonl:profiles_pull.json:olmo3 results/pull_olmo3_dpo.jsonl:profiles_pull.json:olmo3-dpo"
RUNS=${RUNS:-"${OUT:-results/calib.jsonl}:${PROFILES:-profiles.json}"}
OUTS=(); PROFS=(); CHARS=()
for run in $RUNS; do
    IFS=: read -r o p c <<< "$run"
    OUTS+=("$o"); PROFS+=("$p"); CHARS+=("${c:-$CHARACTER}")
done

nvidia-smi --query-gpu=name,memory.total,clocks.sm,power.limit --format=csv
for step in ${PHASES:-character judge:qwen judge:gemma}; do  # e.g. PHASES="judge:gemma" for one step
    case $step in
        character)  # one process per character model, in order of first appearance, with all of its runs
            for c in $(printf '%s\n' "${CHARS[@]}" | awk '!seen[$0]++'); do
                O=(); P=()
                for k in "${!OUTS[@]}"; do
                    if [ "${CHARS[$k]}" = "$c" ]; then O+=("${OUTS[$k]}"); P+=("${PROFS[$k]}"); fi
                done
                "$PYTHON_BIN" -u calib.py --phase character --character "$c" --out "${O[@]}" --profiles "${P[@]}" \
                    "${COMMON[@]}"
            done ;;
        judge:*) "$PYTHON_BIN" -u calib.py --phase judge --judge "${step#judge:}" --out "${OUTS[@]}" \
                     --profiles "${PROFS[@]}" "${COMMON[@]}" ;;
    esac
done
date
