#!/bin/bash
#SBATCH --account=bbmr-delta-gpu
#SBATCH --partition=gpuA100x8-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=32
#SBATCH --mem=320G
#SBATCH --time=00:58:00
#SBATCH --job-name=pf_grpo
#SBATCH --output=logs/pf_grpo-%j.log

# Online GRPO (train/grpo.py) on one gpuA100x8-interactive node: 8 A100-SXM4-40GB, at most 1 hour per job, and the
# partition's QOS allows one job per user (submitted or running), so the next job is submitted after this one ends.
#
# GPU split
#   0-3  the Qwen reply judge, a vLLM OpenAI-compatible server from the vLLM env (TP4: the 35B-A3B MoE is ~70 GB in
#        bf16, which leaves ~18 GB of KV cache per GPU), engine settings as calib.load_vllm (bf16, max_model_len 8192,
#        language-model only, prefix caching, the checkpoint's sampling defaults off, no custom all-reduce)
#   4-7  the policy, OLMo 3 7B + LoRA, data parallel with torchrun; generation is transformers generate inside TRL
# The judge loads (3-10 minutes) while the policy loads; grpo.py waits for it before the first step.
#
# Resume: every job continues from the last checkpoint (every 10 steps) and stops about 3 minutes before its end
# (DEADLINE = end - MARGIN_S, and grpo.py saves --reserve seconds before that). When training is done the adapter is
# merged into /work/nvme/bbmr/kseo1/models/olmo3-7b-pf-grpo-<TAG>; a job that only has the merge left skips the judge.
#
# Variables: TAG (required), BASE (start model; default olmo3; e.g. olmo3-7b-pf-sft-first for SFT then GRPO),
# JUDGE_PORT, MARGIN_S, EXTRA (more grpo.py arguments, e.g. EXTRA="--lr 3e-5"; keep them the same across the jobs of
# one TAG: grpo.py refuses a resume with other settings, except --max-steps, which may grow to extend a run).
#
# Submit from bigfive_pilot/ (the log goes to logs/), once per job:
#   TAG=g1 sbatch train/grpo.slurm
#   TAG=sft1-g1 BASE=olmo3-7b-pf-sft-first sbatch train/grpo.slurm
set -euo pipefail
cd /scratch/bbmr/kseo1/course/cse587/CSE587-simulator/bigfive_pilot
VLLM_ENV=/work/nvme/bbmr/kseo1/envs/vllm
TRAIN_ENV=/work/nvme/bbmr/kseo1/envs/train
CACHE=/work/nvme/bbmr/kseo1/cache
QWEN=/work/nvme/bbmr/kseo1/models/qwen36-35b-a3b  # calib.MODELS["qwen"]
export OMP_NUM_THREADS=4 PYTHONNOUSERSITE=1 PYTHONPATH= TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export HF_HOME=/work/nvme/bbmr/kseo1/hf-home  # never the home quota
export TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor TORCH_HOME=$CACHE/torch
export FLASHINFER_WORKSPACE_BASE=$CACHE/flashinfer PYTORCH_ALLOC_CONF=expandable_segments:True

TAG=${TAG:?set TAG, e.g. TAG=g1}
BASE=${BASE:-olmo3}
JUDGE_PORT=${JUDGE_PORT:-$((18000 + ${SLURM_JOB_ID:-0} % 1000))}
NGPU=$(nvidia-smi -L | wc -l)
[ "$NGPU" -eq 8 ] || { echo "[grpo.slurm] needs 8 GPUs, found $NGPU"; exit 2; }
END=$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null)" +%s 2>/dev/null || echo 0)
[ "$END" -gt $(( $(date +%s) + 300 )) ] || END=$(( $(date +%s) + 58 * 60 ))
DEADLINE=$(( END - ${MARGIN_S:-180} ))
OUT=/work/nvme/bbmr/kseo1/models/olmo3-7b-pf-grpo-$TAG
state() { "$TRAIN_ENV/bin/python" -c "import json,sys; print(json.load(open(sys.argv[1]))['state'])" \
    "$OUT/train/status.json" 2>/dev/null || echo new; }
STATE=$(state)
echo "[grpo.slurm] job $SLURM_JOB_ID: tag $TAG, base $BASE, state $STATE, stop by $(date -d @"$DEADLINE")"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sort | uniq -c
[ "$STATE" = merged ] && { echo "[grpo.slurm] $OUT is done"; exit 0; }

if [ "$STATE" != trained ]; then  # the merge alone needs no judge
    CUDA_VISIBLE_DEVICES=0,1,2,3 VLLM_CACHE_ROOT=$CACHE/vllm VLLM_USE_FLASHINFER_SAMPLER=0 PATH="$VLLM_ENV/bin:$PATH" \
        "$VLLM_ENV/bin/vllm" serve "$QWEN" --served-model-name qwen --tensor-parallel-size 4 --dtype bfloat16 \
        --max-model-len 8192 --gpu-memory-utilization 0.90 --seed 0 --language-model-only --enable-prefix-caching \
        --generation-config vllm --disable-custom-all-reduce --host 127.0.0.1 --port "$JUDGE_PORT" \
        > "logs/pf_grpo-$SLURM_JOB_ID.judge.log" 2>&1 &
    JUDGE_PID=$!
    trap 'kill "$JUDGE_PID" 2>/dev/null; wait "$JUDGE_PID" 2>/dev/null || true' EXIT
fi

CODE=0
# shellcheck disable=SC2086
CUDA_VISIBLE_DEVICES=4,5,6,7 PATH="$TRAIN_ENV/bin:$PATH" "$TRAIN_ENV/bin/torchrun" --standalone --nproc_per_node 4 \
    train/grpo.py train --tag "$TAG" --base "$BASE" --judge-url "http://127.0.0.1:$JUDGE_PORT" \
    --deadline "$DEADLINE" ${EXTRA:-} || CODE=$?
STATE=$(state)
echo "[grpo.slurm] grpo $TAG: exit $CODE, state $STATE ($(date))"
[ -n "${JUDGE_PID:-}" ] && tail -n 5 "logs/pf_grpo-$SLURM_JOB_ID.judge.log"
[ "$STATE" = merged ] || echo "[grpo.slurm] not finished; submit the same command again to continue"
exit "$CODE"
