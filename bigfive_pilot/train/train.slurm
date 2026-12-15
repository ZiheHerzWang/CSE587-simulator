#!/bin/bash
#SBATCH --account=bbmr-delta-gpu
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=00:58:00
#SBATCH --job-name=pf_train
#SBATCH --output=logs/pf_train-%j.log

# Persona-fidelity fine-tuning (bigfive_pilot/train/): best-of-n sampling, reply judging, selection, SFT and DPO.
# Every step resumes where the last job stopped and stops about 3 minutes before this job's end, so a step that needs
# more than one 58-minute interactive job is simply resubmitted with the same variables. A100 instead of A40:
# sbatch -p gpuA100x4-interactive train/train.slurm. Submit from bigfive_pilot/ (the log goes to logs/).
#
# Steps (STEPS, run in order; a step that has to be resubmitted ends the job):
#   gen          bon.py gen, one vLLM process per GPU, each a shard of the profiles (OLMo 3 7B fits one GPU)
#   judge:qwen   bon.py judge, tensor-parallel over the GPUs as calib.slurm (the judges need all four)
#   judge:gemma
#   select       select.py (CPU, seconds; also fine on the login node)
#   sft          sft.py with torchrun, data parallel over the GPUs; merges the adapter when training is done
#   dpo          dpo.py, the same way (base: the SFT model of the same TAG unless BASE is set)
#   awr          awr.py: builds <run>/awr/awr.jsonl (advantage weights, CPU) unless DATA is set, then trains like sft
#   (online GRPO has its own script, grpo.slurm: it needs the judge server and the A100x8 node)
#   rgen         recover.py gen on drift contexts (built first with recover.py build), one process per GPU, then parse
#   rmix         recover.py mix: the recovery pairs plus replayed single-scene pairs (REPLAY, RATIO) -> select/dpo_mix.jsonl
#
# Variables: RUN (run directory, relative to bigfive_pilot/), N (samples, default 8), LIMIT (first N profiles),
# PER_PROFILE (scenes per profile), PROFILES, SCENES, MODEL_PATH (sample a fine-tuned checkpoint), SEED, AMPLIFY
# (generate with cells AMPLIFY steps further from M and train on the plain text: a cold-start SFT set), MARGIN (DPO
# margin for select), TAG (model name), DATA (training data; default the run's select/sft.jsonl or dpo.jsonl), BASE,
# EXTRA (more arguments for sft.py or dpo.py, e.g. EXTRA="--epochs 2").
#
# The first run (see the report), one or two jobs per line:
#   RUN=train/results/first LIMIT=200 PER_PROFILE=24 STEPS="gen judge:qwen" sbatch train/train.slurm
#   RUN=train/results/first STEPS="judge:gemma" sbatch -p gpuA100x4-interactive train/train.slurm
#   RUN=train/results/first TAG=first STEPS="select sft" sbatch -p gpuA100x4-interactive train/train.slurm
#   RUN=train/results/first TAG=first STEPS=dpo sbatch -p gpuA100x4-interactive train/train.slurm
# An amplified cold-start set, then SFT on it (select.py trains on the plain prompt and the plain cell's target):
#   RUN=train/results/amp2 AMPLIFY=2 LIMIT=200 PER_PROFILE=24 STEPS="gen judge:qwen" sbatch train/train.slurm
#   RUN=train/results/amp2 TAG=amp2 STEPS="judge:gemma select sft" sbatch -p gpuA100x4-interactive train/train.slurm
# Advantage-weighted SFT on the first run's samples:
#   RUN=train/results/first TAG=awr1 STEPS=awr sbatch -p gpuA100x4-interactive train/train.slurm
set -euo pipefail
cd /scratch/bbmr/kseo1/course/cse587/CSE587-simulator/bigfive_pilot
VLLM_PY=/work/nvme/bbmr/kseo1/envs/vllm/bin/python
TRAIN_ENV=/work/nvme/bbmr/kseo1/envs/train
CACHE=/work/nvme/bbmr/kseo1/cache
export OMP_NUM_THREADS=4 PYTHONNOUSERSITE=1 PYTHONPATH= TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export HF_HOME=/work/nvme/bbmr/kseo1/hf-home  # never the home quota
export TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor TORCH_HOME=$CACHE/torch
export FLASHINFER_WORKSPACE_BASE=$CACHE/flashinfer PYTORCH_ALLOC_CONF=expandable_segments:True
export PATH="$TRAIN_ENV/bin:$PATH"

RUN=${RUN:?set RUN, e.g. RUN=train/results/first}
NGPU=$(nvidia-smi -L | wc -l)
# The job's end time from Slurm; if that fails, 58 minutes from now. Steps stop MARGIN_S seconds before it.
END=$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null)" +%s 2>/dev/null || echo 0)
[ "$END" -gt $(( $(date +%s) + 300 )) ] || END=$(( $(date +%s) + 58 * 60 ))
DEADLINE=$(( END - ${MARGIN_S:-180} ))
echo "[train.slurm] job $SLURM_JOB_ID: $NGPU GPUs, steps '${STEPS:?set STEPS}', run $RUN, stop by $(date -d @"$DEADLINE")"
nvidia-smi --query-gpu=name,memory.total,clocks.sm,power.limit --format=csv

incomplete() { echo "[train.slurm] $1 is not finished; resubmit the same command to continue"; exit 0; }

for step in $STEPS; do
    echo "[train.slurm] === $step ($(date))"
    case $step in
        gen)
            ARGS=(--run "$RUN" --n "${N:-8}" --deadline "$DEADLINE")
            [ -n "${PROFILES:-}" ] && ARGS+=(--profiles "$PROFILES")
            [ -n "${SCENES:-}" ] && ARGS+=(--scenes "$SCENES")
            [ -n "${LIMIT:-}" ] && ARGS+=(--limit "$LIMIT")
            [ -n "${PER_PROFILE:-}" ] && ARGS+=(--scenes-per-profile "$PER_PROFILE")
            [ -n "${MODEL_PATH:-}" ] && ARGS+=(--model-path "$MODEL_PATH")
            [ -n "${SEED:-}" ] && ARGS+=(--seed "$SEED")
            [ -n "${AMPLIFY:-}" ] && ARGS+=(--amplify "$AMPLIFY")
            # One process per GPU; each gets its own compile cache and port base, so the four engines never share
            # a file or a port.
            PIDS=()
            for i in $(seq 0 $((NGPU - 1))); do
                CUDA_VISIBLE_DEVICES=$i VLLM_CACHE_ROOT=$CACHE/vllm-gpu$i VLLM_PORT=$((29600 + 50 * i)) \
                    "$VLLM_PY" -u train/bon.py gen "${ARGS[@]}" --shard "$i/$NGPU" \
                    > "logs/pf_train-$SLURM_JOB_ID.gen$i.log" 2>&1 &
                PIDS+=($!)
            done
            CODE=0
            for p in "${PIDS[@]}"; do wait "$p" || CODE=$?; done
            tail -n 3 logs/pf_train-"$SLURM_JOB_ID".gen*.log
            [ "$CODE" -eq 3 ] && incomplete gen
            [ "$CODE" -ne 0 ] && { echo "[train.slurm] gen failed (exit $CODE), see logs/pf_train-$SLURM_JOB_ID.gen*.log"; exit "$CODE"; }
            ;;
        rgen)
            # recover.py gen: on-policy samples on drift contexts (recovery DPO), one process per GPU, then parse
            ARGS=(--run "$RUN" --n "${N:-6}" --model-path "${MODEL_PATH:?set MODEL_PATH for rgen}" --deadline "$DEADLINE")
            [ -n "${SEED:-}" ] && ARGS+=(--seed "$SEED")
            PIDS=()
            for i in $(seq 0 $((NGPU - 1))); do
                CUDA_VISIBLE_DEVICES=$i VLLM_CACHE_ROOT=$CACHE/vllm-gpu$i VLLM_PORT=$((29600 + 50 * i)) \
                    "$VLLM_PY" -u train/recover.py gen "${ARGS[@]}" --shard "$i/$NGPU" \
                    > "logs/pf_train-$SLURM_JOB_ID.rgen$i.log" 2>&1 &
                PIDS+=($!)
            done
            CODE=0
            for p in "${PIDS[@]}"; do wait "$p" || CODE=$?; done
            tail -n 3 logs/pf_train-"$SLURM_JOB_ID".rgen*.log
            [ "$CODE" -eq 3 ] && incomplete rgen
            [ "$CODE" -ne 0 ] && { echo "[train.slurm] gen failed (exit $CODE), see logs/pf_train-$SLURM_JOB_ID.rgen*.log"; exit "$CODE"; }
            "$TRAIN_ENV/bin/python" -u train/recover.py parse --run "$RUN"
            ;;
        rmix)
            "$TRAIN_ENV/bin/python" -u train/recover.py mix --run "$RUN" --replay "${REPLAY:?set REPLAY for rmix}" \
                ${RATIO:+--ratio "$RATIO"}
            ;;
        judge:*)
            CODE=0
            VLLM_CACHE_ROOT=$CACHE/vllm "$VLLM_PY" -u train/bon.py judge --run "$RUN" --judge "${step#judge:}" \
                --deadline "$DEADLINE" || CODE=$?
            [ "$CODE" -eq 3 ] && incomplete "$step"
            [ "$CODE" -ne 0 ] && exit "$CODE"
            ;;
        select)
            "$TRAIN_ENV/bin/python" -u train/select.py --run "$RUN" ${MARGIN:+--margin "$MARGIN"}
            ;;
        sft|dpo|awr)
            TAG=${TAG:?set TAG for $step}
            SCRIPT=(train/$step.py)
            case $step in
                sft) DEFAULT_DATA=$RUN/select/sft.jsonl ;;
                dpo) DEFAULT_DATA=$RUN/select/dpo.jsonl ;;
                awr) DEFAULT_DATA=$RUN/awr/awr.jsonl; SCRIPT=(train/awr.py train)
                     # built once: a resubmitted job must train on the same file
                     [ -n "${DATA:-}" ] || [ -f "$DEFAULT_DATA" ] || "$TRAIN_ENV/bin/python" -u train/awr.py data --run "$RUN" ;;
            esac
            ARGS=(--data ${DATA:-$DEFAULT_DATA} --tag "$TAG" --deadline "$DEADLINE")
            [ -n "${BASE:-}" ] && ARGS+=(--base "$BASE")
            # shellcheck disable=SC2086
            "$TRAIN_ENV/bin/torchrun" --standalone --nproc_per_node "$NGPU" "${SCRIPT[@]}" "${ARGS[@]}" ${EXTRA:-}
            STATUS=/work/nvme/bbmr/kseo1/models/olmo3-7b-pf-$step-$TAG/train/status.json  # unless EXTRA moves it
            STATE=$("$TRAIN_ENV/bin/python" -c "import json,sys; print(json.load(open(sys.argv[1]))['state'])" \
                "$STATUS" 2>/dev/null || echo unknown)
            echo "[train.slurm] $step $TAG: $STATE"
            [ "$STATE" = merged ] || incomplete "$step"
            ;;
        *) echo "[train.slurm] unknown step $step"; exit 2 ;;
    esac
done
echo "[train.slurm] all steps done ($(date))"
