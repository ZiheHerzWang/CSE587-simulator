#!/bin/bash
#SBATCH --account=bbmr-delta-gpu
#SBATCH --partition=gpuA100x4-interactive,gpuA100x8-interactive,gpuH200x8-interactive,gpuA40x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=220G
#SBATCH --time=00:58:00
#SBATCH --job-name=ip_steer
#SBATCH --output=logs/ip_%x-%j.log

# STEER.md: OLMo replies for seven arms (one process per GPU), the Qwen reply judge (all 4 GPUs), then the report.
# Every step resumes: if the last log line is not "[steer] done", submit the same command again.
set -euo pipefail
cd /scratch/bbmr/zwang60/w2v_video/CSE587/project/interp_pilot
PY=/work/nvme/bbmr/zwang60/envs/vllm/bin/python
export TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
$PY -u steer.py prepare
PIDS=()
for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$i $PY -u steer.py gen --shard "$i/4" > "logs/ip_steer-$SLURM_JOB_ID.gen$i.log" 2>&1 &
    PIDS+=($!)
done
CODE=0
for p in "${PIDS[@]}"; do wait "$p" || CODE=$?; done
tail -n 2 logs/ip_steer-"$SLURM_JOB_ID".gen*.log
[ "$CODE" -eq 0 ] || { echo "[steer] gen failed (exit $CODE)"; exit "$CODE"; }
$PY -u steer.py judge
$PY -u steer.py report
echo "[steer] done"
