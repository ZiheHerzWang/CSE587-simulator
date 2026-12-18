#!/bin/bash
#SBATCH --account=bbmr-delta-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=55G
#SBATCH --time=00:58:00
#SBATCH --job-name=ip_steer1
#SBATCH --output=logs/ip_%x-%j.log

# The gen step of steer.slurm on one GPU, for the shards (0-3) named on the command line; a single GPU starts much
# sooner than four on one node. Give each job its own shards, and never run it next to steer.slurm: two processes on
# one shard would write the same file. Resumes. When all four shards are complete, steer.slurm judges and reports.
#   sbatch --partition=gpuA100x4-interactive steer_small.slurm 0 1
set -euo pipefail
[ "$#" -gt 0 ] || { echo "name the shards, e.g. 0 1"; exit 1; }
cd /scratch/bbmr/zwang60/w2v_video/CSE587/project/interp_pilot
export TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
for i in "$@"; do
    /work/nvme/bbmr/zwang60/envs/vllm/bin/python -u steer.py gen --shard "$i/4" --batch 32
done
echo "[steer] shards $* done"
