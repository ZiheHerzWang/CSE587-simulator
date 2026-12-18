#!/bin/bash
#SBATCH --account=bbmr-delta-gpu
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=00:58:00
#SBATCH --job-name=ip_judge
#SBATCH --output=logs/ip_%x-%j.log

# Qwen3.6-35B-A3B, tensor parallel over 4 GPUs: the reply judge on every scene reply (run.py judge). Submit from
# interp_pilot/ after gen is done; resubmit until the log's last line reads "[status] judge: 0 calls pending".
set -euo pipefail
cd /scratch/bbmr/zwang60/w2v_video/CSE587/project/interp_pilot
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
/work/nvme/bbmr/zwang60/envs/vllm/bin/python -u run.py "${PHASE:-judge}"  # PHASE=qstory for the Qwen story readings
