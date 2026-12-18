#!/bin/bash
#SBATCH --account=bbmr-delta-gpu
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:58:00
#SBATCH --job-name=ip_gen
#SBATCH --output=logs/ip_%x-%j.log

# OLMo 3 7B on one GPU: A0 story judge + all scene replies (run.py gen). Submit from interp_pilot/ and resubmit
# until the log's last line reads "[status] gen: 0 calls pending".
set -euo pipefail
cd /scratch/bbmr/zwang60/w2v_video/CSE587/project/interp_pilot
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
/work/nvme/bbmr/zwang60/envs/vllm/bin/python -u run.py "${PHASE:-gen}"  # PHASE=ipip for the IPIP-50 self-report
