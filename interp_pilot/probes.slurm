#!/bin/bash
#SBATCH --account=bbmr-delta-gpu
#SBATCH --partition=gpuH200x8-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=00:58:00
#SBATCH --job-name=ip_probes
#SBATCH --output=logs/ip_%x-%j.log

# Probes, controls and baselines (PLAN2 Task 6). Needs exactly one COMPLETE acts run and tokval PASS. One unit =
# one probe at one layer, all five domains; a unit file appears only when complete, and no unit starts in the last
# 5 minutes. Resubmit until the last log line reads "[status] probes: 220/220 units COMPLETE".
set -euo pipefail
cd /scratch/bbmr/zwang60/w2v_video/CSE587/project/interp_pilot
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
/work/nvme/bbmr/zwang60/envs/vllm/bin/python -u probes.py --deadline $(( $(date +%s) + 56 * 60 ))
