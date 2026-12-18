#!/bin/bash
#SBATCH --account=bbmr-delta-gpu
#SBATCH --partition=gpuH200x8-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=00:58:00
#SBATCH --job-name=ip_acts
#SBATCH --output=logs/ip_%x-%j.log

# Residual-stream extraction (PLAN2 Task 3). Needs results/tokval/report.txt = PASS. Resumable by chunk; a resume
# whose configuration differs in anything (model files, tokenizer, code, inputs, GPU type) stops. Resubmit until the
# last log line reads "[status] acts: 142/142 chunks COMPLETE".
set -euo pipefail
cd /scratch/bbmr/zwang60/w2v_video/CSE587/project/interp_pilot
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
/work/nvme/bbmr/zwang60/envs/vllm/bin/python -u acts.py
