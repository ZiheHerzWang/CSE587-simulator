#!/bin/bash
#SBATCH --account=bbmr-delta-gpu
#SBATCH --partition=gpuH200x8-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=00:58:00
#SBATCH --job-name=ip_tokval
#SBATCH --output=logs/ip_%x-%j.log

# Token-reconstruction check (PLAN2 Task 1): vLLM regenerates 512 probe-train samples with ids, then transformers
# compares original-id and re-tokenized forwards. Two processes, so vLLM's GPU memory is released before transformers
# loads. Each phase writes its outputs once; a resubmission runs only the phase whose output is missing. Read
# results/tokval/report.txt: a FAIL stops plan 2 until the user decides.
set -euo pipefail
cd /scratch/bbmr/zwang60/w2v_video/CSE587/project/interp_pilot
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
PY=/work/nvme/bbmr/zwang60/envs/vllm/bin/python
[ -f results/tokval/samples.jsonl ] || $PY -u tokval.py gen
[ -f results/tokval/report.txt ] || $PY -u tokval.py compare
