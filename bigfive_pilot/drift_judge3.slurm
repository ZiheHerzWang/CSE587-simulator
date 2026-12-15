#!/bin/bash
#SBATCH --account=bbmr-delta-gpu
#SBATCH --partition=gpuA100x8-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=00:58:00
#SBATCH --job-name=judge3
#SBATCH --output=/scratch/bbmr/kseo1/course/cse587/CSE587-simulator/bigfive_pilot/logs/judge3-%j.log

# drift_judge3.py: the evaluation-only third judge on drift sets. JUDGE_GROUPS holds ';'-separated "DAYS SET SET ..." groups
# (each SET is OUT:PARTNERS:FLAGS as in drift.py --sets); every group is one process call and the judge loads once per
# call that has work. Resumes from the judges_gptoss.jsonl files. Prints [judge3-complete] in each finished call.
#   JUDGE_GROUPS="10 results/long_r2_combo:partners_olmo3_dpo.json:notes-facts,persona-last; 5 results::" sbatch drift_judge3.slurm
set -euo pipefail
cd /scratch/bbmr/kseo1/course/cse587/CSE587-simulator/bigfive_pilot
PYTHON_BIN=/work/nvme/bbmr/kseo1/envs/vllm/bin/python
export OMP_NUM_THREADS=8 PYTHONNOUSERSITE=1 PYTHONPATH= TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export HF_HOME=/work/nvme/bbmr/kseo1/hf-home
export PYTORCH_ALLOC_CONF=expandable_segments:True
: "${JUDGE_GROUPS:?}"
nvidia-smi --query-gpu=name,memory.total --format=csv
IFS=';' read -ra GS <<< "$JUDGE_GROUPS"
for g in "${GS[@]}"; do
    read -ra W <<< "$g"
    "$PYTHON_BIN" -u drift_judge3.py judge --config pilot --days "${W[0]}" --sets "${W[@]:1}" --swap
done
