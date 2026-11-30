#!/bin/bash
# Resubmit train/grpo.slurm on gpuA100x8-interactive until its status.json says merged (interactive jobs end after
# 58 minutes; the partition takes one job per user, so Slurm cannot chain them). Stops after MAX_JOBS, or when two
# jobs in a row leave status.json unchanged (a crash loop). Run detached from bigfive_pilot/:
#   TAG=dpo1-g1 BASE=olmo3-7b-pf-dpo-first-lr5e5 setsid nohup bash train/relay_grpo.sh > logs/relay_grpo.log 2>&1 &
set -u
cd /scratch/bbmr/kseo1/course/cse587/CSE587-simulator/bigfive_pilot
PART=gpuA100x8-interactive; MAX_JOBS=${MAX_JOBS:-6}
STATUS=/work/nvme/bbmr/kseo1/models/olmo3-7b-pf-grpo-${TAG:?set TAG}/train/status.json
state() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['state'])" "$STATUS" 2>/dev/null || echo new; }
sig() { md5sum "$STATUS" 2>/dev/null | cut -d' ' -f1 || echo none; }
busy() { local out; out=$(squeue -u "$USER" -p "$PART" -h -o %i 2>/dev/null) || return 0; [[ -n "$out" ]]; }
stalled=0; last=$(sig)
for job in $(seq 1 "$MAX_JOBS"); do
    while busy; do sleep 120; done
    if [[ $(state) == merged ]]; then echo "$(date +%FT%T) merged: done"; exit 0; fi
    now=$(sig)
    if [[ "$now" == "$last" ]]; then stalled=$((stalled + 1)); else stalled=0; fi
    if (( stalled >= 2 )); then echo "$(date +%FT%T) two jobs left status.json unchanged; read logs/pf_grpo-*.log. Stopping."; exit 1; fi
    last=$now
    jid=$(sbatch --parsable train/grpo.slurm) && echo "$(date +%FT%T) job $job: submitted $jid (state $(state))" || echo "$(date +%FT%T) submit failed"
    sleep 300
done
echo "$(date +%FT%T) stopped after $MAX_JOBS jobs"
