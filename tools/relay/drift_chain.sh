#!/bin/bash
# Relays drift.slurm until a drift set is complete (drift_pilot/results/NAME.DONE).
#   bash tools/relay/drift_chain.sh NAME DAYS "MODEL:OUT:PARTNERS:FLAGS ..."
# e.g. bash tools/relay/drift_chain.sh r2 10 "olmo3-7b-pf-dpo-r2:results/long_r2_combo:partners_olmo3_dpo.json:notes-facts,persona-last"
# A job that dies on a node that is not ready (CUDA initialization errors) is retried; any other traceback stops it.
# SEED in the environment sets the sampling seed (drift.slurm --sampling-seed).
set -u
. "$(dirname "$0")/lib.sh"
NAME=$1; DAYS=$2; SETS=$3
DONE=$DP/results/$NAME.DONE
NODE_ERR="Error 802|system not yet initialized|Cannot re-initialize CUDA|no CUDA-capable device|CUDA driver version is insufficient"
n=0
until [ -e "$DONE" ]; do
    n=$((n + 1)); (( n > 24 )) && { log "not done after 24 jobs; stopping"; exit 1; }
    J=$(CONFIG=pilot EXTRA="--days $DAYS" DONE=$DONE SETS="$SETS" submit "$DP" --job-name=drift_$NAME drift.slurm)
    log "job $n: $J"; wait_job "$J"; log "$J: $(state "$J")"
    L=$DP/logs/drift-$J.log
    if grep -qE "$NODE_ERR" "$L" 2>/dev/null; then log "$J hit a node error; retrying"; sleep 300; continue; fi
    h200_failed "$J" "$L" && continue
    if grep -q "Traceback (most recent call last)" "$L" 2>/dev/null; then log "error in $L; stopping"; exit 1; fi
done
log "$NAME done"
