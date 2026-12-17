# Shared helpers for relaying long runs through Delta's interactive GPU partitions, which allow one job per user and
# partition and about an hour per job. drift.slurm, calib.slurm and drift_judge3.slurm resume from their logs, so a
# chain simply resubmits until the run writes its .DONE file. A job goes to whichever partition in PARTS holds none of
# our jobs; the check and the sbatch run under one lock, so two chains never race for a slot.
# Source it: . tools/relay/lib.sh
RELAY=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$RELAY/../.." && pwd)
PARTS=${PARTS:-"gpuA100x8-interactive gpuH200x8-interactive"}
LOCK=$RELAY/submit.lock
BF=$ROOT/bigfive_pilot
DP=$ROOT/drift_pilot
log() { echo "$(date +%FT%T) $*"; }
ended() { sacct -n -X -j "$1" -o State 2>/dev/null | grep -qE "COMPLETED|FAILED|CANCELLED|TIMEOUT|OUT_OF_ME|NODE_FAIL|PREEMPTED"; }
state() { sacct -n -X -j "$1" -o State 2>/dev/null | head -1 | tr -d ' '; }
# A job of ours that fails on H200 writes h200.bad, and every chain then leaves that partition out.
H200=gpuH200x8-interactive
H200_BAD=$RELAY/h200.bad
free() { local p o; for p in $PARTS; do [[ $p == "$H200" && -e $H200_BAD ]] && continue; o=$(squeue -u "$USER" -p "$p" -h -o %i 2>/dev/null) || continue; [[ -z "$o" ]] && { echo "$p"; return 0; }; done; return 1; }
part_of() { sacct -n -X -j "$1" -o Partition%30 2>/dev/null | head -1 | tr -d ' '; }
# h200_failed ID LOG: true when the job ran on H200 and failed or logged a traceback; marks H200 bad
h200_failed() {
    [[ "$(part_of "$1")" == "$H200" ]] || return 1
    if [[ "$(state "$1")" == FAILED ]] || grep -q "Traceback (most recent call last)" "$2" 2>/dev/null; then
        date > "$H200_BAD"; log "$1 failed on $H200 (see $2); that partition is left out from now on"; return 0
    fi
    return 1
}
# submit DIR sbatch-args...: prints the job id once a slot was free and sbatch took the job
submit() {
    local dir=$1; shift
    local j
    while true; do
        j=$( (flock 9; p=$(free) || exit 1; cd "$dir" && sbatch --parsable -p "$p" --time=00:58:00 "$@") 9>"$LOCK" ) && [[ -n "$j" ]] && { echo "$j"; return 0; }
        sleep 120
    done
}
# wait_job ID: until it ended, then a minute for sacct and the log
wait_job() { sleep 60; until ended "$1"; do sleep 120; done; sleep 30; }
