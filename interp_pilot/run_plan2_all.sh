#!/bin/bash
# Plan 2 relay (login node; the computer can be closed). Order, one GPU job of this relay at a time:
#   qstory (judge.slurm, PHASE=qstory) -> ipip (gen.slurm, PHASE=ipip) -> audit (CPU) -> tokval -> acts
#   -> [stop: probes waits for the independent audit and the user's approval] -> probes -> report (CPU)
# Every resource setting comes from the job scripts' own #SBATCH lines; nothing is overridden.
#
#   cd /scratch/bbmr/zwang60/w2v_video/CSE587/project/interp_pilot
#   nohup bash run_plan2_all.sh > /dev/null 2>&1 &                          run up to the probes gate
#   nohup bash run_plan2_all.sh --resume-probes <FINGERPRINT> > /dev/null 2>&1 &   after the audit and approval
#   bash run_plan2_all.sh --status        fingerprint, whether a relay runs, recent events (reads only)
#   bash run_plan2_all.sh --dry-run       stage states and the next action (submits and writes nothing)
#   bash run_plan2_all.sh --refreeze      after an approved code change: new fingerprint (the old file is kept)
# Progress: tail -f relay/logs/latest.log; the table of events: relay/events.tsv.
#
# A stage counts as done only when relay_check.py says so with the pipeline's own validation (run.py status,
# audit, the tokval gate, manifests with sha256, acts.validate, run configs, the report's parts); its artifact hashes
# are then recorded once in relay/state/<stage>.json and verified on every later run. A job that times out (or
# is preempted) is resubmitted while it makes progress; two submissions in a row without progress, any other job
# end (FAILED, OUT_OF_MEMORY, CANCELLED, ...), a failed check or a changed fingerprint stops the relay. It never
# edits code, settings or data. Rerunning the same command resumes; completed stages are checked, not recomputed.
set -uo pipefail
HERE=/scratch/bbmr/zwang60/w2v_video/CSE587/project/interp_pilot
PY=/work/nvme/bbmr/zwang60/envs/vllm/bin/python

# Test doubles (fake Slurm and checker) are accepted only in test mode, with a separate state folder.
for v in RELAY_DIR RELAY_CHECK RELAY_SBATCH RELAY_SQUEUE RELAY_SACCT RELAY_POLL; do
    if [[ -n "${!v:-}" && "${RELAY_TEST:-}" != 1 ]]; then echo "$v is set: test overrides need RELAY_TEST=1; not starting" >&2; exit 3; fi
done
DIR=${RELAY_DIR:-$HERE/relay}
if [[ "${RELAY_TEST:-}" == 1 && "$DIR" == "$HERE/relay" ]]; then echo "test mode must not use $HERE/relay" >&2; exit 3; fi
CHECK=${RELAY_CHECK:-"$PY $HERE/relay_check.py"}
SBATCH=${RELAY_SBATCH:-sbatch}; SQUEUE=${RELAY_SQUEUE:-squeue}; SACCT=${RELAY_SACCT:-sacct}; POLL=${RELAY_POLL:-300}

STAGES=(qstory ipip audit tokval acts probes report)
declare -A SCRIPT=([qstory]=judge.slurm [ipip]=gen.slurm [tokval]=tokval.slurm [acts]=acts.slurm [probes]=probes.slurm)
declare -A PHASE_OF=([qstory]=qstory [ipip]=ipip)
declare -A PART NAME
for s in "${!SCRIPT[@]}"; do
    PART[$s]=$(sed -n 's/^#SBATCH --partition=//p' "$HERE/${SCRIPT[$s]}" | head -1)
    NAME[$s]=$(sed -n 's/^#SBATCH --job-name=//p' "$HERE/${SCRIPT[$s]}" | head -1)
done
RELAY_NAMES=" ${NAME[*]} "

MODE=run; AUTH=""
case "${1:-}" in
    "") ;;
    --resume-probes) AUTH=${2:-}; [[ -n "$AUTH" ]] || { echo "--resume-probes needs the fingerprint" >&2; exit 3; } ;;
    --dry-run) MODE=dry ;;
    --status) MODE=status ;;
    --refreeze) MODE=refreeze ;;
    *) sed -n '2,13p' "$0"; exit 3 ;;
esac

say() { echo "$(date +%FT%T) $*"; }
flat() { tr '\n\t' '  ' | cut -c1-400; }
event() {  # stage event job slurm_state done total message
    [[ -s "$DIR/events.tsv" ]] || printf 'time\tstage\tevent\tjob\tslurm_state\tdone\ttotal\tmessage\n' > "$DIR/events.tsv"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%FT%T)" "$1" "$2" "$3" "$4" "$5" "$6" "$7" >> "$DIR/events.tsv"
    say "[$1] $2${3:+ job $3}${4:+ $4}${5:+ $5/$6}${7:+: $7}"
}
job_log() { echo "$HERE/logs/ip_${NAME[$1]}-$2.log"; }
stop() {  # stage job message
    event "$1" stop "${2:-}" "" "${C_DONE:-}" "${C_TOTAL:-}" "$3"
    if [[ -n "${2:-}" && -f "$(job_log "$1" "$2")" ]]; then say "last lines of $(job_log "$1" "$2"):"; tail -n 25 "$(job_log "$1" "$2")"; fi
    say "STOPPED at $1. Nothing was retried or changed; read the message above, decide, then rerun the same command."
    exit 1
}
check() {  # stage -> C_STATE C_DONE C_TOTAL C_MSG, from relay_check.py; its full output goes to a log file
    local log out rc
    log="$DIR/logs/check_$1_$(date +%Y%m%d-%H%M%S).log"
    [[ $MODE == dry ]] && log=/dev/null
    out=$($CHECK status "$1" 2> >(cat >> "$log")); rc=$?
    [[ $MODE == dry ]] || echo "$out" >> "$log"
    C_STATE=""; C_DONE=${C_DONE:-0}; C_TOTAL=${C_TOTAL:-0}
    IFS=$'\t' read -r C_STATE C_DONE C_TOTAL C_MSG <<< "$(echo "$out" | tail -1)"
    if (( rc != 0 )); then C_STATE=failed; C_MSG="the check itself stopped (exit $rc); see $log"; fi
    case $C_STATE in complete|incomplete|failed) ;; *) C_STATE=failed; C_MSG="unreadable check output: $(echo "$out" | tail -1 | flat)" ;; esac
}
verify() {  # [--fast]: the code and inputs (and, without --fast, the model files) must equal the frozen fingerprint
    local out
    out=$($CHECK freeze "$DIR" "$@" 2>&1) || stop "${STAGE:-relay}" "" "fingerprint check failed: $(echo "$out" | tail -2 | flat)"
    [[ "$(echo "$out" | tail -1)" == "$FP" ]] || stop "${STAGE:-relay}" "" "fingerprint is $(echo "$out" | tail -1), frozen $FP"
}
finish() {  # stage jobs: record the artifact hashes once (later runs verify them), then log completion
    local out
    out=$($CHECK record "$1" "$DIR" "${2:-}" 2>&1) || stop "$1" "" "artifact record check failed: $(echo "$out" | tail -2 | flat)"
    event "$1" complete "" "" "$C_DONE" "$C_TOTAL" "$C_MSG"
}
my_jobs() { $SQUEUE -h -u "$USER" -o '%i|%j|%P' 2>/dev/null; }
blocking() {  # my jobs that must end first: any job of this relay, or any job of mine in the target partition
    local out
    out=$(my_jobs) || { echo "squeue failed"; return; }
    echo "$out" | awk -F'|' -v p="$1" -v names="$RELAY_NAMES" 'NF == 3 && ($3 == p || index(names, " " $2 " ")) {print}'
}
wait_clear() {
    local b last=""
    while b=$(blocking "$1"); [[ -n "$b" ]]; do
        [[ "$b" != "$last" ]] && say "[$STAGE] waiting for: $(echo "$b" | flat)"
        last=$b
        sleep "$POLL"
    done
}
in_queue() { local out; out=$(my_jobs) || return 0; echo "$out" | grep -q "^$1|"; }
wait_job() {  # jid -> S, the final Slurm state (UNKNOWN if accounting never shows one)
    local n=0
    while in_queue "$1"; do sleep "$POLL"; done
    while :; do
        S=$($SACCT -j "$1" -X -n -P -o State,ExitCode 2>/dev/null | head -1 | cut -d'|' -f1 | awk '{print $1}')
        case $S in ""|PENDING|RUNNING|REQUEUED|RESIZING|SUSPENDED|COMPLETING|CONFIGURING) ;; *) return ;; esac
        (( ++n > 30 )) && { S=UNKNOWN; return; }
        sleep $(( POLL < 60 ? POLL : 60 ))
    done
}
reason() {  # stage jid: what the job log says, for the stop message
    local f; f=$(job_log "$1" "$2")
    [[ -f "$f" ]] || return 0
    if grep -qE 'OutOfMemoryError|CUDA out of memory' "$f"; then echo "; log: GPU out of memory"
    elif grep -qE 'config differs|resume refused|unfinished run|differs from the one tokval validated' "$f"; then echo "; log: version or config conflict"
    elif grep -qE 'missing or differs from its manifest hash|non-finite|FAILED validation' "$f"; then echo "; log: integrity check failed"
    elif grep -q 'Traceback' "$f"; then echo "; log: $(grep -E '^[A-Za-z]*(Error|Exception)' "$f" | tail -1 | flat)"
    fi
}
submit() {  # stage -> JID; waits while the partition or this relay is busy; a QOS refusal is retried
    local stage=$1 out rc tries=0
    while :; do
        wait_clear "${PART[$stage]}"
        verify --fast
        if [[ -n "${PHASE_OF[$stage]:-}" ]]; then
            out=$(cd "$HERE" && PHASE=${PHASE_OF[$stage]} $SBATCH --parsable "${SCRIPT[$stage]}" 2>&1); rc=$?
        else
            out=$(cd "$HERE" && env -u PHASE $SBATCH --parsable "${SCRIPT[$stage]}" 2>&1); rc=$?
        fi
        if (( rc == 0 )) && [[ "$out" =~ ^[0-9]+ ]]; then JID=${BASH_REMATCH[0]}; return; fi
        if [[ "$out" =~ QOSMaxSubmitJobPerUserLimit|Socket\ timed\ out|Unable\ to\ contact ]] && (( ++tries <= 288 )); then
            say "[$stage] sbatch refused for now ($(echo "$out" | flat)); retrying in $POLL s"
            sleep "$POLL"
            continue
        fi
        stop "$stage" "" "sbatch failed: $(echo "$out" | flat)"
    done
}
gate() {  # probes need the user's explicit approval of exactly this fingerprint
    if [[ -z "$AUTH" ]]; then
        event probes gate "" "" "" "" "waiting for the independent audit and the user's approval of fingerprint $FP"
        say "Paused before probes; earlier stages are complete and recorded. After the audit passes and you approve,"
        say "  cd $HERE && nohup bash run_plan2_all.sh --resume-probes $FP > /dev/null 2>&1 &"
        exit 0
    fi
    [[ "$AUTH" == "$FP" ]] || stop probes "" "the given authorization $AUTH does not match the frozen fingerprint $FP"
    if [[ -z "${AUTH_LOGGED:-}" ]]; then event probes authorized "" "" "" "" "user authorization for fingerprint $FP"; AUTH_LOGGED=1; fi
}
run_gpu() {
    local stage=$1 before stall=0 jobs=""
    STAGE=$stage
    event "$stage" start "" "" "" "" "${SCRIPT[$stage]}${PHASE_OF[$stage]:+ PHASE=${PHASE_OF[$stage]}}, partition ${PART[$stage]}"
    while :; do
        wait_clear ""  # this relay's own queued jobs end first (never duplicated); the partition matters only for submit
        check "$stage"
        [[ $C_STATE == complete ]] && { finish "$stage" "$jobs"; return; }
        [[ $C_STATE == failed ]] && stop "$stage" "" "$C_MSG"
        [[ $stage == probes ]] && gate
        before=$C_DONE
        submit "$stage"
        jobs=${jobs:+$jobs,}$JID
        event "$stage" submit "$JID" "" "$before" "$C_TOTAL" "${SCRIPT[$stage]}"
        wait_job "$JID"
        check "$stage"
        event "$stage" job_end "$JID" "$S" "$C_DONE" "$C_TOTAL" "$C_MSG"
        case $S in
            COMPLETED|TIMEOUT|PREEMPTED|NODE_FAIL|BOOT_FAIL) ;;
            *) stop "$stage" "$JID" "job $JID ended $S$(reason "$stage" "$JID"); check: $C_STATE $C_DONE/$C_TOTAL $C_MSG" ;;
        esac
        [[ $C_STATE == failed ]] && stop "$stage" "$JID" "$C_MSG"
        [[ $C_STATE == complete ]] && { finish "$stage" "$jobs"; return; }
        if (( C_DONE > before )); then stall=0; else stall=$((stall + 1)); fi
        (( stall >= 2 )) && stop "$stage" "$JID" "two submissions in a row without progress ($C_DONE/$C_TOTAL)"
    done
}
run_cpu() {  # audit runs whenever it is not yet recorded; the report only if no complete report exists
    local stage=$1 log
    STAGE=$stage
    event "$stage" start "" "" "" "" "login node, CPU"
    if [[ $stage == report || -f "$DIR/state/$stage.json" ]]; then
        check "$stage"
        [[ $C_STATE == complete ]] && { finish "$stage" ""; return; }
        [[ $C_STATE == failed ]] && stop "$stage" "" "$C_MSG"
    fi
    verify --fast
    log="$DIR/logs/${stage}_$(date +%Y%m%d-%H%M%S).log"
    event "$stage" run "" "" "" "" "$log"
    $CHECK run-cpu "$stage" "$log" || stop "$stage" "" "$stage exited $?; last lines of $log: $(tail -n 3 "$log" | flat)"
    check "$stage"
    [[ $C_STATE == complete ]] && { finish "$stage" ""; return; }
    stop "$stage" "" "after the run: $C_STATE $C_DONE/$C_TOTAL $C_MSG"
}

if [[ $MODE == status ]]; then
    [[ -f "$DIR/fingerprint.json" ]] && echo "frozen fingerprint: $(grep -o '"id": *"[0-9a-f]*"' "$DIR/fingerprint.json" | grep -o '[0-9a-f]\{16\}')" \
        || echo "not frozen yet"
    if [[ -f "$DIR/relay.lock" ]] && ! flock -n "$DIR/relay.lock" true; then echo "a relay is running"; else echo "no relay is running"; fi
    [[ -f "$DIR/events.tsv" ]] && tail -n 20 "$DIR/events.tsv" | cut -c1-250
    exit 0
fi

if [[ $MODE == dry ]]; then  # reads states only: no lock, no state folder, no submission
    if [[ -f "$DIR/fingerprint.json" ]]; then
        out=$($CHECK freeze "$DIR" --fast 2>&1) && echo "code and inputs match the frozen fingerprint $(echo "$out" | tail -1)" \
            || echo "code or inputs DIFFER from the frozen fingerprint: $(echo "$out" | tail -2 | flat)"
    else
        echo "not frozen yet: the first real run hashes code, inputs and both models' files (several minutes)"
    fi
    echo "my queued jobs: $(my_jobs | flat)"
    for s in "${STAGES[@]}"; do
        if [[ $s == audit ]]; then  # the audit check reruns audit.audit(), which rewrites results/audit.txt
            if [[ -f "$DIR/state/audit.json" ]]; then echo "audit: recorded complete (the real run verifies it again)"; continue; fi
            echo "audit: not recorded yet"; echo "next: run audit.py (CPU)"; exit 0
        fi
        check "$s"
        echo "$s: $C_STATE $C_DONE/$C_TOTAL $C_MSG"
        [[ $C_STATE == complete ]] && continue
        if [[ $C_STATE == failed ]]; then echo "next: stop (the relay would report the message above)"
        elif [[ $s == report ]]; then echo "next: run report_a123.py (CPU)"
        elif [[ $s == probes ]]; then echo "next: probes need --resume-probes <fingerprint> after the audit and approval"
        else echo "next: submit ${SCRIPT[$s]}${PHASE_OF[$s]:+ (PHASE=${PHASE_OF[$s]})} on ${PART[$s]}"; fi
        exit 0
    done
    echo "next: nothing; every stage is complete"
    exit 0
fi

mkdir -p "$DIR/logs" "$DIR/state"
exec 9> "$DIR/relay.lock"
flock -n 9 || { echo "another run_plan2_all.sh holds $DIR/relay.lock; not starting" >&2; exit 3; }
LOG="$DIR/logs/relay_$(date +%Y%m%d-%H%M%S).log"
ln -sfn "$(basename "$LOG")" "$DIR/logs/latest.log"
echo "relay log: $LOG"
exec >> "$LOG" 2>&1
STAGE=relay
if [[ $MODE == refreeze ]]; then
    out=$($CHECK refreeze "$DIR" 2>&1) || { say "refreeze failed: $(echo "$out" | flat)"; exit 1; }
    FP=$(echo "$out" | tail -1)
    event relay refreeze "" "" "" "" "new fingerprint $FP; the previous file is kept as fingerprint_<old>_<time>.json"
    exit 0
fi
event relay start "" "" "" "" "pid $$ on $(hostname -s); log $LOG${AUTH:+; probes authorization given}"
say "checking code, inputs and model files against the frozen fingerprint (hashes about 80 GB of model files)"
out=$($CHECK freeze "$DIR" 2>&1) || stop relay "" "fingerprint check failed: $(echo "$out" | tail -2 | flat)"
FP=$(echo "$out" | tail -1)
say "fingerprint $FP"
for s in "${STAGES[@]}"; do
    if [[ -n "${SCRIPT[$s]:-}" ]]; then run_gpu "$s"; else run_cpu "$s"; fi
done
event relay done "" "" "" "" "every stage complete and recorded"
