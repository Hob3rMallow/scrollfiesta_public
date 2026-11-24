#!/usr/bin/env bash
# remote_run.sh -- the remote half of scripts/orchestrator/remote_job.py (configs/machines.json): runs one job on this
# machine and leaves its state in files, so a controller that only has ssh can follow, stop and collect it.
# Started detached from the mirror root:  bash scripts/orchestrator/remote_run.sh JOBDIR LEASE_S [MIN_FREE_GIB]
#   JOBDIR/cmd.sh   the job (written by the controller); run in its own session, its output -> JOBDIR/log
#   JOBDIR/lease    touched by the controller on every poll; older than LEASE_S = the controller is gone: the job is
#                   stopped (TERM, then KILL after 30 s) -- a hard kill of the local orchestrator job cannot be caught
#   JOBDIR/stop     created by the controller (the orchestrator's graceful stop): TERM to the job's process group
#   JOBDIR/pid      the job's pid = its process group (setsid)
#   JOBDIR/{runner,command}_identity.json  PID, Linux start ticks and boot ID
#   MIN_FREE_GIB    optional disk reserve, checked before launch and every 5 seconds
#   JOBDIR/exit.json  written last, atomically: {"exit": N, "reason": "exited|stopped|lease_expired", "ended": UTC}
set -u
JOB=$1
LEASE=${2:-1800}
MIN_FREE_GB=${3:-0}
write_exit() {
    if printf '{"exit": %d, "reason": "%s", "ended": "%s"}\n' "$1" "$2" "$(date -u +%FT%TZ)" > "$JOB/exit.json.tmp"; then
        mv "$JOB/exit.json.tmp" "$JOB/exit.json" || return 74
    else
        rm -f -- "$JOB/exit.json.tmp"
        echo '[remote_run] could not write completion record; controller must report lost completion' >&2
        return 74
    fi
}
disk_low() {
    [ "$MIN_FREE_GB" -gt 0 ] || return 1
    FREE_KIB=$(df -Pk -- "$JOB" | awk 'END {print $4}')
    # An unreadable filesystem probe also refuses admission.
    [ -n "$FREE_KIB" ] && [ "$FREE_KIB" -ge $((MIN_FREE_GB * 1024 * 1024)) ] && return 1
    return 0
}
touch "$JOB/lease" || exit 97
# Refuse to launch if the controller could not identify us after a disk failure.
python3 scripts/orchestrator/remote_status.py --identity "$$" > "$JOB/runner_identity.json" || exit 97
if disk_low; then
    echo "[remote_run] disk floor ${MIN_FREE_GB} GiB: refusing to start" >> "$JOB/log"
    write_exit 75 disk_floor
    exit $?
fi
setsid bash "$JOB/cmd.sh" > "$JOB/log" 2>&1 < /dev/null &
PID=$!                                   # setsid in a non-leader child execs in place: pid = sid = pgid
echo "$PID" > "$JOB/pid"
python3 scripts/orchestrator/remote_status.py --identity "$PID" > "$JOB/command_identity.json"
reason=exited

stop_group() {                           # TERM the job's process group, KILL what is left after 30 s
    kill -TERM -- "-$PID" 2>/dev/null
    for _ in $(seq 30); do kill -0 "$PID" 2>/dev/null || return; sleep 1; done
    kill -KILL -- "-$PID" 2>/dev/null
}

while kill -0 "$PID" 2>/dev/null; do
    sleep 5
    if [ -e "$JOB/stop" ] && [ "$reason" = exited ]; then
        reason=stopped
        echo "[remote_run] stop requested: TERM to the job's process group" >> "$JOB/log"
        stop_group
    fi
    if [ "$reason" = exited ] && disk_low; then
        reason=disk_floor
        echo "[remote_run] disk floor ${MIN_FREE_GB} GiB: stopping the job before the filesystem fills" >> "$JOB/log"
        stop_group
    fi
    age=$(( $(date +%s) - $(stat -c %Y "$JOB/lease") ))
    if [ "$age" -gt "$LEASE" ] && [ "$reason" = exited ]; then
        reason=lease_expired
        echo "[remote_run] lease expired (no controller for ${age} s > ${LEASE} s): stopping the job" >> "$JOB/log"
        stop_group
    fi
done
wait "$PID"
rc=$?
write_exit "$rc" "$reason"
