#!/usr/bin/env bash
# serve_test.sh -- the orchestrator served on Linux, end to end (the toolchain port, 2026-10-13; docs/toolchain-port.md).
#
# Real jobs through the client: one that succeeds and one that fails; one its memory cap kills; one killed by hand,
# leaving no process behind; one whose command leaves an orphan, which holds the job open until it ends; a status
# report from inside a job; a service killed hard (SIGKILL) and restarted while a job runs -- the new service re-opens
# the job from its job file and settles it; and a handover, after which the service has exited.
# Scratch under <repo>/selftest/, removed after a pass, kept on a failure.
#
#   scripts/orchestrator/serve_test.sh [orchestrator binary]     default: build/cmake/linux-gcc/bin/orchestrator
#   ORCH_TEST_PORT=18791 (default)
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
EXE=${1:-$ROOT/build/cmake/linux-gcc/bin/orchestrator}
EXE=$(cd "$(dirname "$EXE")" && pwd)/$(basename "$EXE")
PORT=${ORCH_TEST_PORT:-18791}
W=$ROOT/selftest/orch_serve_test_$$
mkdir -p "$W/configs/orchestrator"
cat > "$W/configs/orchestrator/orchestrator.json" <<EOF
{"port": $PORT, "state_dir": "state", "memory_reserve_gb": 1, "cpu_fraction": 0.5, "mem_cap_margin": 0.1,
 "stop_grace_s": 10, "tick_s": 0.5, "recovery_hold_s": 0, "slots": {}}
EOF
export ORCH_PORT=$PORT ORCH_OWNER=serve_test
fails=0
ok()  { echo "  ok    $*"; }
bad() { echo "  FAIL  $*"; fails=$((fails + 1)); }
orch() { "$EXE" "$@" 2>>"$W/client.log"; }
jid() { grep -o '"id": *[0-9]*' | head -1 | grep -o '[0-9]*$'; }
field() { orch show "$1" | grep -o "\"$2\": *\"[^\"]*\"" | head -1 | sed 's/^[^:]*: *"//; s/"$//'; }
serve() {
    (cd "$W" && setsid "$EXE" serve configs/orchestrator/orchestrator.json >> "$W/serve.log" 2>&1 < /dev/null & echo $! > "$W/serve.pid")
    for _ in $(seq 1 100); do orch ping > /dev/null && return 0; sleep 0.2; done
    return 1
}
running_within() {      # running_within <id> <seconds>
    for _ in $(seq 1 $(( $2 * 5 ))); do [ "$(field "$1" state)" = running ] && return 0; sleep 0.2; done
    return 1
}
submit() {              # submit <name> <mem GB> <command...>
    local name=$1 mem=$2
    shift 2
    orch run --name "$name" --mem "$mem" --threads 1 -- "$@" | jid
}

echo "orchestrator serve test: $EXE, port $PORT, scratch $W"
serve && ok "the service answers" || { bad "the service did not start (serve.log below)"; cat "$W/serve.log"; exit 1; }

id=$(submit ok 0.2 "$EXE" testchild exit 0)
orch wait "$id" 60 > /dev/null && ok "a job succeeds ($id)" || bad "job $id: $(field "$id" state) $(field "$id" reason)"
id=$(submit fail 0.2 "$EXE" testchild exit 5)
orch wait "$id" 60 > /dev/null
[ "$(field "$id" state)" = failed ] && field "$id" reason | grep -q "exit 5" && ok "a job fails with its exit code ($id)" ||
    bad "job $id: $(field "$id" state) $(field "$id" reason)"

id=$(submit cap 0.1 "$EXE" testchild hold 600 30)
orch wait "$id" 60 > /dev/null
reason=$(field "$id" reason)
if [ "$(field "$id" state)" = failed ] && echo "$reason" | grep -q "exit 137" && echo "$reason" | grep -q "memory cap" &&
   orch log "$id" | grep -q "memory cap exceeded"; then ok "its memory cap ends a job that holds 600 MB on a 0.11 GB cap ($id: $reason)"
else bad "cap job $id: $(field "$id" state) $reason"; fi

id=$(submit killme 0.2 "$EXE" testchild sleep 61)
running_within "$id" 20 || bad "job $id did not start"
orch kill "$id" > /dev/null
orch wait "$id" 30 > /dev/null
sleep 0.5
if [ "$(field "$id" state)" = cancelled ] && ! pgrep -f "testchild sleep 61" > /dev/null; then ok "kill ends a job and every process of it ($id)"
else bad "killed job $id: $(field "$id" state); left: $(pgrep -af 'testchild sleep 61')"; fi

id=$(submit orphan 0.2 "$EXE" testchild spawn 4)
t0=$(date +%s)
orch wait "$id" 60 > /dev/null
dt=$(( $(date +%s) - t0 ))
[ "$(field "$id" state)" = succeeded ] && [ "$dt" -ge 3 ] && ok "a command's orphan holds its job open until it ends (${dt} s, $id)" ||
    bad "orphan job $id: $(field "$id" state) after $dt s"

# (a report sent in the job's first instants can beat the launch's bookkeeping -- "belongs to no running job" -- on
# either OS: the job reports after a second)
id=$(submit report 0.2 sh -c "sleep 1; \"$EXE\" report --stage hello from inside; sleep 3")
running_within "$id" 20
sleep 2.5
[ "$(field "$id" stage)" = hello ] && ok "a process of a job reports its stage ($id)" || bad "report job $id: stage '$(field "$id" stage)'"
orch wait "$id" 30 > /dev/null

id=$(submit restart 0.2 "$EXE" testchild sleep 8)
running_within "$id" 20 || bad "job $id did not start"
kill -9 "$(cat "$W/serve.pid")"
sleep 1
serve && ok "the service restarts after a SIGKILL" || bad "no service after the restart"
if [ "$(field "$id" state)" = running ] && [ "$(field "$id" supervision)" = "job object" ]; then ok "the restarted service re-opens the running job from its job file ($id)"
else bad "after the restart job $id: $(field "$id" state) via '$(field "$id" supervision)'"; fi
orch wait "$id" 30 > /dev/null && ok "and settles it when it ends ($id)" || bad "job $id: $(field "$id" state) $(field "$id" reason)"

pid=$(cat "$W/serve.pid")
orch handover 30 > /dev/null
for _ in $(seq 1 50); do kill -0 "$pid" 2> /dev/null || break; sleep 0.2; done
kill -0 "$pid" 2> /dev/null && { bad "the service still runs after a handover"; kill "$pid"; } || ok "a handover ends the service"
left=$(pgrep -af "$EXE (shim|testchild)")
[ -z "$left" ] && ok "no process of any job is left" || bad "left behind: $left"

if [ "$fails" -eq 0 ]; then
    echo "orchestrator serve test: PASS"
    rm -rf "$W"
    exit 0
fi
echo "orchestrator serve test: $fails failure(s); scratch kept: $W"
exit 1
