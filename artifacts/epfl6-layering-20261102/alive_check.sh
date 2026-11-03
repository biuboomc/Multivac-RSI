#!/bin/bash
# Is this epfl6 agent pod working, or wedged?
#
#   ./alive_check.sh <site_profile.json> <replica_name> [seconds_between_looks]
#
# The remote command tags itself with SELFMATCH and filters that out: the
# shell's own command line contains the search pattern, so without it the
# check reports itself as a running process -- the same trap as pgrep -f.
# The spawned grep needs dropping by name as well, since only the shell
# carries the tag.
#
# Neither trajectory journal answers this. The agent's goes quiet for the
# one-to-three hours between attempts, and the evaluator host's
# (<run>/evaluator_host/monitor_trajectory.jsonl) only fires while an
# evaluation is actually in flight, so after the startup reference scoring it
# sits unchanged for half an hour while the run is busy. The token ledger goes
# flat too, because the agent spends long stretches inside a single ABC call.
#
# The pod's process list does answer it. The image has no ps, so this reads
# /proc directly. By default it looks twice: one snapshot cannot tell progress
# from one wedged process, but two snapshots naming different circuits can.
set -euo pipefail

SITE=${1:-}
REPLICA=${2:-}
# solver.time_limit_s is 600, so a gap shorter than that can see one
# legitimate ABC call and call it stuck. Default to five minutes.
GAP=${3:-300}
if [ -z "$SITE" ] || [ -z "$REPLICA" ]; then
    echo "usage: $0 <site_profile.json> <replica_name> [seconds_between_looks]" >&2
    exit 2
fi
[ -f "$SITE" ] || { echo "no such site profile: $SITE" >&2; exit 2; }

read -r NS CU GW < <(python3 - "$SITE" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
# The pod ssh principal names the namespace the pod is really in, which for a
# CPU job is the shared pool's, not the workspace's.
print(d["values"]["cpu_namespace"], d["rjob_ssh_cluster_user"], d["rjob_ssh_gateway"])
PY
)

look() {
    timeout 60 ssh -o BatchMode=yes -o StrictHostKeyChecking=no \
        -o UserKnownHostsFile=/dev/null -p 22 \
        "${REPLICA}.${CU}+root.${NS}.pod@${GW}" \
        ': SELFMATCH; for d in /proc/[0-9]*; do tr "\0" " " < $d/cmdline 2>/dev/null \
            | cut -c1-70; echo; done \
         | grep -E "yosys-abc|solve[.]py|runner[.]main|harness/bin" \
         | grep -v -e SELFMATCH -e "grep -E" | sort | uniq -c | sort -rn' 2>/dev/null \
      | grep -v -e Warning -e setlocale || true
}

echo "=== look 1 ==="; A=$(look); echo "${A:-(nothing matched -- see below)}"
echo; echo "waiting ${GAP}s"; sleep "$GAP"
echo "=== look 2 ==="; B=$(look); echo "${B:-(nothing matched -- see below)}"

echo
if [ -z "$A" ] && [ -z "$B" ]; then
    echo "VERDICT: no runner, no harness, nothing. The run is over, whatever"
    echo "         the trajectory says. Check ledger.jsonl for infra_failure."
    exit 1
fi
if ! echo "$A" | grep -q "runner.main" || ! echo "$B" | grep -q "runner.main"; then
    echo "VERDICT: the runner is not in both looks. Treat as dying."
    exit 1
fi
if [ "$A" = "$B" ]; then
    echo "VERDICT: runner and harness are up, but the process list is byte"
    echo "         identical across ${GAP}s. Same circuit, same scratch dir."
    echo "         Could be one long ABC call (solver.time_limit_s is 600) or"
    echo "         could be wedged -- look again with a longer gap before"
    echo "         concluding anything."
    exit 2
fi
echo "VERDICT: working. The process list changed across ${GAP}s, which is"
echo "         forward progress through the circuits rather than one stuck call."
