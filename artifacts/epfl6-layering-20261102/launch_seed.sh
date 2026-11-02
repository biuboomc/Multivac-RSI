#!/bin/bash
# Launch one seed of one arm of the epfl6 layering experiment.
#
#   ./launch_seed.sh single|layered <run_id> <site_profile.json>
#
# The patch sets are the whole point of this script: the two arms differ only
# in layering, and they only stay that way if nobody hand-types the patches.
# Verify with cmp_arms.py after any config change.
set -euo pipefail

ARM=${1:-}
RUN_ID=${2:-}
SITE=${3:-}
if [ -z "$ARM" ] || [ -z "$RUN_ID" ] || [ -z "$SITE" ]; then
    echo "usage: $0 single|layered <run_id> <site_profile.json>" >&2
    exit 2
fi
[ -f "$SITE" ] || { echo "no such site profile: $SITE" >&2; exit 2; }

case "$ARM" in
  single)
    EXAMPLE=epfl_lut6_synthesis_configured
    # rjob_cpu_shared_pool, not ..._layer: in a single-layer run the
    # top-level compute IS the solver agent's, and its evaluator pod needs the
    # same namespace or it submits fine and strands the evaluation. The _layer
    # variant sets only the top-level block, which is right for a layered run
    # (where it is the layer agents' compute and epfl6_layered_l0 carries the
    # base's), and wrong here. Using it for both arms drifted them:
    # cmp_arms.py reported evaluator_compute charged_group {site:gpu_pool_charged_group} in the
    # single arm against {site:cpu_charged_group} in the layered one. The valid control
    # seed epfl6-single-20261102a ran with this set.
    PATCHES=(--patch rjob_cpu_shared_pool
             --patch epfl6_solver_l0_opus55
             --patch epfl6_solver_l0_profile)
    # Measured, not guessed: a running single-layer seed's whole control-host
    # footprint was 106 MB across two processes (a 69 MB run_config controller
    # and a 37 MB evaluator-host one). 1500 leaves an order of magnitude of
    # headroom for transient spikes.
    NEED_MB=1500
    ;;
  layered)
    EXAMPLE=layered_epfl_lut6_synthesis
    PATCHES=(--patch rjob_cpu_shared_pool_layer
             --patch epfl6_layer_opus55
             --patch epfl6_layered_l0)
    # One controller per layer, three deep, so roughly 3x the 106 MB measured
    # for a single-layer seed plus its per-layer evaluator and proxy
    # processes. 2500 is about eight times the measured need.
    #
    # This was 7000 for one reason: the note that a harbor child was
    # OOM-killed at 10.6 GB. That was a different workload -- model and proxy
    # work -- and generalising it to a CPU solver's layer controllers was
    # wrong by two orders of magnitude, and it blocked this arm from
    # launching at all. Measure the thing in front of you.
    NEED_MB=2500
    ;;
  *) echo "arm must be 'single' or 'layered', not '$ARM'" >&2; exit 2 ;;
esac

# Memory, not budget, is what caps the seed count on this host: about 16 GiB
# total, one controller per layer, and a harbor child was OOM-killed at 10.6
# GB. Refuse rather than start a seed that will be killed hours in.
AVAIL=$(free -m | awk '/^Mem:/ {print $7}')
echo "available memory: ${AVAIL} MiB (this arm wants >= ${NEED_MB} MiB)"
if [ "$AVAIL" -lt "$NEED_MB" ]; then
    echo "REFUSING: not enough memory for a ${ARM} seed. Wait for a running" >&2
    echo "seed to finish, or say in the report that memory capped the count." >&2
    exit 1
fi

# One at a time: a second concurrent seed competes for the same controller
# memory and makes both slower to diagnose.
# pgrep -f matches this script's own command line, and so does the [b]racket
# trick once a shell has expanded it into argv, so both read "a seed is already
# running" on the first launch of the day. Read the process table instead.
if ps -eo pid,cmd | grep -E '[l]aunch_example.py (epfl_lut6_synthesis_configured|layered_epfl)'        | grep -v " 77998 " >/dev/null 2>&1; then
    echo "REFUSING: an epfl6 seed is already being launched or running." >&2
    echo "Launch one at a time and confirm each reaches a scored attempt." >&2
    exit 1
fi

echo "launching ${ARM} seed ${RUN_ID} from $(git rev-parse --short HEAD)"
PYTHONPATH=src python3 scripts/launch_example.py \
    "$EXAMPLE" "$RUN_ID" --site "$SITE" "${PATCHES[@]}"

cat <<NOTE

Launched. Now, before starting anything else:
  1. Confirm the agent pod binds to a node. It takes 30-40 s; if it has not
     bound in a few minutes the compute path is suspect, so stop and say so
     rather than waiting it out.
  2. Add a row for ${RUN_ID} to HANDOFF.md and commit it.
  3. Confirm it reaches a scored attempt before launching the next seed.
     Judge liveness by the pod's process list, not by the token ledger or
     the trajectory -- both go quiet for long stretches while it works.
NOTE
