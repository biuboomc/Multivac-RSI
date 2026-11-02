#!/bin/sh
# Run one algorithm package inside a CPU worker, where yosys-abc exists.
#
# The control host has no ABC, so the epfl6 objective cannot be evaluated
# there: every solver candidate is an ABC command script and the checker runs
# ABC's `cec` to prove equivalence. The worker image the epfl6 run config pins
# carries it, so this script is the body of a one-task rjob.
#
# Usage: run_in_worker.sh <repo> <config> <run_dir> [run_algorithm.py args...]
#
# RSI_SITE_PROFILE must name the site profile whose {site:NAME} values the
# algorithm config uses. It is a deployment-local file and is never committed,
# which is why it is passed in rather than named here.
set -eu

repo=$1
shift
config=$1
shift
run_dir=$1
shift

cd "$repo"
mkdir -p "$run_dir/tmp"

# Fail loudly rather than scoring every candidate infeasible: without ABC the
# solver exits non-zero, which the objective reports as infeasible_score=3.0,
# and a run full of 3.0s looks like a bad algorithm instead of a bad image.
if ! command -v yosys-abc >/dev/null 2>&1; then
    echo "FATAL: yosys-abc is not on PATH in this image; the epfl6 objective" >&2
    echo "cannot run here. Set RSI_ABC, or submit with an image that has it." >&2
    exit 3
fi
echo "abc: $(command -v yosys-abc)"

export PYTHONPATH=src
# Keep the solver's and the checker's scratch inside the run directory: /tmp in
# a worker is small, and one ABC run per instance writes a full BLIF netlist.
export TMPDIR="$run_dir/tmp"

echo "run_dir: $run_dir"
echo "config:  $config"
python3 examples/algorithm_packages/run_algorithm.py "$config" \
    --run-dir "$run_dir" --site "$RSI_SITE_PROFILE" "$@"
status=$?
echo "run_algorithm.py exited $status"
exit $status
