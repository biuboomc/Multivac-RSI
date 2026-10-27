#!/bin/sh
# Solver entrypoint: run.sh <circuit.aig> <mapped.blif> <time_limit_s>
# Baseline: ABC choice computation and LUT-6 mapping, one round of resynthesis in between.
set -e
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp "$1" "$work/in.aig"
out="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
cd "$work"
${RSI_ABC:-yosys-abc} -c "read in.aig; strash; dch -f; if -K 6 -a; mfs2; strash; dch -f; if -K 6 -a; write_blif out.blif"
cp out.blif "$out"
