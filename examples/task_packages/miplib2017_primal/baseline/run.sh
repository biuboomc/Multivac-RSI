#!/bin/sh
# Solver entrypoint: run.sh <model.mps.gz> <solution.sol> <time_limit_s> <threads>
exec python3 "$(dirname "$0")/highs_primal.py" "$1" "$2" "$3" "$4"
