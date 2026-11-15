#!/bin/sh
# Solver entrypoint: run.sh <instance_dir> <plan.json> <time_limit_s>
exec python3 "$(dirname "$0")/design.py" "$1" "$2" "$3"
