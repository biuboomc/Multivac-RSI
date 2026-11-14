#!/bin/sh
# Solver entrypoint: run.sh <instance_dir> <answer.json> <time_limit_s>
exec python3 "$(dirname "$0")/prior.py" "$1" "$2" "$3"
