#!/bin/sh
# Solver entrypoint: run.sh <instance_dir> <layout.json> <time_limit_s>
exec python3 "$(dirname "$0")/spread.py" "$1" "$2" "$3"
