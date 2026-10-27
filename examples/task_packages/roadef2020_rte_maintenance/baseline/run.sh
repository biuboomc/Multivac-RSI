#!/bin/sh
# Solver entrypoint: run.sh <instance.json> <solution.txt> <time_limit_s>
# The evaluator calls this once per instance; RSI_TIME_LIMIT_S holds the same limit.
exec python3 "$(dirname "$0")/greedy.py" "$1" "$2" "$3"
