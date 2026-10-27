#!/bin/sh
# Solver entrypoint: run.sh <net.json> <tm.json> <scenario.json> <srpaths.json>
# The official template takes the same four arguments; the time limit is in RSI_TIME_LIMIT_S.
exec python3 "$(dirname "$0")/igp.py" "$1" "$2" "$3" "$4"
