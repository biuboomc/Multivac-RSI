#!/bin/sh
# Few Shots baseline: hand back the published certificate the problem ships with.
# argv: <instance_dir> <output_file> <time_limit_s>
set -e
exec python3 "$(dirname "$0")/solve.py" "$1" "$2" "$3"
