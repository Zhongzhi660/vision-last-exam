#!/bin/bash
set -eu
work=${VLE_WORKSPACE_DIR:-/workspace}
logs=${VLE_LOG_DIR:-/logs/verifier}
mkdir -p "$logs"
"${VLE_PYTHON:-python3}" -I -B "$(dirname "$0")/evaluate.py" \
    "$work/answer.json" "$logs/reward.txt" "$logs/report.json"
test -s "$logs/reward.txt"
test -s "$logs/report.json"
