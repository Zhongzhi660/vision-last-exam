#!/bin/bash
set -eu
w=${VLE_WORKSPACE_DIR:-/workspace}
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=1
"${VLE_PYTHON:-python3}" -B "$(dirname "$0")/solve.py" "$w/assets" "$w/answer.json"
