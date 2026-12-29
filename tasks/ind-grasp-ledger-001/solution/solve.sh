#!/bin/bash
set -eu
work=${VLE_WORKSPACE_DIR:-/workspace}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"${VLE_PYTHON:-python3}" -B "$(dirname "$0")/solve.py" "$work/assets" "$work/answer.json"
