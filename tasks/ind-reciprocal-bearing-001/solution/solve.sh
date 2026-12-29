#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"${VLE_PYTHON:-python3}" -B "$(dirname "$0")/solve.py" "${VLE_WORKSPACE_DIR:-/workspace}"
