"""Helpers for author-side experiments. No imports from here by the solution."""

import json
from pathlib import Path
import sys

import numpy as np

TASK = Path(__file__).resolve().parents[1]
ASSETS = TASK / "environment" / "assets"
sys.path[:0] = [str(TASK / "solution"), str(TASK / "tests")]


def grade(payload):
    """Evaluate a completed prediction and report all pairs including failures."""
    import evaluate
    reference = json.loads((TASK / "tests" / "gt.json").read_bytes())
    assert len(json.dumps(payload).encode("ascii")) <= evaluate.MAX_BYTES
    rows = {pair: list(evaluate.metrics(payload[pair], row)) for pair, row in reference.items()}
    return {
        "reward": int(evaluate.grade(payload, reference)),
        "max_global_window_increment": np.max(list(rows.values()), axis=0).round(6).tolist(),
        "metrics": {pair: np.round(row, 6).tolist() for pair, row in rows.items()},
    }
