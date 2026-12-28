"""Check the seam objective independently of the answer and compare simpler scores."""

import json
import sys
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK / "solution"))
from restore import (
    SCALE,
    SHIFTS,
    compare,
    features,
    hypotheses,
    pair,
    photos,
    restrict,
    sides,
    trace,
)


def check_padding(pieces):
    """Compare all strips up to reflection and unrestricted vertical translation."""
    distinct = set()
    valid = Counter()
    for k, p in pieces.items():
        if k[0] != "T":
            continue
        ink = np.flatnonzero((p == 0).any(1))
        top, stop = int(ink[0]), int(ink[-1]) + 1
        core = p[top:stop]
        before = len(distinct)
        for flipped in (core, core[::-1], core[:, ::-1], core[::-1, ::-1]):
            distinct.add(np.packbits(flipped).tobytes())
        assert len(distinct) == before + 4
        shifts = sum(top + d >= 0 and stop + d <= len(p) for d in SHIFTS)
        # Reflection negates a shift, and the set of shifts is symmetric.
        valid[4 * shifts] += 1
    print(
        "Distinct trimmed patterns",
        len(distinct),
        "valid placement counts",
        dict(valid),
    )


def prove(cost, adj, margin=1000):
    # Enforce u[i]+v[j] <= cost[i,j]-margin on unused arcs. Eliminate u
    # with equality on the returned assignment. Relax to a stable vector v.
    n = len(adj)
    ix = np.arange(n)
    chosen = cost[ix, adj]
    delta = cost.astype(np.int64) - chosen[:, None] - margin
    delta[ix, adj] = 0
    v = np.zeros(n, np.int64)
    for step in range(n):
        next_v = (delta + v[adj, None]).min(axis=0)
        if np.array_equal(v, next_v):
            break
        v = next_v
    else:
        raise ValueError("Could not certify a strictly positive dual margin")
    u = chosen - v[adj]
    assert u.sum() + v.sum() == chosen.sum()
    slack = cost.astype(np.int64) - u[:, None] - v
    assert not np.any(slack[ix, adj])
    slack[ix, adj] = np.iinfo(np.int64).max
    assert slack.min() >= margin
    return {
        "directed_cost": int(chosen.sum()),
        "chosen_pairs": n // 2,
        "minimum_off_solution_slack": int(slack.min()),
        "iterations": step + 1,
    }


def alignments(data, adj, code, cost):
    # Re-evaluate the 18 alignments only on the matched edges. Use the
    # same correlations in float64 accumulation to assess numerical margins.
    x, y, norm, density = features(data)
    idx = np.arange(len(data))
    factor = 2 / (norm + norm[adj])
    values = []
    for sign, offset in hypotheses():

        def products(a, b, sign=sign, offset=offset):
            z = np.roll(b[adj, ::sign], offset, axis=1)
            return np.einsum(
                "ij,ij->i",
                a.reshape(len(a), -1),
                z.reshape(len(z), -1),
                dtype=np.float64,
            )

        values.append(
            (2.0 - factor * products(x, y) - products(density, density)) * SCALE
        )
    values = np.stack(values, axis=1)
    selected = code[idx, adj]
    assert np.array_equal(selected, values.argmin(axis=1))
    first = values.min(axis=1)
    second = np.partition(values, 1, axis=1)[:, 1]
    error = float(np.max(np.abs(first - cost[idx, adj])))
    gap = float((second - first).min())
    assert gap > 2 * error + 2
    return {
        "min_alignment_gap": round(gap, 1),
        "max_recomputation_difference": round(error, 1),
    }


def simpler(names, data, adj, code):
    # Direct boundary disagreement and a four-column smoothed ink profile.
    # Both baselines search all relative lags and both vertical orientations.
    from scipy.ndimage import gaussian_filter1d

    for mode in ["Hamming", "blurred"]:
        if mode == "Hamming":
            signal = data[:, :, 0].astype(np.float32)
        else:
            signal = gaussian_filter1d(
                data[:, :, :4].mean(2, dtype=np.float32), 2, axis=1
            )
        signal = np.pad(signal, ((0, 0), (48, 48)))
        if mode == "blurred":
            signal -= signal.mean(axis=1, keepdims=True)
            signal /= np.linalg.norm(signal, axis=1, keepdims=True)
        norm = np.einsum("ij,ij->i", signal, signal)
        best = np.full((len(names), len(names)), np.inf, np.float32)
        which = np.zeros(best.shape, np.int8)
        for i, (sign, offset) in enumerate(hypotheses()):
            cross = signal @ np.roll(signal[:, ::sign], offset, axis=1).T
            trial = norm + norm[:, None] - 2 * cross
            mask = trial < best
            which[mask] = i
            best[mask] = trial[mask]
        c = np.rint(best * (1 if mode == "Hamming" else SCALE)).astype(np.int32)
        restrict(c, names)
        idx = np.arange(len(names))
        nearest = c.argmin(1)
        lap = pair(c)
        print(
            mode,
            "nearest wrong",
            int(np.sum(nearest != adj)),
            "assignment wrong",
            int(np.sum(lap != adj)),
            "wrong including alignment",
            int(np.sum((lap != adj) | (which[idx, lap] != code[idx, adj]))),
            "of",
            len(names),
            flush=True,
        )


def audit(names, data, cost, code, adj):
    assert np.array_equal(cost, cost.T)
    assert np.array_equal(pair(cost), adj)
    frames = trace(names, adj, code)
    proof = prove(cost, adj)
    proof.update(alignments(data, adj, code, cost))
    proof["nearest_side_errors"] = int(np.sum(cost.argmin(1) != adj))
    proof["closed_frames"] = len(frames)
    print(json.dumps(proof, indent=2), flush=True)
    return frames


if __name__ == "__main__":
    cv.setNumThreads(1)
    pieces = photos(TASK / "environment/assets")
    check_padding(pieces)
    names, data = sides(pieces)
    del pieces
    cost, code = compare(data)
    restrict(cost, names)
    adj = pair(cost)
    frames = audit(names, data, cost, code, adj)
    if "--save" in sys.argv:
        Path(sys.argv[sys.argv.index("--save") + 1]).write_text(
            json.dumps(frames) + "\n"
        )
    if "--baselines" in sys.argv:
        simpler(names, data, adj, code)
    if "--compare-key" in sys.argv:
        expected = {
            p[0]: p
            for r in json.loads((TASK / "tests/gt.json").read_bytes())
            for p in r[6]
        }
        assert frames == expected
        print("All layouts agree with the key")
