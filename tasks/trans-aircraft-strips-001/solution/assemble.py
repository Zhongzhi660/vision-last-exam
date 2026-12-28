"""Joint one-of-each assignment with a globally checked dual bound."""

import ctypes as ct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix, eye, hstack

SCALE = 10000
EDGES = [(0, 3), (1, 4), (2, 5), (0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]


def build():
    with tempfile.TemporaryDirectory(dir="/tmp") as t:
        lib = f"{t}/match.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("pricing.cpp")),
                "-o",
                lib,
            ],
            check=True,
        )
        fn = ct.CDLL(lib).price
        fn.argtypes = (
            [ct.c_int] + [ct.c_void_p] * 3 + [ct.c_int64] * 2 + [ct.c_void_p] * 2
        )
        fn.restype = None
        return fn


def separate(fn, costs, node, known=None, penalty=0, cutoff=0):
    n = costs.shape[1]
    assert costs.shape == (9, n, n) and node.size == n * 6
    if known is None:
        known = np.zeros((n, 6), dtype=np.int32)
    assert np.shape(known) == (n, 6) and np.all(costs >= 0) and penalty >= 0
    arrays = [
        np.ascontiguousarray(a, dtype=d)
        for a, d in zip([costs, node, known], ["i8", "i8", "i4"])
    ]
    result = np.empty(n * n, "i8")
    rows = np.zeros((n * n, 6), "i4")
    fn(
        n,
        *[a.ctypes.data for a in arrays],
        int(penalty),
        int(cutoff),
        result.ctypes.data,
        rows.ctypes.data,
    )
    ok = result < cutoff
    return result[ok], rows[ok]


def sums(costs, rows):
    return sum(m[rows[:, a], rows[:, b]] for m, (a, b) in zip(costs, EDGES))


def choose(costs, fn, initial=None, known=None, penalty=0, verbose=False):
    n = costs.shape[1]
    d0 = 6 * n
    cols = np.zeros((0, 6), np.int32) if initial is None else initial.copy()
    # Temporary slack columns are discarded as soon as real columns cover every drawing.
    cap = 4 * SCALE
    last = None
    smooth = None
    for it in range(140):
        ids = (cols + np.arange(6) * n).ravel()
        a = csc_matrix(
            (np.ones(len(ids)), ids, np.arange(0, len(ids) + 1, 6)),
            shape=(d0, len(cols)),
        )
        values = sums(costs, cols)
        if penalty:
            values += penalty * np.all(cols == known[cols[:, 0]], axis=1)
        res = linprog(
            np.r_[values, np.full(2 * d0, cap, dtype=float)] / SCALE,
            A_eq=hstack((a, eye(d0), -eye(d0)), format="csc"),
            b_eq=np.ones(d0),
            method="highs-ds",
        )
        if not res.success:
            raise ValueError(res.message)
        node = np.rint(res.eqlin.marginals * SCALE).astype("i8")
        if last is not None and abs(last - res.fun) < 1e-6:
            smooth = 0.7 * smooth + 0.3 * node
            candidate = np.rint(smooth).astype("i8")
            if not len(separate(fn, costs, candidate, known, penalty, -5)[0]):
                if verbose:
                    print("Dual certificate by averaging")
                node = candidate
                delta, new = [], np.empty((0, 6))
            else:
                delta, new = separate(fn, costs, node, known, penalty, -3)
        else:
            smooth = node.astype(float)
            delta, new = separate(fn, costs, node, known, penalty, -3)
        last = res.fun
        if verbose:
            print(
                it,
                len(cols),
                round(res.fun, 3),
                round(res.x[len(cols) :].sum(), 1),
                len(new),
                min(delta, default=0),
                flush=True,
            )
        if len(new):
            cols = np.vstack([cols, new])
            continue
        if res.x[len(cols) :].sum() > 1e-6:
            cap *= 2
            continue
        r = cols[res.x[: len(cols)] > 0.5]
        if len(r) != n or np.max(np.abs(res.x - np.rint(res.x))) > 1e-5:
            raise ValueError("The relaxed master did not give an integral solution")
        r = r[np.argsort(r[:, 0])]
        assert np.all(np.sort(r, axis=0) == np.arange(n)[:, None])
        return r, cols, node
    raise RuntimeError("master iterations")
