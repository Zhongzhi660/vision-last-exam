"""Assemble both margins and eight loose transparencies from joint ink statistics."""

import csv
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment

OPS = "NHVR"
SHIFTS = tuple(range(-24, 25, 12))
SCALE = 1_000_000


def photos(root):
    last = None
    pieces = {}
    with (Path(root) / "inventory.csv").open() as stream:
        for item in csv.DictReader(stream):
            k = item["id"]
            if k[0] not in "LRT":
                continue
            if item["file"] != last:
                last = item["file"]
                a = cv.imread(str(Path(root) / last), 0)
            x, y, w, h = [int(item[f]) for f in ("x", "y", "width", "height")]
            pieces[k] = a[y : y + h, x : x + w].copy()
    return pieces


def sides(pieces):
    # Column zero touches the potential joint. Subsequent columns move inward.
    names = []
    signals = []
    for k in sorted(pieces):
        im = pieces[k]
        if k[0] != "L":
            names.append((k, 0))
            signals.append(im[:, :12])
        if k[0] != "R":
            names.append((k, 1))
            signals.append(im[:, -1:-13:-1])
    return names, 1 - (np.stack(signals) // 255)


def calibration(data, d, h):
    """Estimate how print carries across a real, uncut interior column boundary."""
    nearby = data[:, :, -2 * d :]
    examples = np.lib.stride_tricks.sliding_window_view(nearby, h, axis=1)[
        :, ::7
    ].reshape(-1, 2 * d, h)
    x = examples.astype(np.float32).reshape(len(examples), -1)
    x -= x.mean()
    cov = ((x.T @ x) / len(x)).reshape(2 * d, h, 2 * d, h)
    cov = 0.25 * (
        cov
        + cov[::-1, :, ::-1, :]
        + cov[:, ::-1, :, ::-1]
        + cov[::-1, ::-1, ::-1, ::-1]
    )
    within = cov[d:, :, d:, :].reshape(d * h, d * h)
    across = cov[d:, :, d - 1 :: -1, :].reshape(d * h, d * h)
    r, v = eigh(across.astype(float), within.astype(float) + np.eye(d * h) * 0.0008)
    # Negative correlations are informative too. Alternating dot rows are common.
    weights = r / (1.001 - r * r)
    return (v * weights) @ v.T, (v * np.abs(weights)) @ v.T


def filter_rows(x, d, h, operator):
    # Sum the patch-wise bilinear form over all vertical origins with a convolution.
    blocks = operator.reshape(d, h, d, h)
    channels = x.transpose(2, 0, 1).copy()
    y = np.zeros_like(channels)
    for i in range(d):
        for j in range(d):
            kernel = np.array(
                [np.trace(blocks[i, :, j, :], offset=u) for u in range(1 - h, h)],
                np.float32,
            )
            y[i] += cv.filter2D(
                channels[j], -1, kernel[None, :], borderType=cv.BORDER_CONSTANT
            )
    return y.transpose(1, 2, 0).copy()


def features(data, d=5, h=16):
    a, b = calibration(data, d, h)
    x = np.pad(data[:, :, :d].astype(np.float32), ((0, 0), (48, 48), (0, 0)))
    y = filter_rows(x, d, h, a)
    norm = np.einsum("ijk,ijk->i", x, filter_rows(x, d, h, b))
    assert norm.min() > 0
    density = gaussian_filter1d(x[:, :, :4].mean(2), 2.0, axis=1)
    density -= density.mean(1, keepdims=True)
    density /= np.linalg.norm(density, axis=1, keepdims=True)
    return x, y, norm, density


def hypotheses():
    for sign in (1, -1):
        for offset in range(-48, 49, 12):
            yield sign, offset


def compare(data, weight=1.0, detail=None):
    """Every candidate edge, both vertical directions, all nine relative shifts."""
    x, y, norm, density = features(data)
    n = len(x)
    factor = 2 / (norm[:, None] + norm)
    linear = x.reshape(n, -1)
    done = np.zeros((n, n), np.int8)
    best = np.full((n, n), np.inf, np.float32)
    for op, (sign, offset) in enumerate(hypotheses()):
        transposed = sign == 1 and offset > 0
        if sign == 1 and offset < 0:
            continue

        def shifted(a, sign=sign, offset=offset):
            return np.roll(a[:, ::sign], offset, axis=1).copy().reshape(n, -1)

        score = linear @ shifted(y).T
        score *= factor
        score += weight * (density @ shifted(density).T)
        if not transposed:
            score = (score + score.T) * 0.5
        cost = (1 + weight) - score
        ix = cost < best
        best[ix] = cost[ix]
        done[ix] = op
        if transposed:
            ix = cost.T < best
            best[ix] = cost.T[ix]
            done[ix] = op - 2 * (offset // 12)
        if detail is not None:
            detail(op, cost)
        print("edge comparison", sign, offset, flush=True)
    assert np.allclose(best, best.T, atol=2e-6, rtol=0)
    return np.rint(SCALE * best).astype(np.int32), done


def restrict(cost, names):
    # A margin cannot directly meet another margin. The two ends of one strip
    # cannot meet. The remaining constraints are verified on the finished paths.
    end = [i for i, (k, _) in enumerate(names) if k[0] != "T"]
    cost[np.ix_(end, end)] = 10 * SCALE
    for i, (k, side) in enumerate(names):
        if k[0] == "T" and side == 0:
            assert names[i + 1] == (k, 1)
            cost[i : i + 2, i : i + 2] = 10 * SCALE


def pair(cost):
    minima = cost.min(1)
    work = cost - minima[:, None]
    work -= work.min(0)
    return linear_sum_assignment(work)[1]


def trace(names, adj, code):
    """Lift relative alignments along paths from fixed left to fixed right margins."""
    assert np.array_equal(adj[adj], np.arange(len(names)))
    which = dict(zip(names, range(len(names))))
    transforms = list(hypotheses())
    result = {}
    used = set()
    for i, (left, _) in enumerate(names):
        if left[0] != "L":
            continue
        sign = 1
        dy = 0
        row = []
        for _ in range(9):
            j = adj[i]
            key, side = names[j]
            assert key not in used
            used.add(key)
            relative, delta = transforms[code[i, j]]
            dy += sign * delta
            sign *= relative
            if key[0] == "R":
                assert sign == 1 and dy == 0 and len(row) == 8
                result[left] = [left, row, key]
                break
            assert key[0] == "T" and dy in SHIFTS
            row.append([key, OPS[side + 2 * (sign == -1)], dy])
            i = which[(key, 1 - side)]
    assert len(result) == 240 and len(used) == 2160
    return result


def recover(assets):
    pieces = photos(assets)
    names, data = sides(pieces)
    cost, align = compare(data)
    restrict(cost, names)
    adj = pair(cost)
    return trace(names, adj, align)


def assemble(pieces, row):
    left, body, right = row
    panels = [pieces[left]]
    for k, op, dy in body:
        q = pieces[k]
        if op in ("V", "R"):
            q = q[::-1]
        if op in ("H", "R"):
            q = q[:, ::-1]
        panels.append(np.roll(q, dy, axis=0))
    return np.hstack(panels + [pieces[right]])
