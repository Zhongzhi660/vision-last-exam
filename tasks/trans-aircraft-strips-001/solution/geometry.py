"""Measurements on the two sets of unscaled drawings."""

import numpy as np
from assemble import SCALE
from features import fill
from scipy.ndimage import gaussian_filter1d, median_filter


def reduced(cost):
    # Every perfect assignment uses each row and column of this matrix once.
    a = cost - cost.min(1, keepdims=True)
    return a - a.min(0, keepdims=True)


def sizes(d, shade):
    p, f, s = d

    def compare(x, y, bias, width):
        return 2 * np.log1p((((x[:, None] - y[None, :]) - bias) / width) ** 2 / 3)

    # Shared span, longitudinal extent and height. Allow discrepancies in
    # small details and systematic size differences between projections.
    x, y, z = ((0, 7), (2, 8), (2, 12)) if shade else ((3, 6), (-13, 12), (-3, 7))
    return [
        compare(p[:, 0], f[:, 0], *x),
        compare(p[:, 1], s[:, 0], *y),
        compare(f[:, 1], s[:, 1], *z),
    ]


def station(a):
    """Symmetric peaks in the vertical ink projection often locate paired nacelles."""
    b = fill(a)
    h, w = b.shape
    x = np.linspace(0, 1, w) - 0.5
    ink = b.sum(axis=0, dtype=float) / 255
    y = gaussian_filter1d((ink + ink[::-1]) / 2, w * 0.008)
    peak = y - gaussian_filter1d(y, w * 0.04)
    p = np.argmax(np.where((x > 0.065) & (x < 0.25), peak, -np.inf))
    return x[p], peak[p] / h


def lateral(decks):
    strengths = np.zeros((6, len(decks[0])))
    comparisons = []
    for i, j in ((0, 1), (3, 4)):
        a, b = [np.array([station(x) for x in decks[k]]) for k in (i, j)]
        top = strengths[i] = np.clip((a[:, 1] - 0.022) / 0.028, 0, 1)
        front = strengths[j] = np.clip((b[:, 1] - 0.022) / 0.043, 0, 1)
        delta = a[:, 0, None] - b[None, :, 0]
        v = np.minimum(1.5 * np.log1p((delta / 0.014) ** 2), 3)
        comparisons.append(
            top[:, None] * front[None, :] * v
            + 2 * np.abs(top[:, None] - front[None, :])
        )
    return strengths, comparisons


def profile(a, n=160, q=0.06):
    # Use quantiles of the ink in each column to suppress isolated thin strokes.
    b = fill(a)
    w = b.shape[1]
    t = np.cumsum(b, axis=0, dtype=float)
    good = t[-1] > 0
    lo = np.argmax(t > q * t[-1], axis=0)
    hi = np.argmax(t >= (1 - q) * t[-1], axis=0)
    u = (np.arange(w) + 0.5) / w
    x = (np.arange(n) + 0.5) / n
    return np.array([np.interp(x, u[good], v[good]) / w for v in (lo, hi)])


def compare_profiles(x, y, win):
    # Remove linear tilt and vertical translation from the two boundaries jointly.
    n = x.shape[-1]
    q = np.arange(n)
    xx = np.r_[q, q].astype(float) / n
    design = np.c_[np.ones(2 * n), xx - 0.5]
    w = (xx > 0.025) & (xx < 0.975)
    eye = np.eye(2 * n)
    remove = eye - design @ np.linalg.pinv(design[w, :]) @ eye[w]

    def normal(r):
        a = r.reshape(len(r), -1) @ remove.T
        a = a / np.sqrt(1e-9 + np.mean(a[:, w] * a[:, w], axis=1))[:, None]
        return a[:, w]

    first = normal(x)
    out = []
    for shift in range(-win, win + 1):
        for orient in (1, -1):
            second = normal(y[:, :, ::orient][:, :, np.clip(q + shift, 0, n - 1)])
            sq = (
                np.mean(first * first, axis=1)[:, None]
                + np.mean(second * second, axis=1)[None, :]
                - (2 / first.shape[1]) * (first @ second.T)
            )
            out.append(sq)
    return np.sqrt(np.maximum(0, np.min(out, axis=0)))


def contours(decks):
    left, right = [np.array([profile(x) for x in decks[i]]) for i in [2, 5]]
    results = []
    for med in (1, 7):
        a, b = [
            gaussian_filter1d(median_filter(z, (1, 1, med)), 1.0, axis=2)
            for z in (left, right)
        ]
        results.extend(compare_profiles(a, b, win) for win in (1, 4))
    return np.mean(results, axis=0)


def matrices(dims, distances, peaks, contour):
    shape = 6 * np.log(0.005 + np.mean(distances, 1))
    shape[2] = 0.45 * shape[2] + 6 * np.log(0.03 + contour)
    edges = [reduced(c) for c in shape] + sizes(dims[:3], False) + sizes(dims[3:], True)
    costs = np.rint(SCALE * np.array(edges)).astype("i8")
    costs[[3, 6]] += np.rint(SCALE * np.array(peaks)).astype("i8")
    return costs
