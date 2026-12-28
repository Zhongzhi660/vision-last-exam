"""Relate side shape to lateral structure using only the other candidate plates."""

import cv2 as cv
import numpy as np
from assemble import SCALE
from features import fill
from scipy.spatial.distance import pdist, squareform


def descriptor(a):
    b = fill(a)
    h, w = b.shape
    if b[: h // 4, : w // 4].sum() > b[: h // 4, -w // 4 :].sum():
        b = b[:, ::-1]
        a = a[:, ::-1]
    # Ignore radio wires and small external details at extreme positions
    keep = cv.morphologyEx(
        b, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11))
    )
    top = np.argmax(keep > 0, axis=0) / w
    bottom = (h - np.argmax(keep[::-1] > 0, axis=0)) / w
    x = (np.arange(w) + 0.5) / w
    good = np.max(keep, axis=0) > 0
    central = (x >= 0.15) & (x < 0.7) & good
    pivot = np.polyfit(x[central], 0.5 * (top + bottom)[central], 1)
    mid = np.polyval(pivot, x)
    rim = np.stack([top - mid, bottom - mid])
    s = np.arange(0.02, 0.98, 0.01)
    lines = np.array([np.interp(s, x[good], q[good]) for q in rim])
    # silhouette maps, levelled by body axis
    v, u = np.mgrid[-0.24:0.24:64j, 0:1:152j].astype("f")
    X = u * w - 0.5
    Y = (v + np.polyval(pivot, u)) * w - 0.5
    gaps = cv.subtract(b, a)

    def view(q):
        return (
            cv.GaussianBlur(
                cv.remap(q, X.astype("f"), Y.astype("f"), cv.INTER_LINEAR), (0, 0), 1.0
            )
            / 255.0
        )

    return lines, view(b), view(gaps), view(a)


def similarities(deck):
    """Compare outlines and internal detail along the whole body and in the nose area."""
    a, b, c, d = [np.stack(x) for x in zip(*[descriptor(image) for image in deck])]
    kernels = []
    for m in (a[:, :, :66], b[:, :, :94], c[:, :, :73], d[:, :, :78], a, b, c, d):
        delta = squareform(pdist(m.reshape(len(m), -1), "euclidean"))
        kernels.append(np.exp(-delta / np.median(delta)))
    return np.array(kernels)


def fit(provisional, strengths, kernels):
    """Leave each plate out when predicting its paired lateral prominence."""
    r = provisional
    a = strengths[np.arange(6), r]
    target = 0.375 * (a[:, 0] + a[:, 3]) + 0.125 * (a[:, 1] + a[:, 4])
    # Each profile style votes on the resemblance. The ordering is provisional.
    grams = np.mean(
        [k[:, r[:, j]][:, :, r[:, j]] for k, j in zip(kernels, (2, 5))], axis=0
    )
    estimates = []
    for gram in grams:
        inv = np.linalg.inv(gram + 0.15 * np.eye(len(r)))
        estimates.append(target - (inv @ (target - 0.5)) / np.diag(inv))
    return target, np.mean(estimates, axis=0)


def refine(costs, r, estimates, weight=1.5):
    mean, estimate = estimates
    signal = np.clip(4 * (mean - 0.5) + 0.5, 0, 1)
    out = costs.copy()
    for edge, i, j in [(4, 0, 2), (7, 3, 5)]:
        delta = signal[np.argsort(r[:, i]), None] - estimate[None, np.argsort(r[:, j])]
        out[edge] += np.rint(weight * SCALE * delta**2).astype("i8")
    return out
