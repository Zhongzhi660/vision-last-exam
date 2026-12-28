"""Recover the two native sets of dimensions and compare drawings across styles."""

import csv
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np

DECKS = "PFSUVW"
ANGLES = {"U": -135, "V": 45, "W": -45}


def drawings(root):
    last = img = None
    decks = {d: {} for d in DECKS}
    with (root / "inventory.csv").open() as listing:
        for row in csv.DictReader(listing):
            key, name = row["id"], row["file"]
            if key[0] not in DECKS:
                continue
            if name != last:
                img = cv.imread(str(root / name), cv.IMREAD_GRAYSCALE)
                last = name
            x, y, w, h = [int(row[k]) for k in ("x", "y", "width", "height")]
            a = tight(255 - img[y : y + h, x : x + w]).copy()
            if key[0] in ANGLES:
                a = turn(a, ANGLES[key[0]], 90)
            decks[key[0]][key] = a
    return [[v[k] for k in sorted(v)] for v in decks.values()]


def tight(a):
    x, y, w, h = cv.boundingRect(a)
    return a[y : y + h, x : x + w]


def turn(a, angle, threshold):
    h, w = a.shape
    size = int(np.ceil(np.hypot(w, h)))
    m = cv.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    m[:, 2] += (size - w) / 2, (size - h) / 2
    return tight(np.uint8(cv.warpAffine(a, m, (size, size)) >= threshold) * 255)


def fill(a):
    b = cv.copyMakeBorder(a, 16, 16, 16, 16, cv.BORDER_CONSTANT)
    c = cv.morphologyEx(
        b, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11))
    )
    edges, _ = cv.findContours(c, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    return cv.drawContours(c, edges, -1, 255, -1)[16:-16, 16:-16]


def level(a, kind):
    if kind == 2:
        return a
    if kind == 0:
        a = np.rot90(a).copy()
    h, w = a.shape
    x = np.arange(w)
    b = a.sum(axis=0)
    y = (a * np.arange(h)[:, None]).sum(axis=0) / np.maximum(1, b)
    r = np.abs(x - (w - 1) / 2) / w
    good = (b > 0) & (b[::-1] > 0) & (r > 0.35) & (r < 0.48)
    if good.sum() >= 4:
        slope = np.median((y[good] - y[::-1][good]) / (2 * x[good] + 1 - w))
        angle = np.degrees(np.arctan(slope))
        if abs(angle) < 5:
            a = turn(a, angle, 120)
    return np.rot90(a, -1).copy() if kind == 0 else a


def raster(a, kind, iso, blur, n=128):
    h = (n * 9 // 8, n // 2, n * 3 // 4)[kind]
    if iso:
        hh = min(round(n * a.shape[0] / a.shape[1]), h)
        y = (h - hh) // 2
        b = np.zeros((h, n), "u1")
        b[y : y + hh] = cv.resize(a, (n, hh), interpolation=cv.INTER_AREA)
    else:
        b = cv.resize(a, (n, h), interpolation=cv.INTER_AREA)
    b = cv.GaussianBlur(b, (0, 0), blur).astype("f") / 255.0
    return b / np.sqrt((b * b).sum())


def compare(left, right, kind, iso=True, blur=0.8):
    ext = 10
    ref = [raster(a, kind, iso, blur) for a in right]
    scores = []
    for a in left:
        sample = raster(a, kind, iso, blur)
        x = cv.copyMakeBorder(sample, ext, ext, ext, ext, cv.BORDER_CONSTANT)
        rows = [x]
        if kind == 2:
            rows.append(cv.flip(x, 1))
        scores.append(
            [
                1
                - max(
                    cv.minMaxLoc(cv.matchTemplate(q, b, cv.TM_CCORR))[1] for q in rows
                )
                for b in ref
            ]
        )
    return np.array(scores)


def raw_features(decks):
    dims = np.array([[a.shape[::-1] for a in deck] for deck in decks])

    def pair(kind):
        l, r = [[level(fill(a), kind) for a in decks[j]] for j in (kind, kind + 3)]
        return [
            compare(l, r, kind, iso, blur)
            for iso, blur in [(False, 0.8), (True, 0.8), (True, 2.2)]
        ]

    with ThreadPoolExecutor(max_workers=3) as pool:
        distances = np.array(list(pool.map(pair, range(3))))
    return dims, distances
