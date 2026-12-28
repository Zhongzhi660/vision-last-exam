"""Check file hygiene, simple image matchers, and robustness to card relabeling."""

import csv
import json
import struct
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK / "solution"))
from assemble import EDGES, build, choose
from drawings import prepare
from features import DECKS, drawings, fill
from profiles import fit, refine


def png_check(root):
    for path in root.glob("*.png"):
        b = path.read_bytes()
        assert b[:8] == b"\x89PNG\r\n\x1a\n"
        d = 8
        tags = []
        while d < len(b):
            n = struct.unpack(">I", b[d : d + 4])[0]
            tags.append(b[d + 4 : d + 8])
            d += n + 12
        assert tags == [b"IHDR", b"IDAT", b"IEND"] and d == len(b)
    with (root / "inventory.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(list(root.glob("*.png"))) == 78
    assert len(rows) == len({x["id"] for x in rows}) == 2760
    for k in DECKS + "LRT":
        cards = [x for x in rows if x["id"][0] == k]
        assert len(cards) == (60 if k in DECKS else (1920 if k == "T" else 240))
        width, height = (
            (960, 960) if k in DECKS else ((96, 1200) if k == "T" else (384, 1200))
        )
        across = 3840 // width
        count = across * (2880 // height)
        digits = 2 if k in DECKS else (4 if k == "T" else 3)
        for j, v in enumerate(cards):
            assert (
                v["id"] == f"{k}{j + 1:0{digits}d}"
                and v["file"] == f"{k}_{1 + j // count:02d}.png"
            )
            assert tuple(int(v[q]) for q in ["x", "y", "width", "height"]) == (
                width * (j % across),
                height * (j % count // across) + (2880 % height) // 2,
                width,
                height,
            )
    print("Regular grid locations only. All 78 PNGs have image chunks only.")


def conventional(cards, truth):
    u = np.arange(len(truth))
    dims = np.array([[a.shape[::-1] for a in deck] for deck in cards])
    p, f, s = dims[:3]
    front = linear_sum_assignment((p[:, 0, None] - f[None, :, 0]) ** 2)[1]
    side = linear_sum_assignment((p[:, 1, None] - s[None, :, 0]) ** 2)[1]
    for filled in [False, True]:
        pairs = []
        for j, h in enumerate((150, 48, 64)):

            def flatten(a, filled=filled, h=h):
                return (
                    cv.resize(
                        fill(a) if filled else a, (192, h), interpolation=cv.INTER_AREA
                    )
                    .ravel()
                    .astype(float)
                    / 255
                )

            a, b = [np.stack([flatten(x) for x in cards[i]]) for i in (j, j + 3)]
            cost = 1 - 2 * (a @ b.T) / (a.sum(1)[:, None] + b.sum(1)[None, :])
            pairs.append(linear_sum_assignment(cost)[1])
        assignment = np.stack(
            [u, front, side, pairs[0], pairs[1][front], pairs[2][side]], axis=1
        )
        same = [
            int((v[truth[:, i]] == truth[:, i + 3]).sum()) for i, v in enumerate(pairs)
        ]
        print(
            "filled" if filled else "raw",
            "same-view pairs",
            same,
            "complete groups",
            int((assignment == truth).all(1).sum()),
            "links",
            int((assignment[:, 1:] == truth[:, 1:]).sum()),
        )


def tree_bounds(data, truth):
    """Give independent pairwise optimizations the benefit of the best connecting tree."""
    from itertools import combinations

    costs = data[0]
    links = {}
    for (i, j), m in zip(EDGES, costs):
        perm = linear_sum_assignment(m)[1]
        links[i, j] = perm
        links[j, i] = np.argsort(perm)
        hits = (perm[truth[:, i]] == truth[:, j]).sum()
        print(DECKS[i] + DECKS[j], "pairwise assignment", hits, "of", len(truth))
    results = []
    for edges in combinations(EDGES, 5):
        assignments = {0: np.arange(len(truth))}
        for _ in range(5):
            for i, j in edges:
                if i in assignments and j not in assignments:
                    assignments[j] = links[i, j][assignments[i]]
                if j in assignments and i not in assignments:
                    assignments[i] = links[j, i][assignments[j]]
        if len(assignments) != 6:
            continue
        rows = np.column_stack([assignments[i] for i in range(6)])
        correct = rows == truth
        results.append((int(correct.all(1).sum()), int(correct[:, 1:].sum())))
    print(
        "trees",
        len(results),
        "max complete",
        max(x[0] for x in results),
        "max links",
        max(x[1] for x in results),
    )


def relabel(data, truth):
    costs, strength, kernels = data
    fn = build()
    for seed in [23, 561, 2824, 9106]:
        rng = np.random.default_rng(seed)
        perm = np.stack([rng.permutation(len(truth)) for _ in DECKS])
        c = np.array([v[np.ix_(perm[i], perm[j])] for v, (i, j) in zip(costs, EDGES)])
        a = strength[np.arange(6)[:, None], perm]
        k = [v[:, perm[i]][:, :, perm[i]] for v, i in zip(kernels, (2, 5))]
        initial, columns, _ = choose(c, fn)
        est = fit(initial, a, k)
        for weight in (1.5, 1.0, 2.5):
            final = refine(c, initial, est, weight=weight)
            r, columns, _ = choose(final, fn, columns)
            decoded = perm[np.arange(6), r]
            decoded = decoded[np.argsort(decoded[:, 0])]
            print("weight", weight, int((decoded == truth).all(1).sum()), flush=True)
        print(
            "reordered matrices",
            seed,
            "finished",
            flush=True,
        )


def sensitivity(root, truth):
    """Vary only the initial reorientation of the shaded illustrations."""
    from unittest.mock import patch

    import features
    from drawings import bind

    fn = build()
    original = features.turn
    for offset, cut in [
        (-0.1, 90),
        (0.1, 90),
        (0, 65),
        (0, 115),
        (-0.25, 90),
        (0.25, 90),
    ]:

        def adjusted(image, angle, threshold, bias=offset, level=cut):
            if abs(angle) >= 30:
                return original(image, angle + bias, level)
            return original(image, angle, threshold)

        with patch.object(features, "turn", adjusted):
            initial, rows, _, _ = bind(prepare(root), fn)
        print(
            "angle change",
            offset,
            "threshold",
            cut,
            "initial",
            int((initial == truth).all(1).sum()),
            "final",
            int((rows == truth).all(1).sum()),
            flush=True,
        )
        if not np.array_equal(rows, truth):
            print("Differing P anchors", np.flatnonzero((rows != truth).any(1)) + 1)


if __name__ == "__main__":
    root = TASK / "environment" / "assets"
    cv.setNumThreads(1)
    png_check(root)
    truth = np.array(
        [
            [int(v[1:]) - 1 for v in row[:6]]
            for row in json.loads((TASK / "tests/gt.json").read_bytes())
        ]
    )
    conventional(drawings(root), truth)
    if "--relabel" in sys.argv or "--trees" in sys.argv:
        data = prepare(root)
        tree_bounds(data, truth)
        if "--relabel" in sys.argv:
            relabel(data, truth)
    if "--sensitivity" in sys.argv:
        sensitivity(root, truth)
