"""Apply visual observations, capacity four and column layout to the restored scans."""

import csv
from itertools import combinations
from pathlib import Path

import cv2 as cv
import numpy as np
from restore import assemble
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components

OBSERVATIONS = Path(__file__).with_name("observations.csv")


def observations(path=OBSERVATIONS):
    with path.open() as stream:
        return {r["card"]: set(r["traits"].split()) for r in csv.DictReader(stream)}


def spans(image):
    """Dimensions of the smallest centered rectangle containing all printed ink."""
    x, y, w, h = cv.boundingRect(255 - image)
    height, width = image.shape
    return width - 2 * min(x, width - x - w), height - 2 * min(y, height - y - h)


def layout(group, sizes):
    """Minimize the two width discrepancies and the column height discrepancy."""

    def cost(i, j, k, l):
        a, b = sizes[group[i]]
        c, d = sizes[group[j]]
        e, f = sizes[group[k]]
        g, h = sizes[group[l]]
        return abs(a - c) + abs(e - g) + abs(b + d - f - h)

    return min(cost(0, 1, 2, 3), cost(0, 2, 1, 3), cost(0, 3, 1, 2))


def components(planes, photos, candidates):
    # Find any feasible assignment. Replacing it while keeping four photos
    # per design moves pictures around directed cycles of the design graph.
    allowed = np.array([[p in candidates[k] for p in planes] for k in photos])
    assert len(photos) == 4 * len(planes)
    _, slots = linear_sum_assignment(~np.repeat(allowed, 4, axis=1))
    assigned = slots // 4
    assert np.all(allowed[np.arange(len(photos)), assigned])
    graph = np.zeros((len(planes), len(planes)), bool)
    np.logical_or.at(graph, assigned, allowed)
    count, labels = connected_components(graph, connection="strong")
    for i in range(count):
        yield (
            [p for p, label in zip(planes, labels) if label == i],
            [k for k, label in zip(photos, labels[assigned]) if label == i],
        )


def alternatives(planes, photos, candidates, sizes):
    """Exact disjoint cover for this component, retaining the best two covers."""
    choices = {}
    for p in planes:
        possible = [k for k in photos if p in candidates[k]]
        fixed = [k for k in possible if len(candidates[k].intersection(planes)) == 1]
        free = [k for k in possible if k not in fixed]
        options = []
        for extra in combinations(free, 4 - len(fixed)):
            group = tuple(sorted([*fixed, *extra]))
            options.append((layout(group, sizes), group))
        choices[p] = sorted(options)
    best = []

    def visit(remaining, used, total, selected):
        if not remaining:
            best.append((total, selected))
            best.sort(key=lambda item: item[0])
            del best[2:]
            return
        available = {
            p: [(cost, q) for cost, q in choices[p] if used.isdisjoint(q)]
            for p in remaining
        }
        p = min(remaining, key=lambda design: len(available[design]))
        if not available[p]:
            return
        # Dropping conflicts between remaining groups can only lower the cost.
        lower = total + sum(opts[0][0] for opts in available.values())
        if len(best) == 2 and lower >= best[-1][0]:
            return
        for cost, q in available[p]:
            visit(
                [d for d in remaining if d != p],
                used.union(q),
                total + cost,
                {**selected, p: q},
            )

    visit(planes, set(), 0, {})
    return best


def assign(planes, photos, candidates, sizes, verbose=False):
    result = {}
    for group, keys in components(planes, photos, candidates):
        best = alternatives(group, keys, candidates, sizes)
        assert best and (len(best) == 1 or best[1][0] > best[0][0])
        if verbose and len(group) > 1:
            print(
                " ".join(group),
                "best and next distinct cover costs",
                [s for s, _ in best],
            )
        result.update(best[0][1])
    return result


def complete(drawings, restored, pieces):
    features = observations()
    planes = sorted(row[0] for row in drawings)
    photos = sorted(restored)
    assert set(features) == set(planes + photos)
    candidates = {k: {p for p in planes if features[k] <= features[p]} for k in photos}
    sizes = {k: spans(assemble(pieces, restored[k])) for k in photos}
    groups = assign(planes, photos, candidates, sizes, verbose=True)
    return [row + [[restored[k] for k in groups[row[0]]]] for row in drawings]
