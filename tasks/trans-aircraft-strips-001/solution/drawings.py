"""Recover the six drawing decks by joint assignment."""

import cv2 as cv
from assemble import build, choose
from features import DECKS, drawings, raw_features
from geometry import contours, lateral, matrices
from profiles import fit, refine, similarities


def prepare(assets):
    cv.setNumThreads(1)
    decks = drawings(assets)
    dims, distances = raw_features(decks)
    strengths, peaks = lateral(decks)
    contour = contours(decks)
    costs = matrices(dims, distances, peaks, contour)
    kernels = [similarities(decks[i]) for i in [2, 5]]
    return costs, strengths, kernels


def bind(features, fn):
    costs, strengths, kernels = features
    initial, cols, _ = choose(costs, fn)
    estimates = fit(initial, strengths, kernels)
    final = refine(costs, initial, estimates)
    result, cols, _ = choose(final, fn, cols)
    return initial, result, final, cols


def ids(rows):
    return [[f"{d}{v + 1:02d}" for d, v in zip(DECKS, row)] for row in rows]


def reconstruct(assets):
    data = prepare(assets)
    first, answer, _, _ = bind(data, build())
    print(
        f"{len(answer)} drawing groups, {int((first != answer).any(1).sum())} refined"
    )
    return ids(answer)
