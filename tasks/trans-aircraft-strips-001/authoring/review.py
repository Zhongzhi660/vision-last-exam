"""Inspect exactly where each complete submission differs from the published groups."""

import csv
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np
from reading_inputs import HERE, TASK, resize, stock
from restore import assemble, photos


def index(rows):
    drawings = {k: r[0] for r in rows for k in r[:6]}
    owners = {p[0]: r[0] for r in rows for p in r[6]}
    frames = {p[0]: p for r in rows for p in r[6]}
    return drawings, owners, frames


def changes(a, b):
    return {k: (a[k], b[k]) for k in sorted(a) if a[k] != b[k]}


def joins(frame):
    l, b, r = frame
    ids = [l] + [x[0] for x in b] + [r]
    return set(itertools.pairwise(ids))


def diagnose(truth, doc):
    answer = json.loads(doc["prediction_utf8"])
    draws, owner, frames = index(truth)
    sent, placed, proposed = index(answer)
    dc = changes(draws, sent)
    pc = changes(owner, placed)
    incorrect = sorted(k for k in frames if frames[k] != proposed[k])
    group_movement = Counter(pc.values())
    intact = sum(n == 4 for n in group_movement.values())
    expected = {j for f in frames.values() for j in joins(f)}
    predicted = {j for f in proposed.values() for j in joins(f)}
    wrong = doc["report"]
    assert 300 - len(dc) == wrong["correct_drawing_links"]
    assert 240 - len(pc) == wrong["correct_photo_owners"]
    assert 240 - len(incorrect) == wrong["correct_photographs"]
    print(doc["trial"], "from source to prediction")
    print("Changed drawing owners", dc)
    print("Changed photograph owners", pc)
    print("Whole sets of four linked to another design", intact)
    print("Incorrect photos", *incorrect)
    print(
        "Correct ordered neighbor IDs ignoring flips and heights",
        len(expected & predicted),
        "/",
        len(expected),
    )
    print(
        "Correctly restored photos assigned to the wrong entry",
        len(pc.keys() - set(incorrect)),
    )
    return dc, pc, incorrect


def label(img, x, y, text, color=(76, 65, 19)):
    cv.putText(img, text, (x, y), cv.FONT_HERSHEY_SIMPLEX, 0.73, color, 2, cv.LINE_AA)


def render(root, truth, doc, errors, source, pieces, draw, picture):
    root.mkdir(parents=True, exist_ok=True)
    dc, pc, broken = errors
    known = {r[0]: r for r in truth}
    _, _, frames = index(truth)
    sent, owners, guess = index(json.loads(doc["prediction_utf8"]))
    name = doc["trial"]
    alert = (28, 50, 179)
    for left, right in sorted(
        {tuple(sorted(pair)) for pair in [*dc.values(), *pc.values()]}
    ):
        fig = np.full((1910, 2380, 3), 255, np.uint8)
        fig[:, 1187:1193] = 217
        for x, p in zip((0, 1190), (left, right)):
            label(
                fig,
                x + 18,
                32,
                f"{name}   /   {p}    PDF pages {source[p]} and {source[p] + 1}",
            )
            r = known[p]
            tasks = [(k, draw(k), sent[k]) for k in r[:6]]
            tasks.extend((frame[0], picture(frame), owners[frame[0]]) for frame in r[6])
            for n, (k, a, dest) in enumerate(tasks):
                i, j = (n % 3, n // 3) if n < 6 else (3 + (n - 6) // 2, n % 2)
                y, h = [(56, 405), (461, 188), (649, 245), (894, 505), (1399, 505)][i]
                u = x + 590 * j + 14
                a = resize(a, 554, h - 55)
                top = y + 42 + (h - 48 - a.shape[0]) // 2
                pos = u + (554 - a.shape[1]) // 2
                fig[top : top + a.shape[0], pos : pos + a.shape[1]] = a[:, :, None]
                if p != dest:
                    label(fig, u, y + 25, k + " submitted under " + dest, alert)
                else:
                    label(fig, u, y + 25, k)
        assert cv.imwrite(str(root / f"{name}_{left}_{right}.png"), fig)
    for k in broken:
        fig = np.full((2500, 1536, 3), 255, np.uint8)
        for y, origin, frame in [
            (0, "Source", frames[k]),
            (1250, "Submission", guess[k]),
        ]:
            # Apply the documented corrections including white fill, also on wrong submissions.
            img = assemble(pieces, frame)
            for j, (_, _, dy) in enumerate(frame[1]):
                x = 384 + 96 * j
                if dy > 0:
                    img[:dy, x : x + 96] = 255
                if dy < 0:
                    img[dy:, x : x + 96] = 255
            fig[y + 44 : y + 1244] = img[:, :, None]
            label(
                fig,
                12,
                y + 27,
                origin
                + " "
                + k
                + "   "
                + " ".join(f"{a}{b}{c:+}" for a, b, c in frame[1])
                + " "
                + frame[2],
            )
        assert cv.imwrite(str(root / f"{name}_{k}.png"), fig)


if __name__ == "__main__":
    truth = json.loads((TASK / "tests/gt.json").read_bytes())
    if len(sys.argv) > 1:
        cv.setNumThreads(1)
        dest = Path(sys.argv[1])
        with (HERE / "register.csv").open() as stream:
            pages = {r["P"]: int(r["drawing_pdf"]) for r in csv.DictReader(stream)}
        root = TASK / "environment/assets"
        context = (pages, photos(root), *stock(root))
    for file in sorted(HERE.glob("blind_q-*.json")):
        trial = json.loads(file.read_bytes())
        errs = diagnose(truth, trial)
        if len(sys.argv) > 1:
            render(dest, truth, trial, errs, *context)
