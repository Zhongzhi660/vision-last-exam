"""Reconstruct each atlas from the archived PDF and verify its physical page keys."""

import csv
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
import pymupdf
from atlas import REGISTER, key, sheets

TASK = Path(__file__).resolve().parents[1]
PDF_DIGEST = "58c8f6491e6b5f0a989a80baa79a1ec7f0daa3a733d83cade2feafd6151888aa"
# These shaded panels have feature callouts close enough to be linked at the first dilation.
CALLOUTS = {
    "33F",
    "37F",
    "37T",
    "37S",
    "45S",
    "47T",
    "49S",
    "51T",
    "53T",
    "59F",
    "63T",
    "65S",
    "67F",
    "71F",
    "81S",
    "87F",
    "87T",
    "87S",
    "109S",
    "111F",
    "113F",
    "115F",
    "117F",
    "135F",
    "135S",
    "137T",
    "137S",
    "145F",
    "147T",
    "159S",
    "165S",
    "177F",
    "179T",
}


def mask(ink, labels, k, box):
    left, top, width, height = map(int, box[:4])
    z = np.s_[top : top + height, left : left + width]
    return np.where(labels[z] == k, ink[z], np.uint8(0))


def tight(ink):
    x, y, w, h = cv.boundingRect(ink)
    return ink[y : y + h, x : x + w]


def components(ink, d):
    expanded = cv.dilate(ink, np.ones((d, d), np.uint8)) if d > 1 else ink
    _, labels, stats, _ = cv.connectedComponentsWithStats(expanded)
    return labels, stats


def silhouettes(a):
    h, w = a.shape
    ink = 255 - a[int(0.12 * h) : int(0.872 * h), int(0.563 * w) :]
    labels, stats = components(ink, 11)
    regions = []
    for k, box in enumerate(stats[1:], start=1):
        _x, y, bw, bh, _ = box
        if bw >= 0.155 * w and 0.03 * h <= bh <= 0.58 * h:
            region = tight(mask(ink, labels, k, box))
            regions.append((int(y), 255 - region))
    assert len(regions) == 3
    return [a for _, a in sorted(regions, key=lambda b: b[0])]


def remove_callout(a, key):
    if key not in CALLOUTS:
        return a
    if key == "37S":
        # Clear the arrow and its attached caption while retaining the tailwheel.
        y, x = np.ogrid[: a.shape[0], : a.shape[1]]
        a = a.copy()
        a[(x >= 426) & (y >= 196) & (x + y >= 662)] = 0
        return tight(a)
    labels, stats = components(a, 1 if key == "37F" else 2)
    k = 1 + np.argmax(stats[1:, 4])
    return tight(mask(a, labels, k, stats[k]))


def shaded(a, page):
    h, w = a.shape
    ink = 255 - a[: int(0.80 * h), : int(0.65 * w)]
    labels, stats = components(ink, 7)
    regions = []
    for k, box in enumerate(stats[1:], start=1):
        x, _y, bw, bh, area = map(int, box)
        if (
            w * 0.055 < bw < w * 0.47
            and 0.11 * h < bh < 0.64 * h
            and area > h * w * 0.002
        ):
            regions.append((area, k, x + bw // 2))
    largest = sorted(regions, reverse=True)[:3]
    assert len(largest) == 3
    result = []
    for view, (_, k, _) in zip("FTS", sorted(largest, key=lambda b: b[-1])):
        art = tight(mask(ink, labels, k, stats[k]))
        result.append(255 - remove_callout(art, f"{page}{view}"))
    return result


def native(pdf, page):
    ref = pdf[page - 1].get_images()[0]
    assert ref[4] == 1
    raw = pdf.extract_image(ref[0])
    assert raw["ext"] == "png"
    return cv.imdecode(np.frombuffer(raw["image"], np.uint8), cv.IMREAD_GRAYSCALE)


def extract(source):
    assert hashlib.sha256(source.read_bytes()).hexdigest() == PDF_DIGEST, (
        "Different PDF edition"
    )
    with REGISTER.open() as f:
        rows = list(csv.DictReader(f))
    pages = [int(r["drawing_pdf"]) for r in rows]
    assert len(pages) == len(set(pages)) == 60 and set(pages) <= set(range(21, 184, 2))
    assert all(p + 1 == int(r["photo_pdf"]) for r, p in zip(rows, pages))
    gt = key()
    assert gt == json.loads((TASK / "tests/gt.json").read_bytes())
    with REGISTER.with_name("crops.csv").open() as f:
        boxes = {
            (int(r["photo_pdf"]), r["panel"]): tuple(
                int(r[k]) for k in ("x0", "y0", "x1", "y1")
            )
            for r in csv.DictReader(f)
        }
    assert len(boxes) == 240
    cards = {}
    with pymupdf.open(source) as pdf:
        for page in pages:
            image = native(pdf, page)
            for shadow, panels in (
                (False, silhouettes(image)),
                (True, shaded(image, page)),
            ):
                for view, art in zip("FTS", panels):
                    cards[page, view, shadow] = art
            photos = native(pdf, page + 1)
            for label in "ABCD":
                x, y, u, v = boxes[page + 1, label]
                assert 0 <= x < u <= photos.shape[1] and 0 <= y < v <= photos.shape[0]
                cards[page + 1, label, None] = photos[y:v, x:u].copy()
    assert (
        len(cards)
        == len({hashlib.sha256(a.tobytes()).digest() for a in cards.values()})
        == 600
    )
    return cards


def verify(source):
    cards = extract(source)
    with TemporaryDirectory() as temp:
        out = Path(temp)
        sheets(out, lambda p, v, s: cards[p, v, s])
        assets = TASK / "environment/assets"
        assert sorted(p.name for p in out.iterdir()) == sorted(
            p.name for p in assets.iterdir()
        )
        same = 0
        for p in sorted(assets.iterdir()):
            other = out / p.name
            if p.read_bytes() == other.read_bytes():
                same += 1
                continue
            # Compression can vary between zlib versions.
            assert p.suffix == ".png" and np.array_equal(
                cv.imread(str(p), 0), cv.imread(str(other), 0)
            ), p
        print(
            f"60 spreads, 600 distinct panels, identical pixels and inventory, {same}/79 assets byte identical"
        )


if __name__ == "__main__":
    cv.setNumThreads(1)
    verify(Path(sys.argv[1]))
