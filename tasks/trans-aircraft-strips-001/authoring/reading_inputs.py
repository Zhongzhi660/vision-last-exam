"""Recreate the visual audit from a recovered catalogue and restored pictures."""

import csv
import hashlib
import json
import random
import sys
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
sys.path.insert(0, str(TASK / "solution"))
from features import ANGLES
from restore import assemble, photos

PROMPT = """Match each of five numbered halftone photographs to its design in this catalogue of 60 aircraft. Each cell has a two-digit code, one planform at left and a head-on view between two side drawings at right. Some views may be mirrored. Allow changes in perspective, equipment, variants, wheels or floats and markings. Aircraft in the same formation may overlap. Each picture has one correct design. The five pictures are sampled freely and may repeat designs. Compare visible geometry and construction. Return only a JSON array of five objects in photo order. In each object give "rank" as the four most likely distinct integer catalogue codes (1 to 60, most likely first), "confidence" in the top choice as "high", "medium" or "low", and "cue" as a short specific description of the visible evidence. No aircraft names or page references are needed."""
PROTOCOL = """This is a component study. Only automatic drawing groups and automatically reassembled, shuffled pictures are used. Perform two passes through the pool of 240 pictures in random batches of five. Vary the order of the catalogue and which plans and front views are shown. The model sees the entire catalogue in each request. No score feedback, grouping constraints, archive pages, aircraft names or key. Accept the first complete responses. Ignore individually unparseable rankings. Record 12,9,6 for a first choice with high, medium or low confidence, 4,2,1 for the following ranks and 0 for all others. Sum over passes. Solve a capacity-four assignment, recording both single-pass and joint estimates. For a second, restricted comparison, join two designs when a photo's first choice disagrees with its current assignment. For each connected component, supply the candidate designs and all their assigned photos. For more than six linked designs, split by descending strength of the shared candidate scores using groups of at most six. Each comparison assigns all pictures with capacity four. Keep the pooled estimate if a response is invalid. Freeze both before comparing to the manual. These comparisons are assisted and are not whole-task trials."""
CHECK = """Identify the numbered pictures using the lettered designs. Each design is shown in two triplets of plan, head-on and side views. There are exactly four photographs for each design. Each picture has one answer. Perspective, equipment, variant, markings and the number of aircraft in the frame may differ. Use visual evidence and mutual exclusion. Return only a JSON object with "assign" as one string of letter labels in picture order using each label four times, and "cue" as a list of one short visible distinction per picture."""


def sha(b):
    return hashlib.sha256(b).hexdigest()


def resize(b, w, h):
    f = min(w / b.shape[1], h / b.shape[0])
    return cv.resize(
        b, None, fx=f, fy=f, interpolation=cv.INTER_AREA if f < 1 else cv.INTER_CUBIC
    )


def at(a, b, x, y, w, h):
    d = resize(b, w - 8, h - 10)
    t = y + (h - d.shape[0]) // 2
    l = x + (w - d.shape[1]) // 2
    a[t : t + d.shape[0], l : l + d.shape[1]] = d


def stock(root):
    raw = photos(root)

    @lru_cache(maxsize=360)
    def drawing(k):
        item = lookup[k]
        x, y, w, h = [int(item[t]) for t in ("x", "y", "width", "height")]
        view = 255 - sheet(item["file"])[y : y + h, x : x + w]
        x, y, w, h = cv.boundingRect(view)
        z = view[y : y + h, x : x + w]
        if k[0] in ANGLES:
            span = int(np.ceil(np.hypot(w, h)))
            m = cv.getRotationMatrix2D((w / 2, h / 2), ANGLES[k[0]], 1)
            m[:, 2] += (span - w) / 2, (span - h) / 2
            z = cv.warpAffine(z, m, (span, span))
            x, y, w, h = cv.boundingRect(z)
            z = z[y : y + h, x : x + w]
        return 255 - z

    @lru_cache(maxsize=30)
    def sheet(file):
        return cv.imread(str(root / file), 0)

    def picture(layout):
        im = assemble(raw, layout)
        x, y, w, h = cv.boundingRect(255 - im)
        return cv.GaussianBlur(im[y : y + h, x : x + w], (0, 0), 1.6)

    with (root / "inventory.csv").open() as f:
        lookup = {q["id"]: q for q in csv.DictReader(f)}
    return drawing, picture


def panel(drawing, k, r, shade):
    width, height = 856, 408
    a = np.full((height, width), 255, "uint8")
    plan, front = (3, 4) if shade else (0, 1)
    at(a, drawing(r[plan]), 3, 9, 366, 385)
    for i, t, b in [(2, 0, 151), (front, 151, 259), (5, 259, 408)]:
        at(a, drawing(r[i]), 379, t, 473, b - t)
    a[0:47, :69] = 18
    cv.putText(
        a, str(k).zfill(2), (7, 34), cv.FONT_HERSHEY_SIMPLEX, 1.08, 255, 2, cv.LINE_AA
    )
    cv.rectangle(a, (0, 0), (width - 1, height - 1), 185, 2)
    return a


def page(drawing, rows, order, offset, shade):
    a = [
        panel(drawing, j + 1, rows[order[j]], shade) for j in range(offset, offset + 6)
    ]
    return np.vstack([np.hstack(a[i : i + 2]) for i in range(0, 6, 2)])


def plans(rows, restored):
    for n in (0, 1):
        rng = random.Random(402570 + n * 92122)
        order = list(range(60))
        rng.shuffle(order)
        keys = sorted(restored)
        rng.shuffle(keys)
        for j in range(0, len(keys), 5):
            yield {"cards": keys[j : j + 5], "pass_id": n, "order": order}


def store(folder, name, img):
    data = cv.imencode(".png", img, [cv.IMWRITE_PNG_COMPRESSION, 3])[1].tobytes()
    if folder:
        (folder / name).write_bytes(data)
    return sha(data)


def request(folder, num, prompt, images):
    raw = (json.dumps({"prompt": prompt, "images": images}, indent=2) + "\n").encode()
    if folder:
        f = folder / f"test{num:03d}"
        f.mkdir()
        (f / "input.json").write_bytes(raw)
    return sha(raw)


def export(rows, restored, root, folder=None):
    cv.setNumThreads(1)
    drawing, picture = stock(root)
    pics = {}
    out = {}
    for idx, c in enumerate(plans(rows, restored), 1):
        n = c["pass_id"]
        if (idx - 1) % 48 == 0:
            base = []
            for i in range(0, 60, 6):
                name = f"book{n}-{i // 6:02d}.png"
                digest = store(folder, name, page(drawing, rows, c["order"], i, n))
                base.append(
                    [f"Catalogue sheet {i // 6 + 1} of 10", "../" + name, digest]
                )
        images = base[:]
        for j, k in enumerate(c["cards"]):
            name = k + ".png"
            if k not in pics:
                pics[k] = store(folder, name, resize(picture(restored[k]), 1240, 950))
            images.append([f"Photograph {j + 1}", "../" + name, pics[k]])
        out[f"test{idx:03d}"] = request(folder, idx, PROMPT, images)
    return out


def triplets(drawing, row):
    grey = np.full((860, 1580), 255, np.uint8)
    for i, k in enumerate(row):
        a, b = [(0, 394), (394, 585), (585, 860)][i % 3]
        at(grey, drawing(k), 790 * (i // 3), a, 790, b - a)
    return grey


def comparison_requests(rows, restored, root, cases, folder=None, prompt=CHECK):
    cv.setNumThreads(1)
    drawing, picture = stock(root)
    out = {}
    for idx, c in enumerate(cases, 1):
        labels = []
        for i, k in enumerate(c["designs"]):
            name = k + ".png"
            digest = store(folder, name, triplets(drawing, rows[int(k[1:]) - 1]))
            labels.append(["Design " + chr(65 + i), "../" + name, digest])
        for j, k in enumerate(c["cards"]):
            name = k + ".png"
            digest = store(folder, name, resize(picture(restored[k]), 1240, 950))
            labels.append([f"Picture {j + 1}", "../" + name, digest])
        out[f"test{idx:03d}"] = request(
            folder, idx, prompt if isinstance(prompt, str) else prompt(c), labels
        )
    return out
