"""Lay out original black and white scans without resampling."""

import csv
import struct
import zlib
from pathlib import Path

import numpy as np

SIDE = 960
DRAWINGS = "PFSUVW"
DECKS = DRAWINGS + "LRT"
VIEWS = dict(zip(DRAWINGS, "TFSTFS"))
REGISTER = Path(__file__).with_name("register.csv")


def png(image):
    assert image.dtype == np.uint8 and np.all((image == 0) | (image == 255))

    def chunk(kind, data):
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data))
        )

    h, w = image.shape
    header = struct.pack(">IIBBBBB", w, h, 1, 0, 0, 0, 0)
    records = np.pad(np.packbits(image, axis=1), ((0, 0), (1, 0)))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(records.tobytes(), 9))
        + chunk(b"IEND", b"")
    )


def read_tables():
    with REGISTER.open() as stream:
        rows = list(csv.DictReader(stream))
    with REGISTER.with_name("cuts.csv").open() as stream:
        cuts = list(csv.DictReader(stream))
    pages = {int(row["photo_pdf"]) for row in rows}
    assert len(rows) == len(pages) == 60
    assert len(cuts) == 240 and {(int(c["photo_pdf"]), c["panel"]) for c in cuts} == {
        (n, letter) for n in pages for letter in "ABCD"
    }
    return rows, cuts


def instructions(c):
    pieces = []
    for j in range(1, 9):
        k, op, dy = c[f"id{j}"], c[f"flip{j}"], int(c[f"dy{j}"])
        assert op in {"N", "H", "V", "R"} and dy in {-24, -12, 0, 12, 24}
        pieces.append([k, op, dy])
    return [c["left"], pieces, c["right"]]


def key():
    rows, cuts = read_tables()
    return sorted(
        [
            [row[k] for k in DRAWINGS]
            + [
                sorted(
                    instructions(c) for c in cuts if c["photo_pdf"] == row["photo_pdf"]
                )
            ]
            for row in rows
        ]
    )


def split(image, c):
    whole = np.full((1200, 1536), 255, np.uint8)
    h, w = image.shape
    assert h <= 1152 and w <= 1536 and h % 2 == w % 2 == 0
    i, j = (1200 - h) // 2, (1536 - w) // 2
    whole[i : i + h, j : j + w] = image
    yield c["left"], whole[:, :384].copy()
    yield c["right"], whole[:, -384:].copy()
    for pos, (name, op, dy) in enumerate(instructions(c)[1]):
        x = 384 + 96 * pos
        source = whole[:, x : x + 96]
        # The answer first reflects and then translates. Invert in reverse order.
        piece = np.roll(source, -dy, axis=0)
        if op in ("H", "R"):
            piece = piece[:, ::-1]
        if op in ("V", "R"):
            piece = piece[::-1]
        yield name, piece.copy()


def sheets(out, loader):
    rows, cuts = read_tables()
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    photos = {}
    for c in cuts:
        for k, img in split(loader(int(c["photo_pdf"]), c["panel"], None), c):
            assert k not in photos
            photos[k] = img
    assert len(photos) == 2400
    index = []
    for deck in DECKS:
        if deck in DRAWINGS:
            bank = {
                r[deck]: loader(int(r["drawing_pdf"]), VIEWS[deck], deck in "UVW")
                for r in rows
            }
            width, height = 960, 960
        else:
            bank = {k: v for k, v in photos.items() if k.startswith(deck)}
            width, height = (96 if deck == "T" else 384), 1200
        across = 3840 // width
        count = across * (2880 // height)
        order = sorted(bank)
        assert len(order) % count == 0
        for low in range(0, len(order), count):
            image = np.full((2880, 3840), 255, np.uint8)
            file = f"{deck}_{low // count + 1:02}.png"
            for n, label in enumerate(order[low : low + count]):
                x = (n % across) * width
                y = (n // across) * height + (2880 - height * (2880 // height)) // 2
                art = bank[label]
                h, w = art.shape
                assert h <= height and w <= width
                if deck not in DRAWINGS:
                    assert (w, h) == (width, height)
                u = x + (width - w) // 2
                v = y + (height - h) // 2
                image[v : v + h, u : u + w] = art
                index.append([label, file, x, y, width, height])
            (out / file).write_bytes(png(image))
    assert len(index) == 2760
    with (out / "inventory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["id", "file", "x", "y", "width", "height"])
        writer.writerows(index)
