"""Render all human readings on their source frames for visual review."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from measure import ASSETS
import mounts
import solve
import storyboard


def crop(frame, center, width, scale):
    start = np.rint(np.asarray(center)-width/2).astype(int)
    x, y = start = np.clip(start, [0, 0], [640-width, 480-width])
    tile = cv2.resize(frame[y:y+width, x:x+width], (width*scale, width*scale),
                      interpolation=cv2.INTER_CUBIC)

    def point(xy):
        return np.rint((np.asarray(xy) - start + .5)*scale-.5).astype(int)

    return tile, point


def caption(image, text):
    row = cv2.copyMakeBorder(image, 26, 0, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(row, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, .52,
                (250, 250, 250), 1, cv2.LINE_AA)
    return row


def observations(frames, key):
    picks = {
        t: {i: p for i, p in enumerate(row) if p is not None}
        for t, row in mounts.UPRIGHT.get(key, {}).items()
    }
    picks.update({t: row.copy() for t, row in mounts.LIFTS[key].items()})
    if key == "C":
        for t, xy in mounts.LID.items():
            picks.setdefault(t, {})["L"] = xy
    for t, row in sorted(picks.items()):
        center = np.mean(list(row.values()), axis=0)
        tile, uv = crop(frames[t], center, 142, 2)
        marked = tile.copy()
        for k, xy in row.items():
            px = uv(xy)
            color = (50, 244, 255) if k in (5, "L") else (255, 220, 55)
            cv2.circle(marked, px, 8, color, 1, cv2.LINE_AA)
            cv2.putText(marked, str(k), px+[8, -6], 0, .46, color, 1, cv2.LINE_AA)
        yield caption(np.hstack([tile, marked]), f"{key}  frame {t}    image / readings")


def sketches(frames, key):
    for t, x, y, roll, tilt, spin in storyboard.SKETCH[key]:
        center = np.array([x, y])*16
        tile, uv = crop(frames[t], center, 202, 1)
        tip = center + 70*np.array([np.sin(np.radians(roll)), -np.cos(np.radians(roll))])
        cv2.arrowedLine(tile, uv(center), uv(tip), (235, 255, 0), 1, cv2.LINE_AA)
        cv2.circle(tile, uv(center), 6, (235, 255, 0), 1, cv2.LINE_AA)
        yield caption(tile, f"{key} {t}  {roll}/{tilt}/{spin}")


def save(directory, name, tiles, columns, rows=4):
    n = columns*rows
    while len(tiles) % columns:
        tiles.append(np.zeros_like(tiles[0]))
    for start in range(0, len(tiles), n):
        page = tiles[start:start+n]
        sheet = np.vstack([np.hstack(page[j:j+columns]) for j in range(0, len(page), columns)])
        assert cv2.imwrite(str(directory / f"{name}_{start//n:02d}.png"), sheet)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    directory = parser.parse_args().destination
    directory.mkdir(parents=True, exist_ok=True)
    frames = solve.read_video(ASSETS)
    for code in "BCT":
        save(directory, f"points_{code}", list(observations(frames, code)), 2)
        save(directory, f"sketch_{code}", list(sketches(frames, code)), 6)
