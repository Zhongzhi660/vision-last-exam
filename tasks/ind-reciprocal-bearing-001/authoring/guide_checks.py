"""Run the fixed manual-cue sensitivity experiments specified in PROBES.md."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from measure import ASSETS, grade
import mounts
import optics
import solve
import storyboard


def configure(label):
    rng = np.random.default_rng(20261229 + int(label == "J2"))
    if label in ("J1", "J2"):
        def jitter(point):
            if point is not None:
                return tuple(np.array(point) + rng.uniform(-1, 1, 2))

        for views in mounts.UPRIGHT.values():
            for t in views:
                views[t] = [jitter(p) for p in views[t]]
        for views in mounts.LIFTS.values():
            for t in views:
                views[t] = {i: jitter(p) for i, p in views[t].items()}
        for t in mounts.LID:
            mounts.LID[t] = jitter(mounts.LID[t])

    if label == "S":
        for code, rows in storyboard.SKETCH.items():
            grid = np.array(rows, float)
            grid[:, 1:3] += rng.uniform(-4, 4, (len(rows), 2))/16
            grid[:, 3:] += rng.uniform(-4, 4, (len(rows), 3))
            storyboard.SKETCH[code] = grid.tolist()

    if label == "D":
        for code, rows in storyboard.SKETCH.items():
            storyboard.SKETCH[code] = [
                r for i, r in enumerate(rows, 1) if i % 5 or i == len(rows)
            ]

    if label == "M":
        for code, views in mounts.LIFTS.items():
            mounts.LIFTS[code] = {
                t: views[t] for i, t in enumerate(views, 1) if i % 5 or t == 0
            }


def run(label, save):
    configure(label)
    cv2.setNumThreads(1)
    optics.calibrate(ASSETS)
    if label == "Sparse":
        tracks = {k: storyboard.initialize(optics.Package(k), np.arange(1080))[0] for k in "BCT"}
    else:
        if label == "Blank":
            frames = [np.full((480, 640, 3), 128, np.uint8)] * 1080
        else:
            frames = solve.read_video(ASSETS)
        tracks = {k: solve.recover(frames, k) for k in "BCT"}
    if save is not None:
        np.savez(save, **tracks)
    return grade(solve.output(tracks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["Normal", "J1", "J2", "S", "D", "M", "Blank", "Sparse"])
    parser.add_argument("--save", type=Path, help="Optional local, private pose archive")
    options = parser.parse_args()
    print(json.dumps({options.mode: run(options.mode, options.save)}, indent=2))
