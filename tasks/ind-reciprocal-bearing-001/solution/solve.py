"""Replay all six directed pointing traces using the video and calibration."""

import json
from pathlib import Path
import sys

import cv2
import numpy as np

import fit
import optics
import storyboard


def unit(array):
    return array / np.linalg.norm(array, axis=-1, keepdims=True)


def output(tracks):
    answer = {}
    for pair in ("BC", "TB", "BT", "CB", "TC", "CT"):
        a, b = (tracks[k] for k in pair)
        sight = (b[:, :, 3] - a[:, :, 3])[:, None, :] @ a[:, :, :3]
        commands = unit(unit(sight).reshape(180, 6, 3).mean(1))
        answer[pair] = np.rint(10000*commands).astype(int).tolist()
    return answer


def read_video(assets):
    cap = cv2.VideoCapture(str(assets / "handling.mp4"))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if len(frames) != 1080:
        raise ValueError("Could not decode the full recording")
    return frames


def recover(frames, key):
    body = optics.Package(key)
    ids = storyboard.samples(key)
    tracker = fit.Tracker(frames, body, ids)
    poses = tracker.register(*tracker.coarse())
    return tracker.dense(tracker.refine(poses))


def main(workspace):
    cv2.setNumThreads(1)
    assets = workspace / "assets"
    optics.calibrate(assets)
    frames = read_video(assets)
    tracks = {k: recover(frames, k) for k in "BCT"}
    (workspace / "answer.json").write_text(json.dumps(output(tracks)) + "\n", encoding="ascii")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
