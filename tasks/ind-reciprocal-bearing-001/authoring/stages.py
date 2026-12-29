"""Reproduce the complete predictions at each stage of the visual solution."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from measure import ASSETS, grade
import fit
import optics
import solve
import storyboard


def run(save=None):
    cv2.setNumThreads(1)
    optics.calibrate(ASSETS)
    frames = solve.read_video(ASSETS)
    outputs = {stage: {} for stage in ("coarse", "register", "refine", "dense")}
    if save is not None:
        save.mkdir(parents=True, exist_ok=False)
    for key in "BCT":
        ids = storyboard.samples(key)
        tracker = fit.Tracker(frames, optics.Package(key), ids)
        rough, prior = tracker.coarse()
        outputs["coarse"][key] = fit.expand(ids, rough)
        registered = tracker.register(rough, prior)
        outputs["register"][key] = fit.expand(ids, registered)
        refined = tracker.refine(registered)
        outputs["refine"][key] = fit.expand(ids, refined)
        outputs["dense"][key] = tracker.dense(refined)
    if save is not None:
        for label, streams in outputs.items():
            np.savez(save / label, **streams)
    return {stage: grade(solve.output(tracks)) for stage, tracks in outputs.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, help="Optional new private directory for visual fits")
    print(json.dumps(run(parser.parse_args().save), indent=2))
