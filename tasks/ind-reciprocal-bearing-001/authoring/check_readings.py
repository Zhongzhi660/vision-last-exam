"""Post-freeze check of the visual correspondences against independent poses."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import least_squares

from measure import ASSETS
from rebuild import KEYS, mesh, motion, origin
import mounts

RIG = json.loads((ASSETS / "mounts.json").read_bytes())
K = np.array(RIG["K"])


def project(q):
    h = q @ K.T
    return h[..., :2]/h[..., 2:]


def correspondences(table):
    groups = defaultdict(list)
    for t, row in table.items():
        for i, p in (row.items() if isinstance(row, dict) else enumerate(row)):
            if p is not None:
                groups[i].append((t, p))
    return groups


def triangulate(observations, trajectory):
    frames, uv = zip(*observations)
    transforms = trajectory[list(frames), :3]
    rays = K[:2] - np.array(uv)[:, :, None]*K[2]
    constraints = (rays @ transforms).reshape(-1, 4)
    start, _, rank, _ = np.linalg.lstsq(constraints[:, :3], -constraints[:, 3], rcond=None)
    assert rank == 3

    def residual(q):
        return (project(transforms @ np.r_[q, 1.])-np.array(uv)).ravel()

    return least_squares(residual, start, method="lm").x


def discrepancy(q, observation, trajectory):
    t, click = observation
    prediction = project(trajectory[t, :3] @ np.r_[q, 1.])
    return float(np.linalg.norm(prediction-click))


def report(rows):
    groups = []
    for marker, entries in rows.items():
        groups.extend(row[1] for row in entries)
    return {
        "n": len(groups),
        "median_p95_max_px": np.percentile(groups, [50, 95, 100]).round(3).tolist(),
        "frame_and_error_px_by_feature": rows,
    }


def run(source):
    with ZipFile(source / "real.zip") as raw, ZipFile(source / "models.zip") as models:
        paths = {k: motion(raw, k, origin(mesh(models, k))) for k in KEYS}
    stats = {}
    for key, path in paths.items():
        upright = correspondences(mounts.UPRIGHT.get(key, {}))
        lifted = correspondences(mounts.LIFTS[key])
        rows = defaultdict(list)
        for marker, points in lifted.items():
            for i, item in enumerate(points):
                training = upright[marker] if key != "T" else points[:i]+points[i+1:]
                q = triangulate(training, path)
                err = discrepancy(q, item, path)
                rows[marker].append([item[0], round(err, 4)])
        stats[key] = report(rows)

    # Approximate lid centers can be estimated from partly visible arcs.
    # They are separate from the physically attached point correspondences.
    initial = np.asarray(RIG["pose0"]["C"])
    lid = -50*initial[:, :3].T @ RIG["table"]["normal"]
    checks = [[t, round(discrepancy(lid, (t, p), paths["C"]), 4)] for t, p in mounts.LID.items()]
    stats["C_lid"] = report({"center": checks})
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    print(json.dumps(run(parser.parse_args().source), indent=2))
