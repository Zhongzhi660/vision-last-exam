"""Prompt-only, workspace metadata and privileged pose controls for PROBES.md."""

import argparse
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from measure import ASSETS, TASK, grade


def command(tracks, pairs, n):
    payload = {}
    for pair in pairs:
        x, y = (tracks[c] for c in pair)
        vector = np.einsum("tji,tj->ti", x[:, :3, :3], y[:, :3, 3]-x[:, :3, 3])
        u = vector / np.linalg.norm(vector, axis=1, keepdims=True)
        sums = u.reshape(n, -1, 3).sum(1)
        directions = sums / np.linalg.norm(sums, axis=1, keepdims=True)
        payload[pair] = np.rint(directions*10000).astype(int).tolist()
    return payload


def public_inputs():
    text = (TASK / "instruction.md").read_text(encoding="utf-8")
    pairs = re.search(r"`{3}text\n([^\n]+)", text)[1].split()
    n = int(re.search(r"Each trace has (\d+) updates", text)[1])
    count = int(re.search(r"Index its ([\d,]+) frames", text)[1].replace(",", ""))
    fixed = {pair: [[0, 0, 1]]*n for pair in pairs}

    # Read all workspace sidecars. No image or video decoder is used.
    files = {path.name: path.read_text(encoding="utf-8")
             for path in ASSETS.rglob("*") if path.suffix.lower() in (".csv", ".json", ".txt")}
    setup = json.loads(files["mounts.json"])
    tracks = {}
    for k, pose in setup["pose0"].items():
        cloud = np.loadtxt(files[f"{k}.csv"].splitlines(), delimiter=",", skiprows=1)
        assert cloud.ndim == 2 and cloud.shape[1] == 3
        np.testing.assert_allclose(cloud.max(0)+cloud.min(0), 0, atol=1e-4)
        tracks[k] = np.repeat(np.asarray(pose)[None], count, axis=0)
    metadata_only = command(tracks, pairs, n)
    return {"prompt_only": fixed, "all_non_media": metadata_only}


def privileged(source):
    # Independent diagnostics using the measurement stream. The visual
    # reference receives none of these values after frame zero.
    from rebuild import KEYS, N, PLAN, mesh, motion, origin
    with ZipFile(source / "real.zip") as raw, ZipFile(source / "models.zip") as models:
        exact = {k: motion(raw, k, origin(mesh(models, k))) for k in KEYS}
    samples = N // PLAN["bin_frames"]
    pairs = PLAN["directions"]
    controls = {}
    for label, column in [("true_centers_only", slice(0, 3)), ("true_attitudes_only", 3)]:
        tracks = {}
        for k, trajectory in exact.items():
            tracks[k] = trajectory.copy()
            tracks[k][:, :3, column] = trajectory[0, :3, column]
        controls[label] = command(tracks, pairs, samples)

    for stride in (6, 12, 18, 24, 30, 60, 90, 120):
        ids = np.unique(np.r_[np.arange(0, N, stride), N-1])
        times = np.arange(N)
        tracks = {}
        for k, trajectory in exact.items():
            rows = trajectory[ids, :3]
            rotations = Slerp(ids, Rotation.from_matrix(rows[:, :, :3]))(times).as_matrix()
            p = np.column_stack([np.interp(times, ids, x) for x in rows[:, :, 3].T])
            tracks[k] = np.concatenate([rotations, p[:, :, None]], axis=2)
        controls[f"exact_every_{stride}_frames"] = command(tracks, pairs, samples)
    return controls


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Add privileged controls using local ZIPs")
    args = parser.parse_args()
    computed = public_inputs()
    if args.source is not None:
        computed.update(privileged(args.source))
    print(json.dumps({label: grade(row) for label, row in computed.items()}, indent=2))
