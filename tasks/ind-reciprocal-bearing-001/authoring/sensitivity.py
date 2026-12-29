"""Reproduce the endpoint experiment and correlated-noise budget before tracking."""

import argparse
from itertools import groupby
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from rebuild import KEYS, N, PLAN, flags, mesh, motion, origin, targets


def bridge(stream, visible):
    timeline = np.arange(N)
    if not (visible[0] and visible[-1]):
        raise ValueError("Endpoint experiment needs both bracketing observations")
    filled = stream.copy()
    known = timeline[visible]
    for axis in range(3):
        filled[:, axis, 3] = np.interp(timeline, known, stream[visible, axis, 3])
    fitted = Slerp(known, Rotation.from_matrix(stream[visible, :3, :3]))
    filled[:, :3, :3] = fitted(timeline).as_matrix()
    return filled


def angles(a, b):
    rot = a[:, :3, :3] @ b[:, :3, :3].transpose(0, 2, 1)
    return np.degrees(Rotation.from_matrix(rot).magnitude())


def gap_stats(stream, filled, visible):
    records = []
    movement = np.linalg.norm(stream[:, :3, 3] - filled[:, :3, 3], axis=1)
    rotation = angles(stream, filled)
    for recorded_visible, frames in groupby(range(N), key=visible.__getitem__):
        if recorded_visible:
            continue
        indices = list(frames)
        a, b = indices[0]-1, indices[-1]+1
        shift = np.linalg.norm(stream[a, :3, 3] - stream[b, :3, 3])
        sweep = angles(stream[[a]], stream[[b]])[0]
        records.append({
            "hidden_inclusive": [a+1, b-1],
            "endpoint_mm_deg": np.round([shift, sweep], 4).tolist(),
            "worst_interpolation_mm_deg": np.round(
                [movement[indices].max(), rotation[indices].max()], 4
            ).tolist(),
        })
    return records


def errors(target, estimate):
    cosine = np.sum(target*estimate, axis=-1)
    theta_squared = np.degrees(np.arccos(np.clip(cosine, -1, 1)))**2
    delta_squared = np.sum(np.diff(target-estimate, axis=1)**2, axis=-1)
    windows = np.lib.stride_tricks.sliding_window_view(theta_squared, PLAN["sliding_bins"], axis=1)
    return np.sqrt(np.column_stack([
        theta_squared.mean(1), windows.mean(2).max(1), delta_squared.mean(1), theta_squared.max(1)
    ]))


def simulate(poses, target):
    rng = np.random.default_rng(PLAN["noise_seed"])
    base = np.stack(list(poses.values()))
    report = {}
    for duration in PLAN["noise_correlation_frames"]:
        stats = []
        for _ in range(PLAN["noise_trials"]):
            sample = base.copy()
            noise = rng.normal(size=(len(KEYS), N//duration, 6)) * PLAN["noise_std_mm_degrees"]
            noise = np.repeat(noise, duration, axis=1)
            sample[:, :, :3, 3] += noise[:, :, :3]
            rot = Rotation.from_rotvec(np.deg2rad(noise[:, :, 3:].reshape(-1, 3)))
            sample[:, :, :3, :3] @= rot.as_matrix().reshape(len(KEYS), N, 3, 3)
            aim = targets(dict(zip(KEYS, sample, strict=True)))
            stats.append(errors(target, np.stack(list(aim.values()))).max(0))
        report[duration] = {
            f"p{p}": np.percentile(stats, p, axis=0).round(8).tolist() for p in (50, 90, 95, 99)
        }
    return report


def run(source):
    streams, filled, gaps = {}, {}, {}
    with ZipFile(source / "real.zip") as real, ZipFile(source / "models.zip") as models:
        for key in KEYS:
            stream = streams[key] = motion(real, key, origin(mesh(models, key)))
            visible = flags(real, key, visible=True)[:N]
            filled[key] = bridge(stream, visible)
            gaps[key] = gap_stats(stream, filled[key], visible)
    target = np.stack(list(targets(streams).values()))
    endpoint = errors(target, np.stack(list(targets(filled).values())))
    stats = simulate(filled, target)
    p95 = stats[2 * PLAN["bin_frames"]]["p95"]
    scales = np.array([1., 1., 100.])
    limits = np.ceil(np.array(p95[:3])*scales) / scales
    assert list(limits) == [PLAN[k] for k in ("rms_degrees", "window_degrees", "slew_rms")]
    return {
        "hidden_runs": gaps,
        "columns": ["global_rms_deg", "max_window_rms_deg", "increment_rms", "max_single_deg"],
        "bridges_only": dict(zip(PLAN["directions"], endpoint.round(8).tolist(), strict=True)),
        "max_over_pairs_by_correlation_frames": stats,
        "limits": limits.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    print(json.dumps(run(parser.parse_args().source), indent=2))
