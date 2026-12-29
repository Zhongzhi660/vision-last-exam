"""Independently reconstruct every measured field from the seven controller logs.

Run with the directory containing the original .h5 files as the only argument.
Neither the reference solver nor the task generation functions are imported.
"""

import hashlib
import json
from pathlib import Path
import sys
import wave

import cv2
import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "environment/assets"


def data(path):
    return json.loads(path.read_text())


def position(pose):
    # Rotate local e_z using the vector form of quaternion multiplication.
    q = pose[:, 3:].astype(float)
    q /= np.linalg.norm(q, axis=1)[:, None]
    u = q[:, 1:]
    axis = np.array([0.0, 0.0, 1.0])
    rotated = axis + 2 * np.cross(u, np.cross(u, axis) + q[:, :1] * axis)
    assert np.max(np.abs(np.linalg.norm(rotated, axis=1) - 1)) < 1e-9
    return pose[:, :3] * 1000 - 240 * rotated


def sample(t, p, s):
    j = np.searchsorted(t, s, side="right")
    assert ((j > 0) & (j < len(t))).all()
    alpha = (s - t[j - 1]) / (t[j] - t[j - 1])
    return p[j - 1] * (1 - alpha[:, None]) + p[j] * alpha[:, None]


def operations(t, w):
    blocks = []
    for i in range(1, len(t)):
        if abs(w[i] - w[i - 1]) < 0.5:
            continue
        if blocks:
            j = blocks[-1][-1]
            if t[i] - t[j] <= 0.56 and (w[i] > w[i - 1]) == (w[j] > w[j - 1]):
                blocks[-1].append(i)
                continue
        blocks.append([i])
    for block in blocks:
        first, last = t[block[0]], t[block[-1]]
        lo, hi = np.searchsorted(t, [first - 0.075, first])
        v0 = np.median(w[lo:hi])
        lo = np.searchsorted(t, last + 0.1, side="right")
        hi = np.searchsorted(t, last + 0.26)
        v1 = np.median(w[lo:hi])
        if abs(v1 - v0) < 8:
            continue
        mass = [abs(w[i] - w[i - 1]) for i in block]
        mid = sum(t[i] * m for i, m in zip(block, mass)) / sum(mass)
        yield first, last, mid, v0, v1


def media(tag, num_frames, n_audio):
    v = cv2.VideoCapture(str(ASSETS / (tag + ".mp4")))
    assert v.isOpened() and v.get(cv2.CAP_PROP_FPS) == 15
    n = 0
    while True:
        ok, bgr = v.read()
        if not ok:
            break
        assert bgr.shape == (360, 960, 3)
        n += 1
    v.release()
    assert n == num_frames
    with wave.open(str(ASSETS / (tag + ".wav"))) as a:
        assert (
            a.getframerate(),
            a.getsampwidth(),
            a.getnchannels(),
            a.getnframes(),
        ) == (16000, 3, 1, n_audio)


def main(raw):
    plan = data(HERE / "protocol.json")
    truth = data(HERE.parent / "tests/gt.json")
    bench = data(ASSETS / "bench.json")
    names = {v: k for k, v in plan["tests"].items()}
    assert set(names).isdisjoint(plan["calibration"])
    assert set(plan["inputs"]) == set(names).union(plan["calibration"])
    assert set(names.values()) == truth.keys()
    ledger = data(HERE / "ledger.json")
    coord = []
    pulses = []
    calibration = []
    errors = []
    spans = []
    nearest = []
    spacing = []
    pose_gap = []
    stereo_gap = []
    sizes = {}
    for n, sha in plan["inputs"].items():
        path = raw / (n + ".h5")
        with path.open("rb") as fp:
            assert hashlib.file_digest(fp, "sha256").hexdigest() == sha
        with h5py.File(path, "r") as h:
            clocks = h["timestamps"]
            origin = clocks["measured_force"][0]
            cameras = [clocks[k][:] - origin for k in ("hama1", "hama2")]
            start = int(np.ceil(15 * max(c[0] for c in cameras)))
            stop = int(np.ceil(15 * min(c[-1] for c in cameras)))
            times = np.arange(start, stop) / 15
            assert len(times) == ledger[n]["count"]
            snaps = []
            for c in cameras:
                i = np.searchsorted(c, times)
                selection = np.where(times - c[i - 1] <= c[i] - times, i - 1, i)
                assert (np.diff(selection) > 0).all()
                snaps.append(c[selection])
                nearest.append(float(np.abs(c[selection] - times).max()))
            stereo_gap.append(float(np.abs(snaps[1] - snaps[0]).max()))
            grip = h["robot_state/gripper_positions"][:]
            w = (grip[:, 0] + grip[:, 1]) * 1000
            t = clocks["gripper_positions"][:] - origin
            r = clocks["pose"][:] - origin
            p = position(h["robot_state/pose"][:])
            pose_gap.append(float(np.diff(r).max()))
            strokes = list(operations(t, w))
            assert len(strokes) == len(ledger[n]["strokes"])
            if n not in names:
                coord.extend(sample(r, p, times[:: plan["cal_step"]]))
                pulses.extend((v0, v1) for _, _, _, v0, v1 in strokes)
                for click in plan["manual"]:
                    if click["name"] != n:
                        continue
                    target = np.r_[p[np.searchsorted(r, click["t_s"])], 1]
                    for side, H in zip(("left", "right"), bench["projection"]):
                        ray = H @ target
                        marked = (np.asarray(click[side]) + 0.5) * 0.75 - 0.5
                        calibration.append(
                            float(np.linalg.norm(ray[:2] / ray[2] - marked))
                        )
                continue
            key = names[n]
            media(key, len(times), round(len(times) * 16000 / 15))
            assert len(strokes) == 2 * len(truth[key])
            sizes[key] = [len(times), len(truth[key])]
            spacing.extend(np.diff([s[2] for s in strokes]))
            for row, c, o in zip(truth[key], strokes[::2], strokes[1::2], strict=True):
                assert c[3] > 76 and o[4] > 76 and c[3] > c[4] and o[3] < o[4]
                values = w[
                    np.searchsorted(t, c[1] + 0.26, side="right") : np.searchsorted(
                        t, o[0] - 0.15
                    )
                ]
                spans.append(float(values.max() - values.min()))
                assert len(values) > 100
                peak = max(
                    p[
                        np.searchsorted(r, c[2]) : np.searchsorted(
                            r, o[2], side="right"
                        ),
                        2,
                    ]
                )
                err = [
                    abs((s[2] - times[0]) - row[k + "_s"])
                    for k, s in zip(["close", "open"], (c, o))
                ]
                err.extend(
                    [
                        abs(np.median(values) - row["gap_mm"]),
                        abs(peak - row["peak_z_mm"]),
                    ]
                )
                for k, s in zip(["close", "open"], (c, o)):
                    z = sample(r, p, s[2] + np.arange(-25, 26) * 0.005).sum(axis=0) / 51
                    err.extend(abs(z - row["at_" + k + "_mm"]))
                errors.append(err)
    media("bench", len(coord), len(pulses) * 32000)
    assert np.max(abs(np.array(coord) - bench["frames_mm"])) < 5.01e-6
    assert np.max(abs(np.array(pulses) - bench["pulses"])) < 5.01e-7
    errors = np.array(errors)
    assert errors[:, :2].max() < 5.01e-8 and errors[:, 2:].max() < 5.01e-7
    return dict(
        recordings=sizes,
        filmstrip=len(coord),
        microphone_clips=len(pulses),
        verified_scalars=int(errors.size),
        max_clock_difference_s=errors[:, :2].max(),
        max_linear_difference_mm=errors[:, 2:].max(),
        max_plateau_range_mm=max(spans),
        shortest_time_between_strokes_s=min(spacing),
        max_pose_sample_interval_ms=max(pose_gap) * 1000,
        max_camera_grid_error_ms=max(nearest) * 1000,
        max_intercamera_difference_ms=max(stereo_gap) * 1000,
        fit_points_per_view=len(calibration) // 2,
        calibration_fit_pixels_median_max=np.percentile(
            calibration, [50, 100]
        ).tolist(),
    )


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=2))
