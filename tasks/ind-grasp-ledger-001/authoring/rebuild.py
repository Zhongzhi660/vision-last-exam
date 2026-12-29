"""Rebuild using seven original REASSEMBLE HDF5 files, without the answer key."""

import argparse
from contextlib import ExitStack
from hashlib import file_digest, sha256
from pathlib import Path
import json, os
import subprocess
from tempfile import TemporaryDirectory
import wave
import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.signal import firwin, oaconvolve

PLAN = json.loads(Path(__file__).with_name("protocol.json").read_text())
FPS = PLAN["fps"]
SR = 16000
cv2.setNumThreads(1)


def write_json(p, obj):
    p.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read_log(path):
    """Use the first force timestamp as a common origin. Pose origin is the controller point."""
    with h5py.File(path, "r") as h:
        t0 = h["timestamps/measured_force"][0]
        read = lambda k: h[k][()]

        def seconds(k):
            return read("timestamps/" + k) - t0

        gt = seconds("gripper_positions")
        width = read("robot_state/gripper_positions").sum(1) * 1000
        tp = seconds("pose")
        v = read("robot_state/pose")
        unit = Rotation.from_quat(v[:, [4, 5, 6, 3]]).as_matrix()[:, :, 2]
        point = 1000 * v[:, :3] - 240 * unit
        cameras = [seconds(k) for k in ("hama1", "hama2")]
        start = np.ceil(max(0, cameras[0][0], cameras[1][0]) * FPS) / FPS
        grid = np.arange(start, min(s[-1] for s in cameras), 1 / FPS)
        for t in [tp, gt, *cameras]:
            assert np.all(np.diff(t) >= 0) and np.isfinite(t).all()
        return dict(gt=gt, width=width, tp=tp, point=point, cameras=cameras, grid=grid)


def strokes(z):
    t, w = z["gt"], z["width"]
    jumps = np.diff(w)
    ids = np.flatnonzero(abs(jumps) >= 0.5) + 1
    d = jumps[ids - 1]
    cuts = np.flatnonzero((np.diff(t[ids]) > 0.56) | (d[1:] * d[:-1] < 0))
    rows = []
    for g in np.split(ids, cuts + 1):
        if not len(g):
            continue
        a, b = t[g[0]], t[g[-1]]
        u = np.median(w[(t >= a - 0.075) & (t < a)])
        v = np.median(w[(t > b + 0.10) & (t < b + 0.26)])
        if abs(u - v) >= 8:
            rows.append(
                dict(
                    t=float(np.average(t[g], weights=abs(jumps[g - 1]))),
                    before=float(u),
                    after=float(v),
                    first=float(a),
                    last=float(b),
                    updates=len(g),
                )
            )
    return rows


def locate(z, t):
    return np.stack([np.interp(t, z["tp"], v) for v in z["point"].T], axis=-1)


def label(z, m):
    assert len(m) % 2 == 0
    events = []
    for a, b in zip(m[::2], m[1::2]):
        assert a["before"] > 76 and b["after"] > 76
        assert a["after"] < a["before"] and b["after"] > b["before"]
        hold = (z["gt"] > a["last"] + 0.26) & (z["gt"] < b["first"] - 0.15)
        assert hold.sum() > 100
        width = z["width"][hold]
        assert np.ptp(width) < 1
        start, stop = a["t"], b["t"]

        def center(s):
            return (
                locate(z, np.linspace(s - 0.125, s + 0.125, 51))
                .mean(axis=0)
                .round(6)
                .tolist()
            )

        sel = (z["tp"] >= start) & (z["tp"] <= stop)
        events.append(
            dict(
                close_s=round(start - z["grid"][0], 7),
                open_s=round(stop - z["grid"][0], 7),
                gap_mm=round(float(np.median(width)), 6),
                at_close_mm=center(start),
                at_open_mm=center(stop),
                peak_z_mm=round(float(z["point"][sel, 2].max()), 6),
            )
        )
    return events


def calibration(logs):
    # DLT on the original calibration samples. Only the separate commissioning
    # trials were used to indicate approximate 2D collar centers.
    pts = []
    for r in PLAN["manual"]:
        z = logs[r["name"]]
        pts.append(z["point"][np.searchsorted(z["tp"], r["t_s"])])
    X = np.column_stack([pts, np.ones(len(pts))]) / [500, 500, 500, 1]

    def fit(side):
        y = (np.array([d[side] for d in PLAN["manual"]]) - [320, 240]) / 500
        A = np.column_stack([X, np.zeros_like(X), -y[:, :1] * X])
        B = np.column_stack([np.zeros_like(X), X, -y[:, 1:] * X])
        v = np.linalg.svd(np.vstack([A, B]), full_matrices=False)[2][-1].reshape(3, 4)
        P = (
            np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]])
            @ v
            @ np.diag([0.002, 0.002, 0.002, 1])
        )
        # Map 640x480 calibration to exported half-frame pixel centers.
        E = np.array([[0.75, 0, -0.125], [0, 0.75, -0.125], [0, 0, 1]]) @ P
        return (E / E[2, 3]).round(12).tolist()

    return [fit(s) for s in ("left", "right")]


def wrist(f, ffmpeg):
    with h5py.File(f, "r") as h:
        a = h["hand_audio"][:]
        assert a.min() >= 0 and a.max() <= 255
    buf = subprocess.check_output(
        [
            ffmpeg,
            "-loglevel",
            "error",
            "-f",
            "mp3",
            "-i",
            "pipe:0",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "f32le",
            "pipe:1",
        ],
        input=a.astype("uint8").tobytes(),
    )
    # Apply the same acausal linear-phase filter to the complete source of
    # every clip. Suppress the low-frequency spoken cues without selecting
    # or shifting individual motor events. Retain the original time base.
    kernel = firwin(1025, 2400, fs=SR, pass_zero=False, window=("kaiser", 14.0))
    return oaconvolve(np.frombuffer(buf, "<f4").astype(float), kernel, mode="same")


def pcm(path, w):
    assert np.isfinite(w).all() and np.max(abs(w)) < 1
    samples = np.rint(w * (2**23 - 1)).astype("<i4")
    with wave.open(str(path), "wb") as fil:
        fil.setnchannels(1)
        fil.setsampwidth(3)
        fil.setframerate(SR)
        fil.writeframes(samples.view("u1").reshape(-1, 4)[:, :3].tobytes())


def encode(frames, src_wh, channels, path, crf, ffmpeg):
    cmd = [
        ffmpeg,
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-s",
        src_wh,
        "-pix_fmt",
        channels,
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        "scale=960:360:flags=lanczos",
        "-map_metadata",
        "-1",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "medium",
        "-threads",
        "4",
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-y",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for frame in frames:
            enc.stdin.write(frame.tobytes())
        enc.stdin.close()
        if enc.wait():
            raise ValueError(path)


def pairs(f, z):
    with TemporaryDirectory() as temp, ExitStack() as stack:
        streams = []
        with h5py.File(f, "r") as h:
            for tag in ("hama1", "hama2"):
                path = Path(temp) / (tag + ".mp4")
                path.write_bytes(h[tag][()].tobytes())
                cap = cv2.VideoCapture(str(path))
                assert cap.isOpened()
                streams.append(cap)
                stack.callback(cap.release)
        for t in z["grid"]:
            row = []
            for c, k in zip(streams, z["cameras"]):
                j = np.argmin(abs(k - t))
                while int(c.get(cv2.CAP_PROP_POS_FRAMES)) <= j:
                    if not c.grab():
                        raise RuntimeError("missing camera exposure")
                ok, img = c.retrieve()
                assert ok and img.shape == (480, 640, 3)
                row.append(img)
            # Suppress the unrelated laboratory screen at the edge of view 1.
            row[0][:80, 544:640, :] = 32
            yield np.hstack(row)


def build(src, dest, ffmpeg):
    public = dest / "environment/assets"
    logdir = dest / "authoring"
    for d in [public, dest / "tests", logdir]:
        d.mkdir(exist_ok=True, parents=True)
    files = {n: src / (n + ".h5") for n in PLAN["inputs"]}
    for n, path in files.items():
        assert digest(path) == PLAN["inputs"][n], n
    logs = {n: read_log(v) for n, v in files.items()}
    info = dict(projection=calibration(logs), frames_mm=[], pulses=[])
    ledger = {}
    answer = {}
    frames = []
    sound = []
    with TemporaryDirectory() as tmp:
        for n in PLAN["inputs"]:
            z = logs[n]
            m = strokes(z)
            raw = wrist(files[n], ffmpeg)
            name = next((k for k, v in PLAN["tests"].items() if v == n), None)
            ledger[n] = dict(
                packet=name,
                strokes=m,
                first_frame_s=float(z["grid"][0]),
                count=len(z["grid"]),
                max_camera_error_ms=[
                    1000 * max(float(abs(t - clock).min()) for t in z["grid"])
                    for clock in z["cameras"]
                ],
            )
            print(n, name, len(m), flush=True)
            path = public / (name + ".mp4") if name else Path(tmp) / (n + ".mp4")
            encode(pairs(files[n], z), "1280x480", "bgr24", path, 21, ffmpeg)
            if name:
                answer[name] = label(z, m)
                start = round(z["grid"][0] * SR)
                samples = round(len(z["grid"]) * SR / FPS)
                assert start + samples <= len(raw)
                pcm(public / (name + ".wav"), raw[start : start + samples])
            else:
                cap = cv2.VideoCapture(str(path))
                for i, t in enumerate(z["grid"]):
                    if not cap.grab():
                        raise RuntimeError("missing calibration frame")
                    if i % PLAN["cal_step"]:
                        continue
                    ok, frame = cap.retrieve()
                    assert ok
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                    info["frames_mm"].append(locate(z, t).round(5).tolist())
                cap.release()
                for rec in m:
                    k = round(rec["t"] * SR)
                    a = raw[k - SR : k + SR]
                    assert len(a) == 2 * SR
                    info["pulses"].append(
                        [round(rec["before"], 6), round(rec["after"], 6)]
                    )
                    sound.append(a)
    pcm(public / "bench.wav", np.concatenate(sound))
    encode(frames, "960x360", "gray", public / "bench.mp4", 17, ffmpeg)
    write_json(public / "bench.json", info)
    for p in public.iterdir():
        os.utime(p, (1700000000, 1700000000))
    write_json(dest / "tests/gt.json", answer)
    write_json(logdir / "ledger.json", ledger)
    print("public bytes", sum(p.stat().st_size for p in public.iterdir()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    build(args.source, args.dest, args.ffmpeg)
