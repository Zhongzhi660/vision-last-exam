"""Rebuild the recording, public calibration and hidden pointing trajectories."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

import cv2
import numpy as np

import fetch


PLAN = json.loads(Path(__file__).with_name("protocol.json").read_bytes())
ROOT = "YCBMultiTrack-Real/" + PLAN["sequence"] + "/"
N = PLAN["frames"]
KEYS = PLAN["objects"]


def matrix(data, size):
    result = np.fromstring(data, sep=" ").reshape(size, size)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite calibration or pose")
    return result


def image(archive, channel, index):
    data = archive.read(ROOT + f"{channel}/{index:06d}.png")
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if channel == "rgb":
        assert frame.shape == (480, 640, 3) and frame.dtype == np.uint8
    else:
        assert frame.shape == (480, 640) and frame.dtype == np.uint16
    return frame


def flags(archive, key, visible=False):
    folder, name = ("is_mask_visible", "is_mask_visible") if visible else (
        "is_obj_in_image_labels", "is_obj_in_image"
    )
    data = archive.read(ROOT + f"{folder}/{KEYS[key]}/{name}.npy")
    result = np.load(io.BytesIO(data), allow_pickle=False).ravel()
    assert len(result) == PLAN["all_frames"] and np.isin(result, [0, 1]).all()
    return result.astype(bool)


def frame_count(archive):
    present = np.logical_and.reduce([flags(archive, key) for key in KEYS])
    n = int(np.flatnonzero(~present)[0])
    fps = PLAN["frame_rate"]
    return n // fps * fps


def mesh(models, key):
    data = models.read(f"YCBMultiTrack-Models/{KEYS[key]}/textured_simple.obj")
    rows = (line.split()[1:4] for line in data.splitlines() if line.startswith(b"v "))
    return np.array(list(rows), float) * 1000


def origin(vertices):
    return (vertices.min(0) + vertices.max(0)) / 2


def motion(archive, key, center):
    folder = ROOT + "annotated_poses/" + KEYS[key] + "/"
    poses = np.stack([matrix(archive.read(folder + f"{i:06d}.txt"), 4) for i in range(N)])
    assert np.all(poses[:, 3] == [0, 0, 0, 1])
    rotation = poses[:, :3, :3]
    assert np.max(np.abs(np.linalg.det(rotation) - 1)) < 1e-5
    assert np.max(np.abs(rotation.transpose(0, 2, 1) @ rotation - np.eye(3))) < 1e-5
    poses[:, :3, 3] = poses[:, :3, 3] * 1000 + rotation @ center
    return poses


def table(archive, intrinsics):
    """Estimate a support plane from the blue tabletop in the initial depth frame."""
    blue, _, red = image(archive, "rgb", 0).astype(float).transpose(2, 0, 1)
    z = image(archive, "depth", 0)
    row, col = np.indices(z.shape)
    rays = np.stack([col, row, np.ones_like(row)], -1) @ np.linalg.inv(intrinsics.T)
    points = (rays * z[:, :, None])[(blue - red > 80) & (z > 450) & (z < 2000) & (row > 165)]
    normal = np.array([0, 0.95, 0.3])
    for band in (35, 20, 10, 8, 6):
        offset = np.median(points @ normal)
        kept = points[np.abs(points @ normal - offset) < band]
        normal = np.linalg.eigh(np.cov(kept.T))[1][:, 0]
        if normal[1] < 0:
            normal *= -1
    return {"normal": normal.round(6).tolist(), "offset_mm": round(float(np.median(kept @ normal)), 2)}


def unit(vector):
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    if np.any(norm < 1e-6):
        raise ValueError("Undefined direction")
    return vector / norm


def bearings(tracks, directed):
    head, peer = (tracks[c] for c in directed)
    toward = peer[:, :3, 3] - head[:, :3, 3]
    local = np.einsum("nji,nj->ni", head[:, :3, :3], toward)
    return unit(local)


def targets(tracks):
    n = PLAN["bin_frames"]
    result = {}
    for pair in PLAN["directions"]:
        directions = bearings(tracks, pair)
        result[pair] = unit(directions.reshape(-1, n, 3).sum(1)).tolist()
    return result


def encode(real, ffmpeg, destination):
    args = [
        str(ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "warning", "-y",
        "-f", "rawvideo", "-s", "640x480", "-framerate", "30", "-pix_fmt", "bgr24",
        "-i", "-", "-map", "0:v", "-map_metadata", "-1", "-an", "-sn", "-dn",
        "-vcodec", "libx264", "-threads", "4", "-pix_fmt", "yuv420p", "-crf", "16",
        "-preset", "slow", "-x264-params", "threads=4:lookahead_threads=1",
        "-bsf:v", "filter_units=remove_types=6", "-fflags", "+bitexact",
        "-flags:v", "+bitexact", "-movflags", "+faststart", str(destination),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as process:
        for t in range(N):
            process.stdin.write(image(real, "rgb", t))
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("Video encoding failed")


def dump(path, value, compact=False):
    data = json.dumps(value, allow_nan=False, indent=None if compact else 2)
    path.write_text(data + "\n", encoding="ascii")


def rebuild(source, destination, ffmpeg):
    for archive in fetch.ARCHIVES:
        fetch.check(source / archive)
    assets = destination / "environment" / "assets"
    tests = destination / "tests"
    assets.mkdir(parents=True, exist_ok=False)
    tests.mkdir(parents=True, exist_ok=True)
    with ZipFile(source / "real.zip") as real, ZipFile(source / "models.zip") as models:
        assert frame_count(real) == N
        intrinsics = matrix(real.read(ROOT + "cam_K.txt"), 3)
        rig = {"K": intrinsics.tolist(), "table": table(real, intrinsics), "pose0": {}}
        tracks = {}
        for key in KEYS:
            cloud = mesh(models, key)
            center = origin(cloud)
            tracks[key] = motion(real, key, center)
            rig["pose0"][key] = tracks[key][0, :3].tolist()
            np.savetxt(assets / (key + ".csv"), cloud - center, delimiter=",",
                       fmt="%.4f", header="x,y,z", comments="")
        dump(assets / "mounts.json", rig)
        dump(tests / "gt.json", targets(tracks), compact=True)
        encode(real, ffmpeg, assets / "handling.mp4")
    paths = sorted(assets.iterdir()) + [tests / "gt.json"]
    for path in paths:
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path.relative_to(destination))
    assert sum(p.stat().st_size for p in assets.iterdir()) < 30 << 20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    rebuild(args.source, args.destination, args.ffmpeg)


if __name__ == "__main__":
    main()
