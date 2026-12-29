"""Independent checks from native mesh coordinates, RGB-D frames and motion capture."""

import argparse
import io
from itertools import groupby, permutations
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

TASK = Path(__file__).resolve().parents[1]
ROOT = TASK / "environment" / "assets"
RULES = json.loads(Path(__file__).with_name("protocol.json").read_bytes())
RIG = json.loads((ROOT / "mounts.json").read_bytes())
K = np.array(RIG["K"])
PREFIX = f'YCBMultiTrack-Real/{RULES["sequence"]}/'
N = RULES["frames"]
NAMES = RULES["objects"]
LAGS = np.arange(-5, 6)
cv2.setNumThreads(1)


def percentiles(array, levels=(0, 50, 95, 100)):
    return np.percentile(array, levels).round(6).tolist()


def streak(values):
    return max((len(list(group)) for k, group in groupby(values) if k), default=0)


def read_image(archive, channel, i):
    data = archive.read(f"{PREFIX}{channel}/{i:06d}.png")
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)


def read_data(real, model):
    poses, origins, clouds, visible = {}, {}, {}, {}
    names = set(real.namelist())
    published = RULES["all_frames"]
    first_offscreen = published
    with real.open(PREFIX + "cam_K.txt") as f:
        np.testing.assert_array_equal(np.loadtxt(f), K)
    for channel in ("rgb", "depth"):
        frames = {f"{PREFIX}{channel}/{i:06d}.png" for i in range(published)}
        assert frames <= names

    report = {}
    for code, name in NAMES.items():
        base = f"{PREFIX}annotated_poses/{name}"
        assert {f"{base}/{i:06d}.txt" for i in range(published)} <= names
        trajectory = []
        for i in range(N):
            with real.open(f"{base}/{i:06d}.txt") as f:
                trajectory.append(np.loadtxt(f))
        T = poses[code] = np.stack(trajectory)
        assert T.shape == (N, 4, 4) and np.isfinite(T).all()
        assert np.all(T[:, 3] == [0, 0, 0, 1])
        R = T[:, :3, :3]
        orth = abs(R @ R.swapaxes(1, 2) - np.eye(3)).max()
        det = abs(np.linalg.det(R) - 1).max()
        assert max(orth, det) < 1e-5
        with model.open(f"YCBMultiTrack-Models/{name}/textured_simple.obj") as f:
            xyz = np.array([line.split()[1:4] for line in f if line.startswith(b"v ")], float)
        clouds[code] = xyz
        origin = origins[code] = np.r_[xyz.min(0) + np.ptp(xyz, axis=0)/2, 1.]
        local = np.loadtxt(ROOT / f"{code}.csv", delimiter=",", skiprows=1)
        scan_error = abs(local - 1000 * (xyz - origin[:3])).max()
        assert scan_error <= 0.00005001
        pose0 = np.asarray(RIG["pose0"][code])
        rebuilt = local @ pose0[:, :3].T + pose0[:, 3]
        original = (xyz @ R[0].T + T[0, :3, 3]) * 1000
        roundtrip = np.linalg.norm(rebuilt - original, axis=1).max()
        assert roundtrip < 0.000087
        here = np.load(io.BytesIO(real.read(
            f"{PREFIX}is_obj_in_image_labels/{name}/is_obj_in_image.npy")), allow_pickle=False)
        mask = np.load(io.BytesIO(real.read(
            f"{PREFIX}is_mask_visible/{name}/is_mask_visible.npy")), allow_pickle=False)
        for labels in (here, mask):
            assert labels.shape == (published,) and np.isin(labels, (0, 1)).all()
        first_offscreen = min(first_offscreen, min(np.flatnonzero(~here.astype(bool)), default=published))
        visible[code] = mask[:N].astype(bool)
        assert here[:N].all()

        centers = (T @ origin)[:, :3]
        step = 1000 * np.linalg.norm(np.diff(centers, axis=0), axis=1)
        turn = np.degrees(Rotation.from_matrix(R[1:] @ R[:-1].swapaxes(1, 2)).magnitude())
        frozen = np.all(np.diff(T, axis=0) == 0, axis=(1, 2))
        report[code] = {
            "vertex_count": len(xyz),
            "max_orthogonality_error": float(orth),
            "max_determinant_error": float(det),
            "max_scan_roundtrip_mm": float(roundtrip),
            "flagged_hidden_count": int(np.sum(~visible[code])),
            "identical_adjacent_matrix_count": int(frozen.sum()),
            "longest_identical_run_transitions": streak(frozen),
            "adjacent_mm_p0_50_95_100": percentiles(step),
            "adjacent_deg_p0_50_95_100": percentiles(turn),
        }
    assert (first_offscreen // RULES["frame_rate"]) * RULES["frame_rate"] == N
    report["first_out_of_image_index"] = int(first_offscreen)
    return poses, origins, clouds, visible, report


def normalized(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def angular(a, b):
    return np.degrees(2 * np.arcsin(np.minimum(1, np.linalg.norm(a-b, axis=-1)/2)))


def check_targets(poses, origins):
    """Map Y's mesh midpoint directly into X's native mesh with a full inverse."""
    gt = json.loads((TASK / "tests" / "gt.json").read_bytes())
    assert set(gt) == {x+y for x, y in permutations(NAMES, 2)}
    result = {}
    for pair, values in gt.items():
        x, y = pair
        to_local = np.linalg.inv(poses[x]) @ poses[y]
        toward = (to_local @ origins[y] - origins[x])[:, :3]
        aims = normalized(toward)
        distances = np.linalg.norm(toward, axis=1) * 1000
        commands = np.add.reduceat(aims, np.arange(0, N, RULES["bin_frames"]), axis=0)
        turns = angular(aims[1:], aims[:-1])
        discrepancy = angular(normalized(commands), np.array(values))
        assert discrepancy.shape == (180,) and discrepancy.max() < 0.001
        result[pair] = {
            "frame_range_mm_p0_50_95_100": percentiles(distances),
            "frame_turn_deg_p0_50_95_100": percentiles(turns),
            "minimum_sum_length": float(np.linalg.norm(commands, axis=1).min()),
            "max_discrepancy_deg": float(discrepancy.max()),
        }
    return result


def timing_sensitivity(poses, origins):
    """Move one or all raw pose streams by one or two frames without realigning."""
    inverse = {key: np.linalg.inv(T) for key, T in poses.items()}
    centers = {key: T @ origins[key] for key, T in poses.items()}
    gt = json.loads((TASK / "tests" / "gt.json").read_bytes())
    original = np.arange(N)
    results = {}
    for selection in [*NAMES, "all"]:
        for lag in [-2, -1, 1, 2]:
            shifted = np.clip(original + lag, 0, N-1)
            series = {key: shifted if selection in (key, "all") else original for key in NAMES}
            rows = []
            for pair, reference in gt.items():
                x, y = pair
                points = centers[y][series[y]]
                transform = inverse[x][series[x]]
                local = (transform @ points[..., None])[..., 0] - origins[x]
                aim = normalized(local[:, :3])
                updates = normalized(aim.reshape(-1, RULES["bin_frames"], 3).mean(1))
                e = angular(updates, np.array(reference))
                increments = np.diff(updates-np.array(reference), axis=0)
                windows = np.lib.stride_tricks.sliding_window_view(e, RULES["sliding_bins"])
                rows.append([
                    np.sqrt(np.mean(e**2)), np.sqrt(np.mean(windows**2, axis=1).max()),
                    np.sqrt(np.mean(np.sum(increments**2, axis=1))),
                ])
            results[f"{selection}_{lag:+d}"] = np.max(rows, axis=0).round(6).tolist()
    return results


def project(vertices, pose):
    points = vertices @ pose[..., :3, :3].swapaxes(-1, -2) + pose[..., None, :3, 3]
    q = points @ K.T
    return q[..., :2]/q[..., 2:], points[..., 2]*1000


def surface(uv, z, depth):
    """Approximate the near surface by nearest projected vertex in a 3x3 area."""
    xy = np.rint(uv).astype(int)
    x0, y0 = np.maximum(xy.min(0)-4, 0)
    x1, y1 = np.minimum(xy.max(0)+5, [640, 480])
    observed = depth[y0:y1, x0:x1]
    x, y = (xy-[x0, y0]).T
    inside = np.flatnonzero((x >= 0) & (x < x1-x0) & (y >= 0) & (y < y1-y0))
    front = np.full(observed.shape, np.inf, np.float32)
    np.minimum.at(front, (y[inside], x[inside]), z[inside])
    front = cv2.erode(front, np.ones((3, 3), np.uint8))
    interior = cv2.erode(np.isfinite(front).astype(np.uint8), np.ones((5, 5), np.uint8))
    supported = (interior > 0) & (observed > 0) & (observed < 10000)
    residual = observed[supported].astype(float) - front[supported]
    row = [
        len(residual),
        np.median(residual) if len(residual) else np.nan,
        np.median(abs(residual)) if len(residual) else np.nan,
        np.mean(abs(residual) <= 25) if len(residual) else np.nan,
        np.mean(residual < -25) if len(residual) else np.nan,
    ]

    # Distribute flow seeds over the predicted foreground. Do not test their
    # independent depth residual or agreement with motion capture to keep them.
    i, j = y[inside], x[inside]
    seeds = inside[(interior[i, j] > 0) & (z[inside] - front[i, j] < 6)]
    boxes = np.floor(uv[seeds]/7).astype(int)
    seeds = seeds[np.unique(boxes[:, 0]+128*boxes[:, 1], return_index=True)[1]]
    return row, seeds, len(xy)-len(inside)


def flow_error(images, vertices, uv, poses):
    a, b = images
    if len(uv) < 8:
        return None
    start = uv.astype(np.float32)
    options = dict(winSize=(15, 15), maxLevel=2, criteria=(3, 18, 0.02))
    end, ok, err = cv2.calcOpticalFlowPyrLK(a, b, start, None, **options)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(b, a, end, None, **options)
    keep = (ok[:, 0] > 0) & (reverse[:, 0] > 0) & (err[:, 0] < 22)
    keep &= np.linalg.norm(start-back, axis=1) < 1
    observed = (end-start)[keep]
    if len(observed) < 8 or np.median(np.linalg.norm(observed, axis=1)) < 1:
        return None
    pixels, _ = project(vertices[keep], poses)
    discrepancy = np.linalg.norm(np.diff(pixels, axis=0) - observed[None], axis=2)
    return np.median(discrepancy, axis=1)


def plane_error(depth, color):
    v, u = np.indices(depth.shape)
    blue = color[:, :, 0].astype(int) - color[:, :, 2] > 80
    keep = blue & (v > 165) & (depth > 450) & (depth < 2000)
    rays = np.stack((u[keep], v[keep], np.ones(keep.sum())), axis=1) @ np.linalg.inv(K).T
    residual = depth[keep]*(rays @ RIG["table"]["normal"]) - RIG["table"]["offset_mm"]
    return percentiles(residual, (10, 50, 90))


def depth_report(rows, selection=None):
    # A run is consecutive on the original timeline even for a subset report.
    if selection is None:
        selection = np.ones(len(rows), bool)
    longest = streak(selection & (rows[:, 4] > .5))
    rows = rows[selection]
    present = rows[:, 0] > 0
    kept = rows[present]
    return {
        "total_frames": len(rows),
        "supported_frames": int(present.sum()),
        "supported_pixels_per_frame_p0_50_95_100": percentiles(rows[:, 0]),
        "median_frame_signed_mm": float(np.median(kept[:, 1])),
        "frame_median_absolute_mm_p0_50_95_100": percentiles(kept[:, 2]),
        "median_fraction_within_25_mm": float(np.median(kept[:, 3])),
        "majority_nearer_than_prediction_by_over_25_mm": int(np.sum(kept[:, 4] > .5)),
        "longest_majority_nearer_run": longest,
    }


def image_checks(real, poses, clouds, visible):
    capture = cv2.VideoCapture(str(ROOT / "handling.mp4"))
    assert capture.get(cv2.CAP_PROP_FPS) == RULES["frame_rate"]
    residuals, shifts = ({k: [] for k in NAMES} for _ in range(2))
    outside = dict.fromkeys(NAMES, 0)
    report = {}
    plane, error, prior = {}, [], {}
    for frame in range(N):
        ok, decoded = capture.read()
        assert ok and decoded.shape == (480, 640, 3)
        original = read_image(real, "rgb", frame)
        depth = read_image(real, "depth", frame)
        assert depth.dtype == np.uint16 and depth.shape == (480, 640)
        if frame in [0, N-1]:
            plane[frame] = plane_error(depth, original)
        error.append(np.sqrt(np.mean((decoded.astype(np.float32)-original)**2)))
        gray = cv2.cvtColor(decoded, cv2.COLOR_BGR2GRAY)
        for key in NAMES:
            vertices = clouds[key]
            uv, z = project(vertices, poses[key][frame])
            row, seeds, off = surface(uv, z, depth)
            outside[key] += bool(off)
            residuals[key].append(row)
            if frame > -LAGS[0] and frame + LAGS[-1] < N:
                subset, xy = prior[key]
                path = poses[key][frame+LAGS[0]-1:frame+LAGS[-1]+1]
                loss = flow_error((previous, gray), vertices[subset], xy, path)
                if loss is not None:
                    shifts[key].append(loss)
            prior[key] = seeds, uv[seeds]
        previous = gray
    assert not capture.read()[0]
    capture.release()
    report["rgb_rms_8bit_per_frame_p0_50_95_100"] = percentiles(error)
    report["blue_plane_residual_mm_first_last_p10_50_90"] = plane
    report["lag_convention_pose_index_minus_frame"] = LAGS.tolist()
    for key in NAMES:
        rows = np.array(residuals[key])
        report[key] = {
            "frames_with_any_projected_vertex_outside": outside[key],
            "depth_all": depth_report(rows),
            "depth_visible": depth_report(rows, visible[key]),
            "depth_flagged_hidden": depth_report(rows, ~visible[key]),
            "dynamic_flow_transitions": len(shifts[key]),
            "median_lag_error_px": np.median(shifts[key], axis=0).round(5).tolist(),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    source = parser.parse_args().source
    with ZipFile(source / "real.zip") as raw, ZipFile(source / "models.zip") as models:
        poses, origins, clouds, visible, record = read_data(raw, models)
        result = {
            "source": record,
            "targets": check_targets(poses, origins),
            "shift_maximum_over_pairs_global_window_increment": timing_sensitivity(poses, origins),
            "images": image_checks(raw, poses, clouds, visible),
        }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
