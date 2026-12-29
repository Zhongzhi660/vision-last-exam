"""Unassisted first-view SIFT and adjacent-flow PnP baselines on the public assets."""

import json

import cv2
import numpy as np
from scipy.spatial import cKDTree

from controls import command
from measure import ASSETS, grade

cv2.setNumThreads(1)
cv2.setRNGSeed(20261229)
RIG = json.loads((ASSETS / "mounts.json").read_bytes())
K = np.array(RIG["K"])
FIRST = {k: np.array(v) for k, v in RIG["pose0"].items()}
SCANS = {k: np.loadtxt(ASSETS / f"{k}.csv", delimiter=",", skiprows=1) for k in FIRST}
PAIRS = ["BC", "TB", "BT", "CB", "TC", "CT"]


def samples(cloud, pose, step):
    xyz = cloud @ pose[:, :3].T + pose[:, 3]
    image = xyz @ K.T
    screen = image[:, :2]/image[:, 2:]
    inside = (screen >= 3).all(1) & (screen < [637, 477]).all(1)
    sorted_ids = np.flatnonzero(inside)[np.argsort(xyz[inside, 2])]
    bins = np.floor(screen[sorted_ids]/step).astype(int)
    unique = np.unique(bins[:, 1]*640+bins[:, 0], return_index=True)[1]
    chosen = sorted_ids[unique]
    return cloud[chosen].copy(), screen[chosen].astype(np.float32)


def pnp(vertices, pixels, prior=None):
    if len(pixels) < 6:
        return None
    xyz = np.ascontiguousarray(vertices, dtype=float)
    uv = np.ascontiguousarray(pixels, dtype=float)
    options = {"flags": cv2.SOLVEPNP_EPNP}
    if prior is not None:
        options.update(flags=cv2.SOLVEPNP_ITERATIVE, useExtrinsicGuess=True,
                       rvec=cv2.Rodrigues(prior[:, :3])[0], tvec=prior[:, 3].copy())
    try:
        ok, r, t, ids = cv2.solvePnPRansac(xyz, uv, K, None, iterationsCount=80,
                                            reprojectionError=3, **options)
        if not ok or len(ids) < max(6, 0.45*len(xyz)):
            return None
        i = ids.ravel()
        r, t = cv2.solvePnPRefineLM(xyz[i], uv[i], K, None, r, t)
        candidate = np.column_stack([cv2.Rodrigues(r)[0], t.ravel()])
    except cv2.error:
        return None
    if not np.isfinite(candidate).all() or not 400 < candidate[2, 3] < 1600:
        return None
    if prior is not None:
        shift = np.linalg.norm(candidate[:, 3]-prior[:, 3])
        relative = candidate[:, :3] @ prior[:, :3].T
        angle = np.degrees(np.linalg.norm(cv2.Rodrigues(relative)[0]))
        if shift > 50 or angle > 25:
            return None
    return candidate


def update(a, b, cloud, pose, window):
    points, start = samples(cloud, pose, 6)
    if len(start) < 6:
        return None
    params = dict(winSize=(window, window), maxLevel=3, criteria=(3, 20, 0.02))
    end, ok, err = cv2.calcOpticalFlowPyrLK(a, b, start, None, **params)
    back, check, _ = cv2.calcOpticalFlowPyrLK(b, a, end, None, **params)
    keep = (ok[:, 0] > 0) & (check[:, 0] > 0) & (err[:, 0] < 25)
    keep &= np.linalg.norm(back-start, axis=1) < 1.2
    return pnp(points[keep], end[keep], pose)


def initialize(frame, detector):
    features, descriptors = detector.detectAndCompute(frame, None)
    coords = np.array([p.pt for p in features])
    views = {}
    for k, cloud in SCANS.items():
        vertices, screen = samples(cloud, FIRST[k], 1)
        distance, ids = cKDTree(screen).query(coords)
        in_mask = distance < 1.75
        views[k] = vertices[ids[in_mask]], descriptors[in_mask]
    return views


def run():
    detector = cv2.SIFT_create(contrastThreshold=0.02)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    video = cv2.VideoCapture(str(ASSETS / "handling.mp4"))
    windows, ratios = [11, 17, 27], [0.65, 0.80, 0.95]
    labels = [f"flow_{w}" for w in windows] + [f"sift_{r}" for r in ratios] + ["combined"]
    series = {label: {k: [pose] for k, pose in FIRST.items()} for label in labels}
    count = {label: dict.fromkeys(FIRST, 0) for label in labels}

    def append(label, key, pose):
        values = series[label][key]
        values.append(values[-1] if pose is None else pose)
        count[label][key] += int(pose is not None)

    for i in range(1080):
        ok, frame = video.read()
        assert ok
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if i == 0:
            views = initialize(gray, detector)
            previous = gray
            continue
        features, descriptors = detector.detectAndCompute(gray, None)
        for code, cloud in SCANS.items():
            points, descriptors0 = views[code]
            matches = matcher.knnMatch(descriptors0, descriptors, k=2)
            anchor = None
            for ratio in ratios:
                chosen = [m for m, n in matches if m.distance < ratio*n.distance]
                xyz = points[[m.queryIdx for m in chosen]]
                uv = [features[m.trainIdx].pt for m in chosen]
                result = pnp(xyz, uv)
                append(f"sift_{ratio}", code, result)
                if ratio == 0.8 and len(chosen) >= 12:
                    anchor = result
            for window in windows:
                label = f"flow_{window}"
                estimate = update(previous, gray, cloud, series[label][code][-1], window)
                append(label, code, estimate)
            if anchor is None:
                anchor = update(previous, gray, cloud, series["combined"][code][-1], 17)
            append("combined", code, anchor)
        previous = gray
    assert not video.read()[0]
    video.release()
    result = {"initial_sift_features": {k: len(v[0]) for k, v in views.items()}}
    for label, tracks in series.items():
        arrays = {k: np.stack(path) for k, path in tracks.items()}
        report = grade(command(arrays, PAIRS, 180))
        report["accepted_pose_updates"] = count[label]
        result[label] = report
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
