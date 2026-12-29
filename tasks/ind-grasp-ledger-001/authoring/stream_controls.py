"""Single-modality and encoded packet controls. No video pixels are decoded."""

import json
from pathlib import Path
import subprocess
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.spatial.distance import cdist
from scipy.signal import find_peaks
from controls import MEDIA, ROOT, load, rating, solve


def probe(name):
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name:packet=pts_time,size,flags",
            "-of",
            "json",
            str(MEDIA / name),
        ]
    )
    data = json.loads(raw)
    (stream,) = data["streams"]
    packets = sorted(data["packets"], key=lambda r: float(r["pts_time"]))
    sizes = np.array([int(p["size"]) for p in packets])
    if name.endswith(".wav"):
        assert stream["codec_name"] == "pcm_s24le"
        assert np.all(sizes[:-1] == sizes[0])
        return int(len(sizes)), int(sizes[0]), int(sizes[-1])
    assert stream["codec_name"] == "h264"
    t = np.array([float(p["pts_time"]) for p in packets])
    assert np.allclose(15 * t, np.arange(len(t)), atol=0.001)
    return np.column_stack((np.log(sizes), [int("K" in p["flags"]) for p in packets]))


def record(sequence, positions):
    return {k: solve.summarize(sequence[k], positions[k]) for k in "ABC"}


def features(raw, radius):
    z = [raw]
    for d in range(-radius, radius + 1):
        if d:
            z.append(np.roll(raw[:, 0], d))
    for width in [3, 9, 21]:
        z.append(uniform_filter1d(raw[:, 0], size=width))
    return np.column_stack(z)


def model_paths(raw, coords):
    for radius in (0, 2, 8):
        x = {k: features(a, radius) for k, a in raw.items()}
        scale = np.maximum(x["bench"].std(0), 1.0e-6)
        z = {k: (a - x["bench"].mean(0)) / scale for k, a in x.items()}
        refs = z["bench"]
        for count in (1, 5, 15):
            yield (
                f"nn {radius} {count}",
                {
                    k: coords[np.argsort(cdist(z[k], refs), axis=1)[:, :count]].mean(1)
                    for k in "ABC"
                },
            )
        for ridge in [0.1, 10, 1000]:
            weights = np.linalg.solve(
                refs.T @ refs + ridge * np.eye(refs.shape[1]),
                refs.T @ (coords - coords.mean(0)),
            )
            yield (
                f"ridge {radius} {ridge}",
                {k: coords.mean(0) + z[k] @ weights for k in "ABC"},
            )


def errors(pred, gt):
    names = ["close_s", "open_s", "gap_mm", "at_close_mm", "at_open_mm", "peak_z_mm"]
    limits = [0.22, 0.22, 5, 55, 55, 25]
    result = []
    for field, limit in zip(names, limits):
        passing = 0
        for key in gt:
            if len(pred[key]) != len(gt[key]):
                continue
            for a, b in zip(pred[key], gt[key]):
                if np.linalg.norm(np.subtract(a[field], b[field])) <= limit:
                    passing += 1
        result.append(passing)
    return result


def main():
    meta = json.loads((MEDIA / "bench.json").read_bytes())
    coords = np.array(meta["frames_mm"])
    center = np.median(coords, 0)
    default_gap = float(np.median(np.min(meta["pulses"], axis=1)))
    weights, offset = solve.acoustic_fit(
        solve.waveform(MEDIA / "bench.wav"), meta["pulses"]
    )
    audio = {}
    detected = {}
    for name in "ABC":
        w = solve.waveform(MEDIA / (name + ".wav"))
        events = solve.strokes(w, weights, offset)
        detected[name] = events
        audio[name] = solve.summarize(
            events, np.tile(center, (int(len(w) * 15 / 16000) + 1, 1))
        )
    # From this point onward use only the table and packet metadata as predictors.
    pcm = {name: probe(name + ".wav") for name in ["bench", "A", "B", "C"]}
    movie = {name: probe(name + ".mp4") for name in pcm}
    table = {}
    for k in "ABC":
        # One close and reopen every 15 seconds, using duration only.
        table[k] = [
            (s, s + 6, default_gap) for s in np.arange(3, len(movie[k]) / 15 - 6, 15)
        ]
    paths = dict(model_paths(movie, coords))
    pred = {name: record(table, p) for name, p in paths.items()}
    for count in range(1, 10):
        # Uniform phase on each run. Nine alternative guesses for the cycle count.
        sequence = {}
        for k in "ABC":
            d = len(movie[k]) / 15 / count
            sequence[k] = [
                ((i + 0.25) * d, (i + 0.75) * d, default_gap) for i in range(count)
            ]
        for name, path in paths.items():
            pred[f"count {count} {name}"] = record(sequence, path)
    mixed = {name: record(detected, p) for name, p in paths.items()}
    # Additional controls below get privileged oracle information to isolate
    # the contribution of video packet sizes to the 3D reconstruction.
    truth = load(ROOT / "tests/gt.json")
    ref = json.loads((ROOT / "tests/gt.json").read_bytes())
    ideal = {
        k: [(r["close_s"], r["open_s"], r["gap_mm"]) for r in rows]
        for k, rows in ref.items()
    }
    spatial = {name: record(ideal, p) for name, p in paths.items()}
    timing = {}
    for sigma in [1, 3, 6, 12]:
        for sign in [1, -1]:
            seq = {}
            for k in "ABC":
                y = sign * gaussian_filter1d(movie[k][:, 0], sigma)
                peaks = find_peaks(y, distance=14)[0]
                peaks = np.sort(peaks[np.argsort(-y[peaks])[: 2 * len(ref[k])]])
                seq[k] = [
                    (a / 15, b / 15, default_gap)
                    for a, b in zip(peaks[::2], peaks[1::2])
                ]
            for name, p in paths.items():
                timing[f"{sign} {sigma} {name}"] = record(seq, p)
    print("PCM packet counts, bytes per full packet, final bytes", pcm)
    print("audio only", rating(audio, truth), errors(audio, ref))
    for name, rows in [
        ("packet only", pred),
        ("sound with video packet sizes", mixed),
        ("packet with counts", timing),
        ("packet with times and gap", spatial),
    ]:
        best = max(rows, key=lambda a: sum(errors(rows[a], ref)))
        print(
            name,
            len(rows),
            "passes",
            sum(rating(x, truth) for x in rows.values()),
            "best",
            best,
            errors(rows[best], ref),
            "max per column",
            np.max([errors(row, ref) for row in rows.values()], axis=0).tolist(),
        )


if __name__ == "__main__":
    main()
