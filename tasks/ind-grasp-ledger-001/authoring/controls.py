"""Reproduce shortcut controls and perturbations from the published files.

By default the whole reference pass is run once. Optional --reg and --step
supply alternative ridge strengths and 3-D grid spacings for sensitivity checks.
"""

import argparse
from copy import deepcopy
from decimal import Decimal
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.signal import find_peaks, spectrogram

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "environment/assets"
sys.path[:0] = [str(ROOT / d) for d in ["solution", "tests"]]
import solve
from evaluate import grade
from jsonio import load


def rating(ans, reference):
    return int(
        grade(
            json.loads(json.dumps(ans, allow_nan=False), parse_float=Decimal), reference
        )
    )


def error_table(ans, reference):
    if any(len(ans[k]) != len(reference[k]) for k in reference):
        return {"counts": [len(ans[x]) for x in "ABC"]}
    report = {}
    for key in reference["A"][0]:
        err = [
            np.linalg.norm(np.array(result[key]) - expected[key])
            for k in "ABC"
            for result, expected in zip(ans[k], reference[k])
        ]
        report[key] = np.round([np.mean(err), np.max(err)], 5).tolist()
    return report


def guess(n, pt, gap):
    return [
        dict(
            close_s=i * 12 + 3,
            open_s=i * 12 + 9,
            gap_mm=gap,
            at_close_mm=pt,
            at_open_mm=pt,
            peak_z_mm=pt[2],
        )
        for i in range(n)
    ]


def prepare_bank(images, uv, side, size):
    patches = np.stack(
        [
            cv2.getRectSubPix(cv2.pyrDown(im), (side, side), tuple(p.astype("f")))
            for im, p in zip(images, uv)
        ]
    )
    patches = patches.reshape(len(patches), -1).astype("f")
    features = (patches - patches.mean(1, keepdims=True)) / (
        patches.std(1, keepdims=True) + 1
    )
    centers, _ = kmeans2(features, size, iter=18, minit="++", seed=324)
    return centers.reshape(size, side, side)


def template_3d(pair, banks, domain):
    xyz, addresses = domain
    score = np.zeros(len(xyz))
    for im, templates, indices in zip(pair, banks, addresses):
        h = templates.shape[1] // 2
        frame = cv2.copyMakeBorder(
            cv2.pyrDown(im).astype("f"), h, h, h, h, cv2.BORDER_REFLECT101
        )
        response = np.maximum.reduce(
            [
                cv2.matchTemplate(frame, patch, cv2.TM_CCOEFF_NORMED)
                for patch in templates
            ]
        )
        score += response.ravel()[indices]
    return xyz[score.argmax()]


def stereo_test(ref, paths, cal, uv, domain):
    # Give both methods the true transition instants. Compare the exact same frames.
    queries = []
    estimates = []
    targets = []
    for key in "ABC":
        ids = {}
        for row in ref[key]:
            for tag in ["close", "open"]:
                k = round(row[tag + "_s"] * 15)
                assert k not in ids
                ids[k] = row["at_" + tag + "_mm"]
        for k, pair in enumerate(solve.video(MEDIA / (key + ".mp4"))):
            if k in ids:
                queries.append(pair)
                estimates.append(paths[key][k])
                targets.append(ids[k])

    def metrics(points):
        e = np.linalg.norm(np.subtract(points, targets), axis=1)
        return dict(
            n=len(e),
            failures_at_55mm=int((e > 55).sum()),
            median_max_mm=np.round(np.percentile(e, [50, 100]), 3).tolist(),
        )

    table = {"fitted_filter_and_temporal": metrics(estimates)}
    for size, side in [(12, 25), (24, 33), (48, 45), (96, 61)]:
        bank = [prepare_bank(cal[:, i], v, side, size) for i, v in enumerate(uv)]
        table[f"{size}_templates_{side}px"] = metrics(
            [template_3d(pair, bank, domain) for pair in queries]
        )
    return table


def energy_peaks(s, offset, gap, channel):
    # Even grant the correct number of cycles. Compare conventional global energy peaks.
    t, w = s
    ids = find_peaks(w, distance=180)[0]
    subs = np.sort(ids[np.argsort(-w[ids])[: 2 * channel]])
    return [(t[a] - offset, t[b] - offset, gap) for a, b in zip(subs[::2], subs[1::2])]


def main(reg, step):
    reference = load(ROOT / "tests/gt.json")
    ref = json.loads((ROOT / "tests/gt.json").read_text())
    meta = json.loads((MEDIA / "bench.json").read_text())
    P = np.array(meta["projection"])
    xyz = np.array(meta["frames_mm"])
    center = np.median(xyz, axis=0).tolist()
    gap = float(np.median(np.min(meta["pulses"], axis=1)))
    mean_n = round(len(meta["pulses"]) / 2 / 4)
    scores = {}
    scores["prompt_only"] = rating(
        {k: guess(1, [0, 0, 0], 40) for k in "ABC"}, reference
    )
    scores["tables_only"] = rating(
        {k: guess(mean_n, center, gap) for k in "ABC"}, reference
    )
    print("fitting cameras", file=sys.stderr, flush=True)
    uv = [solve.project(p, xyz) for p in P]
    film = np.stack(list(solve.video(MEDIA / "bench.mp4")))
    kernels = [solve.fit_filter(film[:, j], v, reg=reg) for j, v in enumerate(uv)]
    domain = solve.volume(P, step)
    paths = {}
    sound = {}
    for k in "ABC":
        paths[k] = solve.motion(MEDIA / (k + ".mp4"), kernels, domain)
        sound[k] = solve.waveform(MEDIA / (k + ".wav"))
        print("tracked", k, file=sys.stderr, flush=True)
    rows = {}
    quiet = {}
    commissioning = solve.waveform(MEDIA / "bench.wav")
    strokes = {}
    sensitivity = []
    for lag, ridge, cut in [
        (0.15, 0.15, 0.12),
        (0.13, 0.15, 0.12),
        (0.17, 0.15, 0.12),
        (0.15, 0.09, 0.12),
        (0.15, 0.22, 0.12),
        (0.15, 0.15, 0.10),
        (0.15, 0.15, 0.14),
    ]:
        W, offset = solve.acoustic_fit(
            commissioning, meta["pulses"], lag=lag, ridge=ridge
        )
        seq = {
            k: solve.strokes(w, W, offset, lag=lag, minimum=cut)
            for k, w in sound.items()
        }
        proposed = {k: solve.summarize(seq[k], paths[k]) for k in "ABC"}
        if not rows:
            rows = proposed
            strokes = seq
        sensitivity.append(
            dict(
                lag_s=lag,
                ridge=ridge,
                min_s=cut,
                ramp_mm=round(offset, 3),
                reward=rating(proposed, reference),
                errors=error_table(proposed, ref),
            )
        )
    audio = deepcopy(rows)
    constant = deepcopy(rows)
    visible = {}
    single = {}
    broadband = {}
    for k in "ABC":
        n = len(ref[k])
        for row in audio[k]:
            row.update(at_close_mm=center, at_open_mm=center, peak_z_mm=center[2])
        for row in constant[k]:
            row["gap_mm"] = gap
        path = paths[k]
        speed = np.linalg.norm(np.gradient(path, axis=0), axis=1)
        stops = find_peaks(-np.convolve(speed, np.ones(9) / 9, "same"), distance=17)[0]
        chosen = np.sort(stops[np.argsort(speed[stops])[: 2 * n]]) / 15.0
        quiet[k] = [(a, b, gap) for a, b in zip(chosen[::2], chosen[1::2])]
        visible[k] = solve.summarize(quiet[k], path)
        f, t, e = spectrogram(sound[k], 16000, nperseg=640, noverlap=560, window="hann")
        for target, amplitude in [(broadband, e.sum(0)), (single, e.max(0))]:
            peak = energy_peaks((t, amplitude), 0.15, gap, n)
            # Even supply the measured aperture to isolate clock errors.
            for i, q in enumerate(peak):
                peak[i] = (*q[:2], ref[k][i]["gap_mm"])
            target[k] = solve.summarize(peak, path)
    scores.update(
        wrist_and_fixed_location=rating(audio, reference),
        vision_stops_known_count=rating(visible, reference),
        fixed_bench_gap=rating(constant, reference),
        energy_peaks_known_count_gap=rating(broadband, reference),
        fft_peaks_known_count_gap=rating(single, reference),
        full=rating(rows, reference),
    )
    print("measuring stereo baselines", file=sys.stderr, flush=True)
    templates = stereo_test(ref, paths, film, uv, domain)
    return dict(
        camera_reg=reg,
        step=step,
        rewards=scores,
        per_field_mean_max=error_table(rows, ref),
        stereo_at_true_time=templates,
        acoustics=sensitivity,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reg", type=float, default=0.12)
    p.add_argument("--step", type=int, default=14)
    opt = p.parse_args()
    print(json.dumps(main(opt.reg, opt.step), indent=2, allow_nan=False))
