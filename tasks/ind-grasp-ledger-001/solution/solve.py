"""From wrist acoustics to stroke times, then from stereo to cell coordinates."""

import json, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from scipy.io import wavfile
from scipy.fft import rfft2, irfft2
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter
from scipy.signal import spectrogram
from scipy.special import softmax

cv2.setNumThreads(1)


def waveform(path):
    fs, w = wavfile.read(path)
    assert fs == 16000 and w.ndim == 1 and w.dtype == np.int32
    return w.astype("f") / (2**31)


def features(w):
    freq, t, energy = spectrogram(
        w, fs=16000, nperseg=640, noverlap=560, scaling="spectrum", window="hann"
    )
    h = (10 * np.log10(energy[:241].T + 1e-14)).astype("f").clip(-120, -35)
    # Distinguish narrow stable tones from short broadband shocks.
    envelope = maximum_filter1d(h, 3, axis=1)
    background = gaussian_filter1d(h, 4, axis=1)
    z = np.column_stack(
        [
            h[:, 1:],
            1.6 * (envelope - background)[:, 1:],
            envelope[:, ::2] - h.mean(1, keepdims=True),
        ]
    )
    return t, z


def classifier(X, y, ridge=0.15):
    # Pooled within-class covariance with shrinkage.
    mu = np.stack([X[y == i].mean(0) for i in range(3)])
    residual = X - mu[y]
    C = residual.T @ residual / len(y)
    W = np.linalg.solve(C + np.eye(len(C)) * np.mean(C.diagonal()) * ridge, mu.T)
    return W, (W.T * mu).sum(1) / 2


def acoustic_fit(w, widths, lag=0.15, ridge=0.15):
    # Medium-duration calibration windows have a slow inward stroke and
    # a faster outward stroke. Learn only from their central portions.
    parts = w.reshape(len(widths), 32000)
    fit = []
    refs = []
    segments = []
    for audio, (start, end) in zip(parts, widths):
        t, z = features(audio)
        segments.append((t, z))
        delta = np.abs(t - 1 - lag)
        duration = abs(end - start) / (100 if start > end else 190)
        keep = (delta < 0.34 * duration) | (delta > 0.60 * duration + 0.065)
        index = np.flatnonzero(keep)[::3]
        lab = np.where(delta < 0.34 * duration, 1 if start > end else 2, 0)
        fit.append(z[index])
        refs.append(lab[index])
    model = classifier(np.vstack(fit).astype("d"), np.concatenate(refs), ridge=ridge)
    # Estimate the effective dead time at the motor ramps on the bench.
    offsets = []
    for (t, z), (start, end) in zip(segments, widths):
        if start < 76 or end >= start:
            continue
        rows = bursts(t, z, model, lag, minimum=0.08)
        for typ, mid, span in rows:
            if typ == 1 and abs(mid - 1) < 0.13:
                offsets.append(80 - end - span * 100)
    return model, float(np.median(offsets))


def bursts(t, z, model, lag=0.15, minimum=0.12):
    W, b = model
    prob = softmax((z @ W - b) * 0.30, axis=1)
    prob = gaussian_filter1d(prob, 2.5, axis=0)
    detected = []
    for channel in (1, 2):
        idx = np.flatnonzero(prob[:, channel] > 0.5)
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 13) + 1):
            if len(run) < round(200 * minimum):
                continue
            a, b = t[run[0]], t[run[-1]]
            detected.append((channel, (a + b) / 2 - lag, b - a + 0.005))
    return sorted(detected, key=lambda row: row[1])


def strokes(wave, model, correction, lag=0.15, minimum=0.12):
    events = bursts(*features(wave), model, lag, minimum)
    strokes = []
    for kind, mid, span in events:
        if kind == 1:
            gap = max(0.0, 80 - 100 * span - correction)
            strokes.append([mid, None, gap])
        elif strokes and strokes[-1][1] is None and mid - strokes[-1][0] > 0.65:
            strokes[-1][1] = mid
    return [q for q in strokes if q[1] is not None]


def video(path):
    cap = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, b = cap.read()
            if not ok:
                break
            yield np.array(np.split(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), 2, axis=1))
    finally:
        cap.release()


def project(P, points):
    raw = points @ P[:, :3].T + P[:, 3]
    return raw[:, :2] / raw[:, 2:] * 0.5 - 0.25


def descriptor(img):
    src = cv2.pyrDown(img.astype("f") / 255.0)
    gx = cv2.Sobel(src, -1, 1, 0) * 0.5
    gy = cv2.Sobel(src, -1, 0, 1) * 0.5
    mag = np.sqrt(gx**2 + gy**2)
    sig = np.sqrt(cv2.GaussianBlur(mag**2, (0, 0), 3) + 0.01)
    dirs = [gx, gy, (gx + gy) * 0.707, (gx - gy) * 0.707]
    out = (
        [gx / sig, gy / sig]
        + [abs(q) / sig for q in dirs]
        + [(src - cv2.GaussianBlur(src, (0, 0), 6)) / sig, mag]
    )
    return np.stack(out).astype("f")


def fit_filter(imgs, points, reg=0.12, sigma=2.8):
    # Fit a multichannel ridge correlation filter in the frequency domain.
    # Targets are small Gaussians at the projected commissioning coordinates.
    y, x = np.mgrid[:180, :240]
    C = 8
    G = np.zeros((180, 121, C, C), np.complex64)
    rhs = np.zeros((180, 121, C), np.complex64)
    for start in range(0, len(imgs), 8):
        sl = slice(start, start + 8)
        pts = points[sl]
        h = np.array([descriptor(img) for img in imgs[sl]])
        X = rfft2(h).transpose(2, 3, 0, 1)
        targets = np.exp(
            -0.5
            * (
                (x[None] - pts[:, 0, None, None]) ** 2
                + (y[None] - pts[:, 1, None, None]) ** 2
            )
            / sigma**2
        ).astype("f")
        Y = rfft2(targets).transpose(1, 2, 0)
        H = X.conj().swapaxes(-1, -2)
        G += H @ X
        rhs += (H @ Y[..., None])[..., 0]
    scale = G.trace(axis1=-1, axis2=-2).real.mean() / C
    kernels = np.linalg.solve(G + np.eye(C, dtype="f") * reg * scale, rhs[..., None])[
        ..., 0
    ]
    centered = np.fft.fftshift(irfft2(kernels.transpose(2, 0, 1)), axes=(1, 2))
    return centered[:, 60:121, 90:151][:, ::-1, ::-1].copy()


def volume(P, step=14):
    axes = [np.arange(a, b, step) for a, b in [(200, 820), (-550, 690), (165, 630)]]
    xyz = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    rays = np.stack([project(p, xyz) for p in P], axis=0)
    keep = ((rays > 0) & (rays < [239, 179])).all((0, 2))
    xy = np.int32(np.rint(rays[:, keep]))
    return xyz[keep], xy[:, :, 0] + 240 * xy[:, :, 1]


def motion(path, kernels, domain):
    v, ii = domain

    def detect(pair):
        score = np.zeros(len(v), np.float32)
        for img, bank, idx in zip(pair, kernels, ii):
            field = sum(
                cv2.filter2D(a, -1, b, borderType=cv2.BORDER_REFLECT101)
                for a, b in zip(descriptor(img), bank)
            )
            score += field.ravel()[idx]
        return v[score.argmax()]

    # Bound the number of outstanding decoded frames.
    stream = video(path)
    raw = []
    from itertools import islice

    with ThreadPoolExecutor(max_workers=3) as pool:
        while batch := list(islice(stream, 32)):
            raw.extend(pool.map(detect, batch))
    raw = np.array(raw)
    med = median_filter(raw, size=(5, 1), mode="nearest")
    corrected = np.where((np.linalg.norm(raw - med, axis=1) > 38)[:, None], med, raw)
    return gaussian_filter1d(corrected.astype(float), 0.9, axis=0)


def summarize(seq, path):
    times = np.arange(len(path)) / 15

    def average(s):
        t = np.linspace(s - 0.125, s + 0.125, 51)
        return [round(float(np.interp(t, times, axis).mean()), 3) for axis in path.T]

    out = []
    for a, b, w in seq:
        peak = path[(times >= a) & (times <= b), 2].max()
        out.append(
            dict(
                close_s=round(float(a), 5),
                open_s=round(float(b), 5),
                gap_mm=round(float(w), 4),
                at_close_mm=average(a),
                at_open_mm=average(b),
                peak_z_mm=round(float(peak), 3),
            )
        )
    return out


def main(root):
    info = json.loads((root / "bench.json").read_text())
    model, offset = acoustic_fit(waveform(root / "bench.wav"), info["pulses"])
    P = np.array(info["projection"])
    coords = np.array(info["frames_mm"])
    frames = np.stack(list(video(root / "bench.mp4")))
    assert len(coords) == len(frames)
    kernels = [fit_filter(frames[:, j], project(p, coords)) for j, p in enumerate(P)]
    domain = volume(P)
    answer = {}
    for name in "ABC":
        seq = strokes(waveform(root / (name + ".wav")), model, offset)
        print(name, len(seq), "complete transfers", flush=True)
        curve = motion(root / (name + ".mp4"), kernels, domain)
        answer[name] = summarize(seq, curve)
    return answer


if __name__ == "__main__":
    result = main(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
