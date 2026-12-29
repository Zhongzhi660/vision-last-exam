"""Projection and silhouette constraints in the supplied camera coordinates."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import ConvexHull


def calibrate(assets):
    global folder, rig, K, fx, fy, cx, cy, down
    folder = Path(assets)
    rig = json.loads((folder / "mounts.json").read_bytes())
    K = np.array(rig["K"])
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    down = np.array(rig["table"]["normal"])
    down /= np.linalg.norm(down)


def apply(T, points):
    return points @ T[:3, :3].T + T[:3, 3]


def project(points):
    return points[:, :2] * [fx, fy] / points[:, 2:] + [cx, cy]


def rot(vector):
    return cv2.Rodrigues(vector.astype(float))[0]


def step(T, change):
    result = T.copy()
    result[:3, 3] += change[3:]
    result[:3, :3] = rot(change[:3]) @ T[:3, :3]
    return result


def delta(A, B):
    vector = cv2.Rodrigues(B[:3, :3] @ A[:3, :3].T)[0].reshape(3)
    return np.r_[vector, B[:3, 3] - A[:3, 3]]


def jac(points, T):
    """Pixel derivatives for rotation about the body origin and translation."""
    z = points[:, 2]
    x, y, zr = (points - T[:3, 3]).T
    u, v = (points[:, :2] / z[:, None]).T
    zero = np.zeros_like(z)
    one = zero + 1
    J = np.array([
        [-u*y, zr+u*x, -y, one, zero, -u],
        [-zr-v*y, x*v, x, zero, one, -v],
    ]).transpose(2, 0, 1)
    return J * np.array([fx, fy])[None, :, None] / z[:, None, None]


def contour(vertices, T, spacing=4):
    """Sample the apparent outline and its outward normal every few pixels."""
    points = apply(T, vertices)
    uv = project(points)
    hull = cv2.convexHull(uv.astype(np.float32), returnPoints=False).ravel()
    corners = points[hull]
    edges = np.roll(uv[hull], -1, axis=0) - uv[hull]
    lengths = np.maximum(np.linalg.norm(edges, axis=1), 1e-5)
    end = lengths.cumsum()
    position = np.arange(spacing / 2, end[-1], spacing)
    side = np.searchsorted(end, position)
    r = (end[side] - position) / lengths[side]
    a, b = corners[side], corners[(side + 1) % len(corners)]
    q = a * r[:, None] + b * (1 - r[:, None])
    normals = edges[side, ::-1] * [1, -1] / lengths[side, None]
    return q, normals


def thin(points, cell=3):
    index = np.unique(np.round(points / cell).astype(int), axis=0, return_index=True)[1]
    return points[np.sort(index)]


def valid(uv, margin=8):
    return (uv.min(1) > margin) & (uv[:, 0] < 640 - margin) & (uv[:, 1] < 480 - margin)


def unit(x):
    return x / np.linalg.norm(x)


class Package:
    def __init__(self, key):
        self.key = key
        self.T0 = np.array(rig["pose0"][key])
        # The mesh axes are not label-aligned. Define a drawing frame from
        # gravity and the first viewing direction, with x pointing left.
        r, t = self.T0[:, :3], self.T0[:, 3]
        z = -r.T @ down
        y = -r.T @ t
        y = unit(y - (y @ z) * z)
        self.drawing = np.column_stack([np.cross(y, z), y, z])
        self.vertical = z

        mesh = np.loadtxt(folder / (key + ".csv"), delimiter=",", skiprows=1)
        cloud = mesh @ self.drawing
        # Approximate silhouettes only. Calibrate widths at frame zero.
        if key == "C":
            phi = np.arange(64) * (np.pi / 32)

            def circle(radius, height):
                return np.column_stack([radius*np.cos(phi), radius*np.sin(phi), phi*0 + height])

            cloud = np.vstack([circle(32.8, h) for h in np.arange(-50, 51, 4)] +
                              [circle(u, h) for u in range(2, 33, 4) for h in (-50, 50)])
            parts = [(np.vstack([circle(32.8, -50), circle(32.8, 50)]), -60, 60)]
        elif key == "B":
            cloud *= [0.975, 0.98, 0.99]
            h = cloud[:, 2]
            parts = [
                (cloud[h < -10], -99, -20),
                (cloud[(h > -30) & (h < 72)], -20, 63),
                (cloud[h > 54], 63, 99),
            ]
        else:
            cloud *= [0.978, 0.98, 0.98]
            parts = [(cloud, -60, 60)]
        self.surface = thin(cloud, 3) @ self.drawing.T
        self.parts = []
        for points, a, b in parts:
            hull = thin(points, 2)
            self.parts.append((hull[ConvexHull(hull).vertices] @ self.drawing.T, a, b))
        self.lid = mesh[mesh[:, 2] > 38] if key == "T" else None

    def visible(self, T, spacing=6):
        p = apply(T, self.surface)
        uv = project(p)
        bins = np.floor(uv / spacing).astype(int)
        cells = bins[:, 1] * 200 + bins[:, 0]
        keep = np.flatnonzero(valid(uv))
        keep = keep[np.argsort(p[keep, 2])]
        keep = keep[np.unique(cells[keep], return_index=True)[1]]
        return self.surface[keep]

    def shell(self, T):
        points, normals = [], []
        for cloud, a, b in self.parts:
            p, n = contour(cloud, T, 4)
            h = (p - T[:, 3]) @ (T[:, :3] @ self.vertical)
            keep = (h > a) & (h <= b)
            points.append(p[keep])
            normals.append(n[keep])
        return np.vstack(points), np.vstack(normals)

    def outline(self, T, image, radius):
        """Normal displacement at transitions to the bench or from yellow."""
        points, normals = self.shell(T)
        uv = project(points)
        offsets = np.arange(-radius - 1, radius + 2)
        paths = uv[:, None] + offsets[None, :, None] * normals[:, None]
        pixels = cv2.remap(image, paths.astype(np.float32), None, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE).astype(float)
        b, g, r = pixels.transpose(2, 0, 1)
        chroma = r - b
        above_blue = np.clip((-chroma[:, 2:] - 15) / 45, 0, 1)
        score = (chroma[:, :-2] - chroma[:, 2:]) * above_blue
        if self.key == "B":
            yellow = g - b
            edge = yellow[:, :-2] - yellow[:, 2:]
            inside = np.clip((yellow[:, :-2] - 55) / 55, 0, 1)
            score = np.maximum(score, 1.3 * edge * inside)
        falloff = np.exp(-0.5 * (offsets[1:-1] / (radius * 0.55))**2)
        score = falloff * np.maximum(0, score - 13)
        peak = score.argmax(1)
        within = abs(np.arange(2 * radius + 1)[None] - peak[:, None]) <= 1
        w = score * within
        shift = w @ offsets[1:-1] / (w.sum(1) + 1e-5)
        confidence = np.clip(score.max(1) / 95, 0, 1) * valid(uv)
        derivative = (jac(points, T) * normals[:, :, None]).sum(1)
        return derivative, shift, confidence

    def gold(self, T, image):
        """Color edge around the lid of the rectangular tin."""
        if self.key != "T" or unit(-T[:, 3]) @ T[:, 2] < 0.1:
            return np.empty((0, 6)), np.empty(0), np.empty(0)
        points, normals = contour(self.lid, T, 3)
        uv = project(points)
        offsets = np.arange(-10, 11)
        paths = uv[:, None] + offsets[None, :, None]*normals[:, None]
        b, g, r = cv2.remap(image, paths.astype(np.float32), None, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE).astype(float).transpose(2, 0, 1)
        color = np.clip(g - b, 0, 100) * np.clip((g - 50)/85, 0, 1)
        change = color[:, :-2] - color[:, 2:]
        score = np.maximum(0, change - 15) * np.exp(-0.5*(offsets[1:-1]/5.5)**2)
        peak = score.argmax(1)
        within = abs(np.arange(19)[None] - peak[:, None]) <= 1
        w = score*within
        shift = w @ offsets[1:-1] / (w.sum(1)+1e-5)
        confidence = np.clip(score.max(1)/55, 0, 1) * valid(uv)
        derivative = (jac(points, T)*normals[:, :, None]).sum(1)
        return derivative, shift, confidence
