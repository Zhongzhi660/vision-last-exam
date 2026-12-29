"""Short-range correspondences and rectified print alignment."""

import cv2
import numpy as np

import optics as cam
from optics import apply, jac, project


def correspond(gray, other, vertices, T, U, max_error=22):
    """Forward-backward Lucas-Kanade with projected motion as initialization."""
    uv = project(apply(T, vertices)).astype(np.float32)
    guess = project(apply(U, vertices)).astype(np.float32)
    if len(uv) == 0:
        return vertices, uv, np.zeros((0,))
    opts = dict(winSize=(15, 15), maxLevel=2, criteria=(3, 15, 0.02), flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    v, ok, err = cv2.calcOpticalFlowPyrLK(gray, other, uv, guess.copy(), **opts)
    u2, back, _ = cv2.calcOpticalFlowPyrLK(other, gray, v, uv.copy(), **opts)
    fb = np.linalg.norm(u2 - uv, axis=1)
    err[ok == 0] = 999
    weight = (ok[:, 0] * back[:, 0]).astype(float) * np.clip(2 - 1.8*fb, 0, 1)
    weight *= np.clip(2 - 2*err[:, 0]/max_error, 0, 1)
    keep = (weight > 0.05) & np.isfinite(v).all(1)
    return vertices[keep], (v - uv)[keep], weight[keep]


def add_flow(system, body, gray, T, pairs, scale, cache):
    for i, j in pairs:
        old, new = T[i], T[j]
        if i not in cache:
            cache[i] = correspond(gray[i], gray[j], body.visible(old), old, new)
        vertices, obs, confidence = cache[i]
        p, q = apply(old, vertices), apply(new, vertices)
        d = obs - (project(q) - project(p))
        weight = confidence * (0.24 / (1 + (np.linalg.norm(d, axis=1) / scale)**2))
        system.two(i, j, -jac(p, old).reshape(-1, 6), jac(q, new).reshape(-1, 6),
                   d.ravel(), weight.repeat(2))


def add_front(system, body, gray, T):
    """Associate comparable views directly to the initial calibration frame."""
    start = body.T0
    vertices = body.visible(start, spacing=4)
    vertices = vertices[apply(start, vertices)[:, 2] < start[2, 3] + 10]
    for i, pose in enumerate(T):
        if np.trace(pose[:, :3].T @ start[:, :3]) < 2.42:
            continue
        v, obs, weights = correspond(gray[0], gray[i], vertices, start, pose, max_error=40)
        q = apply(pose, v)
        d = obs + project(apply(start, v)) - project(q)
        weights *= 0.20 / (1 + (np.linalg.norm(d, axis=1) / 25)**2)
        system.one(i, jac(q, pose).reshape(-1, 6), d.ravel(), weights.repeat(2))


class Print:
    """Rectify visible printed patches onto the front face or cylinder."""

    def __init__(self, body, image):
        self.body = body
        self.x, self.z = {"B": (32, 45), "C": (21, 40), "T": (41, 32)}[body.key]
        offset = -8 if body.key == "B" else 0
        self.center = np.array([self.x + 20, self.z + 20 + offset])
        self.normal = body.drawing[:, 1]
        y, x = np.indices((2*self.z + 40, 2*self.x + 40))
        self.grid = self.local(np.stack([x, y], -1))
        self.template = self.warp(body.T0, image)
        mask = np.zeros_like(self.template)
        mask[20:-20, 20:-20] = 255
        corners = cv2.goodFeaturesToTrack(self.template, 100, 0.004, 5, mask=mask, blockSize=5)
        self.uv = np.empty((0, 2), np.float32) if corners is None else corners.reshape(-1, 2)
        self.points = self.local(self.uv)

    def local(self, uv):
        x = (self.center[0] - uv[..., 0])
        z = self.center[1] - uv[..., 1]
        if self.body.key == "C":
            y = 32.8 * np.cos(x / 32.8)
            x = 32.8 * np.sin(x / 32.8)
        elif self.body.key == "T":
            y = 26 + 0.165*x - 0.024*z
        else:
            y = (25.5 - 0.004*x*x + 0.001*np.minimum(z, 0)**2)
        return np.stack([x, y, z], -1) @ self.body.drawing.T

    def warp(self, T, image):
        coordinates = project(apply(T, self.grid.reshape(-1, 3)))
        coordinates = coordinates.reshape(*self.grid.shape[:2], 2).astype(np.float32)
        return cv2.remap(image, coordinates, None, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    def observe(self, system, i, gray, T, scale):
        normal = T[:, :3] @ self.normal
        if -normal @ cam.unit(T[:, 3]) < 0.37 or len(self.uv) < 3:
            return
        image = self.warp(T, gray)
        opts = dict(winSize=(15, 15), maxLevel=2, criteria=(3, 15, 0.02))
        target, ok, err = cv2.calcOpticalFlowPyrLK(self.template, image, self.uv, None, **opts)
        source, back, _ = cv2.calcOpticalFlowPyrLK(image, self.template, target, None, **opts)
        keep = (ok[:, 0] > 0) & (back[:, 0] > 0) & (err[:, 0] < 36)
        keep &= np.linalg.norm(source - self.uv, axis=1) < 1.4
        if keep.sum() < 3:
            return
        q = apply(T, self.points[keep])
        d = project(apply(T, self.local(target[keep]))) - project(q)
        weight = np.clip((36 - err[keep, 0])/20, 0.1, 1)
        weight /= 1 + (np.linalg.norm(d, axis=1)/scale)**2
        system.one(i, jac(q, T).reshape(-1, 6), d.ravel(), weight.repeat(2)*0.45)
