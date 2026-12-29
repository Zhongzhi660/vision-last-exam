"""Measure exposed red-label boundaries on a cylinder."""

import cv2
import numpy as np
from optics import apply, project, jac, unit


def label_constraints(body, pose, image, radius):
    # Model two concentric rings where red meets the cream label and metal.
    # Their projected normal is the local direction in which color changes.
    r = 32.8
    local_camera = (-pose[:, 3] @ pose[:, :3]) @ body.drawing
    phi = np.arctan2(*local_camera[:2]) + np.deg2rad(np.arange(-70, 71, 5))
    rays = np.stack([np.sin(phi), np.cos(phi), np.zeros_like(phi)], 1)
    rings = np.stack([rays*r + [0, 0, z] for z in (0, 47)]).reshape(-1, 3)
    q = apply(pose, rings @ body.drawing.T)
    screen = project(q).reshape(2, len(phi), 2)
    along = np.gradient(screen, axis=1)
    normals = along[:, :, ::-1] * [1, -1]
    normals /= np.maximum(1.e-3, np.linalg.norm(normals, axis=2, keepdims=True))
    # Point from red toward cream or metal respectively.
    direction = np.sign(((screen[0]-screen[1])*normals[0]).sum(-1))
    normals *= np.stack([direction, -direction])[:, :, None]
    offsets = np.arange(-radius-3, radius+4)
    samples = screen[:, :, None] + offsets[None, None, :, None]*normals[:, :, None]
    b, g, r = cv2.remap(image, samples.reshape(-1, len(offsets), 2).astype(np.float32),
                         None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(float).transpose(2,0,1)
    red = r-g
    intensity = 0.8*g + 0.2*b
    red_confidence = np.clip((red[:, :-6]-40)/40, 0, 1)
    near = np.clip((40 - (g[:, :-6]-b[:, :-6]))/20, 0, 1)
    contrast = red[:, 1:-5]-red[:, 5:-1]
    light = intensity[:, 5:-1]-intensity[:, 1:-5]
    color = np.clip((contrast-10)/38, 0, 1)
    edge = np.maximum(0, light/100)*color
    weight = edge*near*red_confidence
    weight *= np.exp(-0.5*(offsets[3:-3]/(radius*0.68))**2)
    near_peak = abs(offsets[None, 3:-3] - (np.argmax(weight, 1)-radius)[:, None]) <= 1
    peak = weight*near_peak
    d = peak @ offsets[3:-3] / (peak.sum(1) + 1.e-5)
    score = np.minimum(weight.max(1), 1.0)
    medallion = abs(np.angle(np.exp(1j*(phi-0.075)))) < 0.38
    score[:len(phi)][medallion] = 0
    J = (jac(q, pose)*normals.reshape(-1, 2, 1)).sum(1)
    return J, d, score


def tape_constraints(body, pose, image):
    """The thin dark edge of the adhesive strip emerges on the shaded side.

    It runs on the cylindrical surface. Observe that tangent separately from
    the bright opposite tangent. A color-only can mask greatly underestimates
    the width when the cream area is in the shadow of the crossing sleeve.
    """
    center = pose[:, 3]
    height = pose[:, :3] @ body.vertical
    forward = unit(-center)
    left = unit(np.cross(forward, height))
    up = np.cross(left, forward)
    x, y = np.meshgrid(np.arange(19, 51), np.arange(-34, -2))
    points = center + left*x[:, :, None] + up*y[:, :, None]
    uv = project(points.reshape(-1, 3)).reshape(len(y), -1, 2)
    b, g, r = cv2.remap(image, uv.astype(np.float32), None, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).astype(float).transpose(2,0,1)
    dark = np.maximum(0, 78 - (0.114*b + 0.587*g + 0.299*r))
    ink = np.clip((b-r-7)/18, 0, 1)
    w = dark * ink * np.exp(-0.5*((x-34)/9)**2 - 0.5*((y+16)/8)**2)
    if w.sum() < 60:
        return
    point = (uv*w[:, :, None]).sum((0,1)) / w.sum()

    # Find the closest point on the predicted image tangent line.
    flank = center + 33.8*left
    a, b = project(np.array([flank, flank + height]))
    h = np.clip((point-a) @ (b-a) / ((b-a) @ (b-a)), -48, 40)
    q = np.stack([flank, center-32.8*left]) + h*height
    a, b = project(q)
    normal = unit(a-b)
    weight = min(1., w.sum()/250)
    yield jac(q[:1], pose)[0].T @ normal, (point-a) @ normal, 2.2*weight

    # The other side is bright enough for a signed color crossing.
    tangential = normal[::-1] * [1, -1]
    i, j = np.meshgrid(np.arange(-9, 10), np.arange(-6, 7))
    path = b + i[:, :, None]*normal + j[:, :, None]*tangential
    blue, _, red = cv2.remap(image, path.astype(np.float32), None, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE).astype(float).transpose(2, 0, 1)
    color = red - blue
    cross = (color[:, :-1] < -8) & (color[:, 1:] >= -8)
    ok = cross.any(1) & (color[:, :3].mean(1) < -42) & (color[:, -3:].mean(1) > 18)
    if ok.sum() < 4:
        return
    row, col = np.arange(len(ok))[ok], np.argmax(cross, axis=1)[ok]
    frac = (-8 - color[row, col]) / (color[row, col+1]-color[row, col])
    shift = np.median(col-9+frac)
    yield jac(q[1:], pose)[0].T @ normal, shift, 2.2*min(1., ok.sum()/9)


def add(system, i, body, pose, image, frame):
    if 420 <= frame <= 460:
        J, d, score = label_constraints(body, pose, image, 7)
        system.one(i, J, d, score**1.5 * 0.45)
    if 436 <= frame <= 460:
        for j, d, w in tape_constraints(body, pose, image):
            system.one(i, j[None], np.array([d]), w)
