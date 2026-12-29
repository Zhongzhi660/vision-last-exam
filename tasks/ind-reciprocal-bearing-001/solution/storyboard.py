"""Rough initialization from visual inspection of the public recording."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

import optics as cam


# Screen centers live on a 16 px grid. Roll is clockwise from image up.
# Tilt is elevation of the cap toward the camera. Spin turns the front label
# toward image right before the roll. Each is a rough visual category.
# The sleeve crossing has different views before and after the top points
# toward the lens, so roll and spin can both wrap in this representation.
SKETCH = {
    "T": [
        (92, 27, 20, 0, 20, 0),
        (110, 30, 17, 0, 20, 0),
        (124, 30, 12, -45, 45, 0),
        (136, 28, 11, -60, 45, 0),
        (148, 28, 13, -75, 45, 0),
        (160, 27, 13, -75, 45, 0),
        (172, 26, 13, -60, 30, 0),
        (184, 25, 14, -75, 15, 0),
        (196, 23, 17, -90, 15, 0),
        (208, 22, 18, -90, 15, 0),
        (232, 22, 18, -90, 15, 0),
        (248, 22, 18, -75, 15, 0),
        (300, 22, 18, -75, 15, 0),
        (312, 23, 18, -45, 15, 0),
        (324, 24, 19, -15, 20, 0),
        (340, 24, 19, 0, 20, 0),
        (1052, 24, 19, 0, 20, 0),
        (1064, 23, 16, 15, 20, 0),
        (1079, 26, 11, 15, 20, 0),
    ],
    "B": [
        (92, 22, 18, 0, 20, 0),
        (110, 23, 16, 0, 15, 0),
        (124, 23, 14, -30, 15, 0),
        (136, 23, 14, -45, 15, 0),
        (148, 23, 16, -60, 15, 0),
        (160, 22, 17, -60, 15, 0),
        (172, 22, 18, -30, 15, 0),
        (184, 23, 20, 0, 15, 0),
        (196, 25, 21, 0, 20, 0),
        (208, 28, 21, 0, 20, 0),
        (220, 30, 21, 0, 20, 0),
        (416, 30, 21, 0, 20, 0),
        (430, 29, 20, 0, 15, 0),
        (440, 28, 18, 15, 0, -45),
        (450, 26, 15, 30, 0, -60),
        (460, 24, 13, 45, 0, -90),
        (478, 20, 10, 60, -15, -135),
        (486, 17, 10, 60, -15, -150),
        (498, 15, 12, 60, -15, -150),
        (508, 14, 14, 45, -15, -150),
        (518, 13, 17, 30, 0, -120),
        (528, 14, 18, 15, 0, -60),
        (538, 15, 20, 15, 15, 0),
        (556, 16, 21, 0, 20, 0),
        (602, 16, 21, 0, 20, 0),
        (616, 16, 21, 0, 20, -30),
        (628, 17, 21, 0, 20, -90),
        (640, 17, 21, 0, 20, -135),
        (668, 17, 21, 0, 20, -150),
        (682, 17, 20, 0, 20, -180),
        (694, 18, 20, 0, 20, -240),
        (706, 18, 19, 0, 20, -270),
        (716, 17, 19, 15, 15, -300),
        (728, 17, 20, 15, 15, -345),
        (742, 18, 20, 0, 20, -360),
        (810, 18, 20, 0, 20, 0),
        (832, 16, 19, 0, 15, 0),
        (840, 15, 15, 45, 0, 0),
        (848, 13, 13, 75, 0, 0),
        (856, 11, 10, 90, 0, 0),
        (864, 9, 9, 120, 0, 0),
        (872, 9, 10, 135, 0, 0),
        (882, 10, 14, 135, 0, 0),
        (894, 11, 13, 135, 0, 0),
        (904, 13, 11, 135, 0, 0),
        (920, 13, 14, 135, 0, 0),
        (930, 13, 13, 120, 0, 0),
        (938, 13, 11, 75, 0, 0),
        (948, 11, 11, 15, 0, 0),
        (956, 10, 12, 0, 0, 0),
        (966, 11, 15, 0, 0, 0),
        (980, 12, 19, 0, 20, 0),
        (996, 12, 19, 0, 20, 0),
        (1052, 12, 19, 0, 20, 0),
        (1064, 13, 17, 0, 15, 0),
        (1079, 20, 14, 0, 15, 0),
    ],
    "C": [
        (416, 16, 20, 0, 20, 0),
        (428, 16, 18, 0, 20, 0),
        (440, 16, 16, -30, 20, 15),
        (450, 16, 16, -60, 30, 15),
        (460, 18, 18, -75, 45, 30),
        (488, 25, 19, 120, 75, -90),
        (500, 29, 19, 120, 60, -90),
        (512, 31, 20, 90, 60, -90),
        (522, 32, 20, 90, 60, -90),
        (534, 34, 20, 75, 60, -150),
        (556, 34, 20, 0, 20, -45),
        (572, 32, 20, 0, 20, -45),
        (610, 32, 21, 0, 20, -30),
        (620, 32, 21, 0, 20, 0),
        (636, 31, 21, 0, 20, 45),
        (668, 31, 21, 0, 20, 60),
        (682, 31, 21, 0, 20, 90),
        (696, 31, 21, 0, 20, 135),
        (706, 32, 20, -15, 20, 150),
        (716, 33, 19, -15, 30, 150),
        (728, 32, 20, 0, 20, 180),
        (742, 32, 21, 0, 20, 180),
        (836, 32, 21, 0, 20, 180),
        (848, 31, 18, -15, 20, 180),
        (856, 30, 16, -45, 30, 180),
        (864, 28, 13, -60, 30, 180),
        (872, 26, 12, -90, 30, 135),
        (882, 25, 15, -105, 30, 135),
        (892, 25, 15, -105, 30, 135),
        (904, 25, 11, -105, 30, 135),
        (920, 25, 15, -105, 30, 135),
        (930, 25, 13, -90, 30, 135),
        (938, 25, 12, -45, 30, 180),
        (948, 27, 13, -15, 15, 180),
        (958, 27, 16, 0, 20, 180),
        (970, 28, 18, 0, 20, 180),
        (984, 28, 19, 0, 20, 180),
    ],
}

# These are broad grasp intervals seen in the video, with margins.
HANDLED = {
    "B": [(84, 230), (406, 568), (598, 752), (818, 1000), (1044, 1079)],
    "C": [(404, 582), (598, 750), (828, 986)],
    "T": [(88, 350), (1044, 1079)],
}
# Some turns take place on the tabletop.
TURN = {"B": [(602, 690)], "C": [(598, 694)], "T": []}


def within(times, intervals):
    inside = np.zeros(len(times), bool)
    for a, b in intervals:
        inside |= (times >= a) & (times <= b)
    return inside


def samples(code):
    times = np.arange(1080)
    active = within(times, [(a - 2, b + 2) for a, b in HANDLED[code]])
    return times[((times % 2 == 0) & active) | (times % 24 == 0) | (times == 1079)]


def unit(vector):
    return vector / np.linalg.norm(vector)


def axes(ray, roll, tilt, spin):
    f = unit(ray)
    r = unit(np.cross([0, 1, 0], f))
    up = np.cross(r, f)
    a, b, c = np.radians([roll, tilt, spin])
    m = np.cos(a) * up + np.sin(a) * r
    top = np.cos(b) * m - np.sin(b) * f
    front = -np.cos(b) * f - np.sin(b) * m
    return np.column_stack([np.cross(front, top), front, top]) @ cam.rot(np.array([0, 0, c]))


def initialize(body, ids):
    sketch = np.array(SKETCH[body.key], float)
    t = sketch[:, 0]
    uv = sketch[:, 1:3] * 16
    rays = np.column_stack([uv, np.ones(len(t))]) @ np.linalg.inv(cam.K).T
    base = body.T0[:, 3]
    basis = axes(base, 0, 20, 0).T @ body.T0[:, :3]
    rotations = [axes(ray, *row[3:]) @ basis for ray, row in zip(rays, sketch)]
    active = within(ids, HANDLED[body.key])
    grounded = (~active) | within(ids, TURN[body.key])
    centers = np.column_stack([np.interp(ids, t, column) for column in rays.T])
    z = (base @ cam.down) / (centers @ cam.down)
    z = np.clip(z, 710, 980)
    z[~grounded] = np.interp(ids[~grounded], ids[grounded], z[grounded])
    poses = np.empty((len(ids), 3, 4))
    poses[:, :, :3] = Slerp(t, Rotation.from_matrix(rotations))(np.clip(ids, t[0], t[-1])).as_matrix()
    poses[:, :, 3] = centers * z[:, None]
    poses[ids <= t[0]] = body.T0
    return poses, active, grounded
