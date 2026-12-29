"""Estimate the unmodeled marker geometry from upright rotations in this video."""

import cv2
import numpy as np
from scipy.optimize import least_squares

import optics as cam
from optics import apply, project, rot, unit


# Manual pixel readings in the decoded images. Columns follow the same
# physical sphere around each package. Missing points are occluded.
# The last C column is the printed gold medallion by the red/white boundary.
UPRIGHT = {
    "C": {
        0: [(289, 301), (289, 340), None, None, None, (260, 330)],
        584: [(540, 326), (532, 365), (540, 340), None, None, (488, 337)],
        620: [None, (535, 358), None, None, None, (510, 346)],
        636: [None, None, None, (471, 325), (468, 348)],
        658: [None, None, None, (471, 328), (462, 350)],
        684: [(472, 317), None, (464, 334), (485, 336), (471, 357)],
        690: [(470, 316), (467, 352), (466, 338), (495, 338), (479, 363)],
        696: [(470, 317), (466, 356), (469, 342), (510, 335), (493, 362)],
        750: [(501, 337), (493, 376), (513, 359), (546, 335), (540, 369)],
        1024: [(422, 294), (417, 327), (429, 317), (467, 302), (456, 330)],
    },
    "B": {
        625: [(297, 312), (296, 323), (292, 375), (291, 352)],
        644: [(276, 320), (300, 337), (269, 384), (311, 369)],
        680: [(262, 321), (293, 340), (257, 383), (308, 375)],
        691: [(244, 301), (262, 334), (241, 360), (275, 377)],
        704: [(253, 273), (250, 306), (252, 332), (252, 352)],
    },
}
SPIN = {
    "C": [0, -45, 15, 45, 60, 100, 120, 135, 210, 180],
    "B": [-90, -135, -180, -225, -270],
}


def facing(center):
    z = -cam.down
    x = unit(np.cross(-center, z))
    return np.column_stack([x, np.cross(z, x), z])


def initial(key):
    """Loose shape guesses, in mm, based on the view at the table turn."""
    if key == "C":
        theta = np.deg2rad([120, 120, 150, 230, 210, -5])
        r = np.array([43]*5 + [32.8])
        return np.column_stack([-np.sin(theta)*r, np.cos(theta)*r, [20, -40, -10, 20, -20, 0]])
    return np.array([[-20, -39, 20], [16, -39, -8], [-23, -37, -58], [34, -37, -55]], float)


def observed(body):
    data = {}
    for t, picks in UPRIGHT[body.key].items():
        data[t] = {i: np.array(p, float) for i, p in enumerate(picks) if p is not None}
    return data


def calibrate(body, observations, tracks):
    """Jointly fit body-fixed features, view yaw and small center corrections."""
    key = body.key
    points = initial(key)
    m = len(points)
    centers = np.stack([tracks[t, :, 3] if t else body.T0[:, 3] for t in observations])
    angles = np.deg2rad(SPIN[key])
    index = np.array([(j, i) for j, row in enumerate(observations.values()) for i in row])
    pixels = np.array([p for row in observations.values() for p in row.values()])
    bases = np.stack([facing(p) for p in centers])

    def evaluate(x):
        shape = x[:3*m].reshape(-1, 3)
        updates = x[3*m:].reshape(-1, 4)
        spin, correction = updates[:, 0], updates[:, 1:]
        poses = np.stack([r @ rot(np.array([0., 0., s])) for r, s in zip(bases, spin)])
        q = shape[None] @ poses.transpose(0, 2, 1) + (centers + correction)[:, None, :]
        residual = project(q[index[:, 0], index[:, 1]]) - pixels
        terms = [residual.ravel(), (shape - points).ravel()/16, (spin - angles)/0.55,
                 (correction / [1.5, 1.5, 5]).ravel()]
        if key == "C":
            # Use frame zero as the yaw datum. The printed medallion lies
            # on the can, while the beads stand about 10 mm proud of it.
            radius = np.linalg.norm(shape[:, :2], axis=1)
            terms.extend([
                updates[0]/0.001,
                (radius - np.array([43]*5 + [32.8])) / np.array([3]*5 + [0.3]),
            ])
        else:
            terms.append((shape[:, 1]+38)/3)
        return np.concatenate(terms)

    prior = np.column_stack([angles, np.zeros((len(angles), 3))])
    x0 = np.r_[points.ravel(), prior.ravel()]
    x = least_squares(evaluate, x0, method="lm").x
    return x[:3*m].reshape(-1, 3) @ body.drawing.T

# Independent image measurements on the lifted packages. The marker order
# matches the upright calibration. The two T columns are the left and right
# spheres as seen at frame zero.
LIFTS = {
    "C": {
        432: {1: (282, 293), 5: (256, 284)},
        444: {5: (272, 260)},
        450: {5: (281, 258)},
        456: {5: (294, 267)},
        500: {0: (427, 317), 1: (414, 306), 2: (427, 326), 4: (450, 338)},
        520: {0: (494, 331), 1: (473, 329), 2: (490, 343), 4: (510, 358)},
        534: {0: (528, 292), 1: (517, 296), 2: (513, 305), 3: (528, 345), 4: (510, 336)},
        560: {0: (571, 312), 1: (562, 352), 2: (566, 324), 5: (520, 329)},
        704: {0: (477, 313), 1: (479, 351), 2: (486, 336), 3: (530, 320), 4: (518, 352)},
        716: {0: (502, 319), 1: (515, 352), 2: (521, 336), 3: (553, 303), 4: (556, 337)},
        840: {0: (491, 317), 1: (491, 357), 2: (508, 337), 4: (535, 343)},
        850: {0: (474, 284), 1: (486, 320), 2: (494, 297), 4: (522, 295)},
        868: {1: (457, 217)},
        886: {1: (442, 271), 2: (432, 266)},
        900: {1: (436, 193), 2: (426, 190)},
        916: {1: (443, 249), 2: (430, 245)},
        930: {1: (430, 233)},
        944: {0: (395, 183), 1: (408, 219), 2: (413, 196)},
        966: {0: (420, 270), 1: (422, 307), 2: (432, 288), 3: (465, 269), 4: (460, 297)},
    },
    "B": {
        444: {0: (481, 261), 2: (468, 322)},
        486: {0: (301, 156), 1: (294, 186), 2: (243, 184), 3: (268, 213)},
        500: {0: (255, 185), 1: (249, 221), 2: (195, 213), 3: (220, 251)},
        518: {0: (245, 255), 1: (251, 282), 2: (205, 314), 3: (236, 317)},
    },
    "T": {
        0: {0: (396, 315), 1: (476, 345)},
        114: {0: (434, 265), 1: (519, 262)},
        124: {0: (441, 224)},
        208: {0: (343, 339)},
        250: {0: (337, 334), 1: (391, 270)},
        308: {0: (337, 321), 1: (399, 270)},
        342: {0: (342, 294), 1: (416, 326)},
        1079: {0: (382, 152), 1: (451, 200)},
    },
}

# Approximate centers of the lid of the cylindrical can.
LID = {
    432: (253, 243), 444: (239, 229), 450: (236, 240),
    520: (534, 322), 528: (549, 319), 534: (548, 319),
    856: (446, 224), 862: (430, 199), 868: (403, 188), 874: (386, 210),
    886: (382, 267), 900: (376, 195), 916: (380, 248), 930: (372, 207),
}


def tin(body):
    """Back-project the two exposed spheres to the mid-depth plane."""
    uv = np.array(list(LIFTS["T"][0].values()))
    rays = np.c_[uv, np.ones(2)] @ np.linalg.inv(cam.K).T
    normal = body.T0[:, :3] @ body.drawing[:, 1]
    depth = (normal @ body.T0[:, 3]) / (rays @ normal)
    return (rays * depth[:, None] - body.T0[:, 3]) @ body.T0[:, :3]


def follow(frames, seeds, ids):
    """Propagate the observations by short, bidirectionally checked tracks."""
    gray = {}
    selected = set(ids)
    found = {t: {} for t in ids}

    def image(t):
        if t not in gray:
            gray[t] = cv2.cvtColor(frames[t], cv2.COLOR_BGR2GRAY)
        return gray[t]

    for t, row in seeds.items():
        for sign in [-1, 1]:
            idx = np.array(list(row))
            uv = np.array(list(row.values()), np.float32)
            for step in range(17):
                j = t + sign * step
                if j in selected:
                    for k, xy in zip(idx, uv):
                        if k not in found[j] or found[j][k][0] > step:
                            found[j][k] = (step, xy)
                if j+sign < 0 or j+sign >= 1080 or step == 16:
                    break
                a, b = image(j), image(j+sign)
                opts = dict(winSize=(13, 13), maxLevel=2, criteria=(3, 15, 0.02))
                v, ok, err = cv2.calcOpticalFlowPyrLK(a, b, uv, None, **opts)
                u, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, v, None, **opts)
                keep = (ok[:, 0] > 0) & (ok2[:, 0] > 0) & (err[:, 0] < 22)
                keep &= np.linalg.norm(u - uv, axis=1) < 0.9
                if not keep.any():
                    break
                idx, uv = idx[keep], v[keep]
    return found


def observations(body, frames, ids, tracks):
    key = body.key
    if key == "T":
        shape = tin(body)
        picks = {}
    else:
        picks = observed(body)
        shape = calibrate(body, picks, tracks)
    picks.update(LIFTS[key])
    found = follow(frames, picks, ids)
    result = {}
    for i, frame in enumerate(ids):
        data = []
        for k, (distance, xy) in found[frame].items():
            data.append((shape[k], xy, (1.6 if key != "T" else 0.4)/(1 + distance*0.22)))
        if key == "C" and frame in LID:
            data.append((50*body.vertical, LID[frame], 0.5))
        if data:
            result[i] = tuple(np.array(x, float) for x in zip(*data))
    return result


def add(system, poses, constraints, iteration):
    for i, (landmarks, xy, confidence) in constraints.items():
        q = apply(poses[i], landmarks)
        error = xy - project(q)
        width = 30 if iteration < 6 else 6
        weight = confidence/(1 + (np.linalg.norm(error, axis=1)/width)**2)
        jac = cam.jac(q, poses[i])
        system.one(i, jac.reshape(-1, 6), error.ravel(), weight.repeat(2)*2)
