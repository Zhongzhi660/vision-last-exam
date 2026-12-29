"""Fit independent rigid tracks under time, support and image constraints."""

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicHermiteSpline
from scipy.spatial.transform import Rotation, Slerp

from band import Banded
import detail
import flow
import optics as cam
from optics import delta, project, step
import mounts
import ring
import storyboard


def constrain(system, body, i, pose, prior, grounded, mobile=False):
    p, q = pose[:, 3], prior[:, 3]
    sigma = np.array([0.48, 0.48, 0.48, 75, 75, 100 if mobile else 55])
    system.one(i, np.eye(6), delta(pose, prior), sigma**-2)
    d = project(q[None])[0] - project(p[None])[0]
    system.one(i, cam.jac(p[None], pose)[0], d, 1/23**2)
    if grounded:
        h = (body.T0[:, 3] - p) @ cam.down
        system.one(i, np.r_[0, 0, 0, cam.down][None], np.array([h]), 1/2.0**2)
        up = pose[:, :3] @ body.vertical
        derivative = np.c_[np.eye(3) - np.outer(up, up), np.zeros((3, 3))]
        system.one(i, derivative, np.cross(up, -cam.down), 1/0.03**2)


def regularize(system, poses, active, iteration, mobile=False):
    velocity = np.array([delta(t, u) for t, u in zip(poses, poses[1:])])
    moving = (active[1:] | active[:-1])[:, None]
    v = np.where(moving, [0.12]*3 + [15, 15, 15 if mobile else 7], [0.001]*3 + [0.05]*3)
    a = np.tile([0.032]*3 + [2.0, 2.0, 2.0 if mobile else 1.55], (len(poses) - 2, 1))
    system.smooth(velocity, v, a)
    damp = [80]*3 + [0.005, 0.005, 0.009] if iteration < 5 else [3]*3 + [0.002]*3
    system.h[0] += np.diag(damp)


def expand(ids, poses):
    frames = np.arange(1080)
    result = np.empty((len(frames), 3, 4))
    result[:, :, 3] = PchipInterpolator(ids, poses[:, :, 3], axis=0)(frames)
    result[:, :, :3] = Slerp(ids, Rotation.from_matrix(poses[:, :, :3]))(frames).as_matrix()
    return result


def bridge(ids, poses, intervals):
    """Ignore sleeve flow and pass smoothly between reidentified views."""
    for a, b in intervals:
        inside = (ids > a) & (ids < b)
        stops = np.array([a, b])
        places = np.searchsorted(ids, stops)
        assert np.array_equal(ids[places], stops)
        ends = poses[places]
        rotations = Slerp(stops, Rotation.from_matrix(ends[:, :, :3]))
        poses[inside, :, :3] = rotations(ids[inside]).as_matrix()
        if b-a >= 25 and ids[places[0]+1]-a == 2:
            # Keep some of the measured approach and departure velocities.
            before, after = poses[np.searchsorted(ids, [a-6, b+6]), :, 3]
            slope = (ends[1, :, 3] - ends[0, :, 3]) / (b-a)
            velocities = np.stack([ends[0, :, 3]-before, after-ends[1, :, 3]]) / 6
            # Depth derivatives are unreliable at the edges of an occlusion.
            velocities[:, 2] = slope[2]
            interpolator = CubicHermiteSpline(stops, ends[:, :, 3], 0.8*velocities+0.2*slope)
            poses[inside, :, 3] = interpolator(ids[inside])
        else:
            f = (ids[inside, None]-a)/(b-a)
            poses[inside, :, 3] = (1-f)*ends[0, :, 3] + f*ends[1, :, 3]


def support(system, i, body, pose):
    # During the sideways pause, the bottom of the left standoff appears
    # to touch the table. Use the approximate 42 mm half-height of the tin
    # and 7 mm radius of the sphere obtained from frame-zero image scale.
    peg = mounts.tin(body)[0]
    p = pose[:, :3] @ peg
    rhs = 42 + cam.down @ (body.T0[:, 3] - pose[:, 3] - p) - 7
    derivative = np.r_[np.cross(p, cam.down), cam.down]
    system.one(i, derivative[None], np.array([rhs]), 1/3.5**2)


# Endpoints where the body can be reidentified on either side of a sleeve.
BRIDGES = {"C": [(460, 490), (534, 558), (752, 792)], "B": [], "T": [(186, 204)]}


class Tracker:
    def __init__(self, frames, body, ids):
        self.frames, self.body, self.ids = frames, body, ids
        self.prior, self.active, self.grounded = storyboard.initialize(body, ids)
        self.images = [frames[t] for t in ids]
        self.gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in self.images]
        self.pairs = [(i, i+1) for i in range(len(ids)-1)
                      if self.active[i] or self.active[i+1]]
        self.front = flow.Print(body, self.gray[0])

    def measure(self, system, i, pose, radius, print_scale, *, gold=True, visible=True):
        image = self.images[i]
        J, residual, weight = self.body.outline(pose, image, radius)
        system.one(i, J, residual, 0.23*weight)
        if gold and self.body.key == "T":
            J, residual, weight = self.body.gold(pose, image)
            system.one(i, J, residual, 0.28*weight)
        if visible:
            self.front.observe(system, i, self.gray[i], pose, print_scale)

    def anchor(self, system, pose):
        # Use the supplied extrinsics as a strong initial constraint.
        sigma = np.array([0.002]*3 + [0.05]*3)
        system.one(0, np.eye(6), delta(pose, self.body.T0), 1/sigma**2)

    def update(self, system, poses, iteration, mobile=False):
        regularize(system, poses, self.active, iteration, mobile)
        return np.array([step(p, x) for p, x in zip(poses, system.solution())])

    def coarse(self):
        """Initialize with edges, front print and neighboring optical flow."""
        prior = self.prior.copy()
        poses = prior.copy()
        ids, active = self.ids, self.active
        cache = {}
        for iteration in range(11):
            system = Banded(len(poses))
            if iteration in (4, 8):
                prior[active, 2, 3] = np.interp(ids[active], ids[~active], poses[~active, 2, 3])
            radius = 25 if iteration < 4 else (13 if iteration < 8 else 6)
            for i, pose in enumerate(poses):
                constrain(system, self.body, i, pose, prior[i], self.grounded[i])
                self.measure(system, i, pose, radius, 18 if iteration < 6 else 5, gold=False)
            self.anchor(system, poses[0])
            if iteration < 3:
                flow.add_front(system, self.body, self.gray, poses)
            if iteration in (1, 4, 7, 10):
                cache.clear()
            if iteration >= 1:
                scale = 5 if iteration < 5 else 2
                flow.add_flow(system, self.body, self.gray, poses, self.pairs, scale, cache)
            poses = self.update(system, poses, iteration)
        return poses, prior

    def register(self, poses, prior):
        """Resolve changes of side by matching the asymmetric attachments."""
        points = mounts.observations(self.body, self.frames, self.ids, expand(self.ids, poses))
        cache = {}
        for iteration in range(15):
            system = Banded(len(poses))
            if iteration % 3 == 0:
                cache.clear()
            for i, pose in enumerate(poses):
                constrain(system, self.body, i, pose, prior[i], self.grounded[i])
                self.measure(system, i, pose, 12 if iteration < 5 else 6, 6)
            self.anchor(system, poses[0])
            if iteration >= 2:
                flow.add_flow(system, self.body, self.gray, poses, self.pairs, 2, cache)
            mounts.add(system, poses, points, iteration)
            poses = self.update(system, poses, iteration+5)
        return poses

    def refine(self, poses):
        """Refit with contact, occlusion, lettering, cap and tape observations."""
        ids, body = self.ids, self.body
        key = body.key
        points = mounts.observations(body, self.frames, ids, expand(ids, poses))
        intervals = BRIDGES[key]
        bridge(ids, poses, intervals)
        hidden = storyboard.within(ids, [(a+1, b-1) for a, b in intervals])
        unreliable = hidden.copy()
        grounded = self.grounded.copy()
        if key in ("B", "T"):
            letters = detail.Lettering(self.front)
        if key == "B":
            # The label disappears as the hand closes around the bottle.
            # Its base and cap remain upright during the initial grip.
            nozzle = detail.Tip(body)
            held = poses[np.searchsorted(ids, 816)].copy()
            stable = (ids >= 818) & (ids <= 826)
            poses[stable, :, :3] = held[:, :3]
            bridge(ids, poses, [(826, 840)])
            unreliable |= storyboard.within(ids, [(818, 840), (944, 994)])
            grounded |= storyboard.within(ids, [(816, 820), (972, 1044)])
        pairs = [(i, j) for i, j in self.pairs if not (unreliable[i] or unreliable[j])]
        cache = {}
        for iteration in range(10):
            system = Banded(len(poses))
            if iteration % 3 == 0:
                cache.clear()
            for i, (t, pose) in enumerate(zip(ids, poses)):
                if hidden[i]:
                    continue
                constrain(system, body, i, pose, self.prior[i], grounded[i], mobile=True)
                if key == "B" and stable[i]:
                    system.one(i, np.eye(6)[:3], delta(pose, held)[:3], 1/0.08**2)
                if key == "T" and 204 <= t <= 308:
                    support(system, i, body, pose)
                self.measure(system, i, pose, 11 if iteration < 4 else 6, 5,
                             visible=not unreliable[i])
                if key == "T" or (key == "B" and 816 <= t <= 944):
                    letters.add(system, i, pose, self.gray[i])
                if key == "C":
                    ring.add(system, i, body, pose, self.images[i], t)
                if key == "B" and 816 <= t <= 944:
                    nozzle.add(system, i, pose, self.images[i])
            self.anchor(system, poses[0])
            if iteration > 0:
                flow.add_flow(system, body, self.gray, poses, pairs, 2, cache)
            mounts.add(system, poses, points, 9)
            poses = self.update(system, poses, iteration+6, mobile=True)
        bridge(ids, poses, intervals)
        return poses

    def dense(self, poses):
        """Check silhouettes on every frame and make small coherent corrections."""
        track = expand(self.ids, poses)
        count = len(track)
        system = Banded(count)
        for i, pose in enumerate(track):
            J, error, weight = self.body.outline(pose, self.frames[i], 5)
            system.one(i, J, error, 0.23*weight/(1+(error/2.5)**2))
        # Optical information about the normals is better than information
        # about depth. Limit this all-frame pass to small residual motion.
        sigma = np.array([0.015]*3 + [1.4, 1.4, 4.0])
        system.h[0] += np.diag(1/sigma**2)
        system.smooth(np.zeros((count-1, 6)), np.tile(0.5*sigma, (count-1, 1)),
                      np.tile(0.25*sigma, (count-2, 1)))
        track = np.stack([step(p, x) for p, x in zip(track, system.solution())])
        track[0] = self.body.T0
        return track
