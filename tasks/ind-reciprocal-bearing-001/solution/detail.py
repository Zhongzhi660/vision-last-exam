"""Reacquire print, nozzle and support contacts through large changes in view."""

import cv2
import numpy as np

import optics as cam
from optics import apply, jac, project, unit


class Lettering:
    # Rectified coordinates of distinctive letter groups in frame zero.
    RECTANGLES = {
        "T": [(37, 33, 9, 11), (53, 33, 9, 11), (68, 33, 9, 11), (86, 33, 10, 11)],
        "B": [(37, 27, 10, 9), (67, 26, 13, 9), (38, 52, 10, 10), (67, 46, 11, 10)],
    }

    def __init__(self, patch):
        self.patch = patch
        self.letters = []
        for x, y, u, v in self.RECTANGLES[patch.body.key]:
            corners = patch.template[y-v:y+v+1, x-u:x+u+1]
            if corners.std() < 3:
                continue
            sizes = []
            for scale in [0.87, 1.0, 1.12]:
                du = round(scale*u)
                sizes.append((du, cv2.resize(corners, (2*du+1, 2*v+1))))
            self.letters.append((x, y, v, sizes))

    def locate(self, pose, gray):
        patch = self.patch
        if -unit(pose[:, 3]) @ (pose[:, :3] @ patch.normal) < 0.34:
            return
        image = patch.warp(pose, gray)
        for x, y, v, variants in self.letters:
            best, found = 0.53, None
            for u, template in variants:
                a, b = max(0, x-u-22), max(0, y-v-16)
                search = image[b:y+v+17, a:x+u+23]
                values = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
                high, (i, j) = cv2.minMaxLoc(values)[1::2]
                px, py = i+a+u, j+b+v
                confidence = high - ((px-x)/65)**2 - ((py-y)/45)**2
                if confidence > best:
                    best, found = confidence, [px, py]
            if found:
                yield np.array([x, y]), np.array(found), best

    def add(self, system, index, pose, gray):
        for start, end, score in self.locate(pose, gray):
            v = self.patch.local(np.stack([start, end]))
            p = apply(pose, v)
            error = np.diff(project(p), axis=0)[0]
            strength = np.clip((score-0.53)/0.28, 0.0, 1.0)
            system.one(index, jac(p[:1], pose)[0], error, 2.8*strength)


class Tip:
    """Locate the narrow terminal section by matching color and its shoulder."""

    def __init__(self, body):
        self.tip = body.drawing @ [-0.4, -1.1, 95]
        self.collar = body.drawing @ [-0.4, -1.1, 76]
        self.body = body
        self.x, self.y = np.meshgrid(np.arange(-40, 41), np.arange(-38, 52))

    def locate(self, pose, image):
        a, b = project(apply(pose, np.array([self.tip, self.collar])))
        longitudinal = unit(b-a)
        cross = longitudinal[::-1] * [1, -1]
        path = a + self.x[:, :, None]*cross + self.y[:, :, None]*longitudinal
        b, g, r = cv2.remap(image, path.astype(np.float32), None, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE).astype(float).transpose(2, 0, 1)
        yellow = np.minimum(np.clip((g-b-28)/35, 0, 1), np.clip((r-b-60)/55, 0, 1))
        yellow *= np.clip((110-b)/50, 0, 1)
        u, v = np.meshgrid(np.arange(-15, 16), np.arange(-9, 23))
        inside = ((v >= 1) & (abs(u) <= 5)) | ((v >= 17) & (abs(u) <= 13))
        outside = ((v <= -2) & (abs(u) <= 10)) | ((v <= 10) & (abs(u) >= 11))
        kernel = inside/inside.sum() - outside/outside.sum()
        response = cv2.filter2D(yellow, -1, kernel, anchor=(15, 9))
        score = response - (self.x/41)**2 - (self.y/50)**2
        top = score.max()
        w = np.maximum(0, score-top+0.04)
        u, v = (w*self.x).sum()/w.sum(), (w*self.y).sum()/w.sum()
        tilt = np.abs(unit(pose[:, 3]) @ (pose[:, :3] @ self.body.vertical))
        correction = 7 * tilt
        return a + cross*u + longitudinal*(v+correction), top

    def add(self, system, i, pose, image):
        observed, score = self.locate(pose, image)
        if score > 0.62:
            q = apply(pose, self.tip[None])
            system.one(i, jac(q, pose)[0], observed-project(q)[0], 2.1*score)
