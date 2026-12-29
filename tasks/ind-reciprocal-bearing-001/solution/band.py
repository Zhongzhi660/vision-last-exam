"""Block-banded Gauss-Newton equations with temporal second differences."""

import numpy as np
from scipy.linalg import solveh_banded


class Banded:
    """Normal equations with one pose per block and two block subdiagonals."""

    def __init__(self, count):
        self.n = count
        self.h = np.zeros((3, count, 6, 6))
        self.b = np.zeros((count, 6))

    def one(self, i, J, y, weight):
        g = J.T * weight
        self.h[0, i] += g @ J
        self.b[i] += g @ y

    def two(self, i, j, J0, J1, y, weight):
        self.one(i, J0, y, weight)
        self.one(j, J1, y, weight)
        self.h[j - i, i] += (J1.T * weight) @ J0

    def smooth(self, velocity, velocity_sigma, acceleration_sigma):
        # Linearized first and second differences between neighboring poses.
        ix = np.arange(6)
        vw = velocity_sigma**-2
        self.h[0, :-1, ix, ix] += vw.T
        self.h[0, 1:, ix, ix] += vw.T
        self.h[1, :-1, ix, ix] -= vw.T
        self.b[:-1] += vw * velocity
        self.b[1:] -= vw * velocity
        aw = acceleration_sigma**-2
        self.h[0, :-2, ix, ix] += aw.T
        self.h[0, 1:-1, ix, ix] += 4 * aw.T
        self.h[0, 2:, ix, ix] += aw.T
        self.h[1, :-2, ix, ix] -= 2 * aw.T
        self.h[1, 1:-1, ix, ix] -= 2 * aw.T
        self.h[2, :-2, ix, ix] += aw.T
        d = aw * np.diff(velocity, axis=0)
        self.b[:-2] -= d
        self.b[1:-1] += 2 * d
        self.b[2:] -= d

    def solution(self):
        band = np.zeros((18, self.n * 6))
        u, v = np.indices((6, 6))
        for k, g in enumerate(self.h):
            lower = 6*k + u >= v
            x, y = u[lower], v[lower]
            band[(6*k + x - y)[None, :], 6*np.arange(self.n)[:, None] + y[None, :]] = g[:, x, y]
        return solveh_banded(band, self.b.ravel(), lower=True).reshape(-1, 6)
