"""Beam shapes. Full widths are FWHM, as quoted in the experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Beam:
    energy: float  # J
    fwhm_x: float  # m
    fwhm_y: float  # m
    fwhm_t: float  # s
    order_xy: int = 10  # super-Gaussian exp(-2|x/w|^order)
    order_t: int = 2  # 2 = Gaussian
    lam1: float = 1.03e-6

    def sample(self, nx=24, ny=24, nt=24, span=1.25, half_x=None, half_y=None):
        """Midpoint grid. Returns x, y, t, I(t, y, x) [W/m^2] and cell (dx*dy, dt)."""

        def sg(u, fwhm, m):
            w = fwhm / 2 / (np.log(2) / 2) ** (1 / m)
            return np.exp(-2 * np.abs(u / w) ** m)

        hx = half_x or span * self.fwhm_x / 2
        hy = half_y or span * self.fwhm_y / 2
        ht = (2.6 if self.order_t == 2 else 1.3) * self.fwhm_t / 2
        x, y, t = (((np.arange(n) + 0.5) / n * 2 - 1) * h for n, h in ((nx, hx), (ny, hy), (nt, ht)))
        s = sg(y, self.fwhm_y, self.order_xy)[:, None] * sg(x, self.fwhm_x, self.order_xy)[None]
        i = sg(t, self.fwhm_t, self.order_t)[:, None, None] * s
        da, dt = (x[1] - x[0]) * (y[1] - y[0]), t[1] - t[0]
        return x, y, t, i * self.energy / (i.sum() * da * dt), da, dt
