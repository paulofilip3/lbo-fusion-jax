"""Exact biaxial optics (Fresnel equation) for a ray tilted in both directions.

Used to check the in-plane formulas of `phasematch` and to obtain the small second-order effect
of tilt out of the critical plane.
"""

from __future__ import annotations

import numpy as np

from .materials import indices


def kz(lam, temp_c, axes, slow, tx, ty):
    """Longitudinal wave number for external tilts (tx, ty). axes: lab x, y, z in the crystal frame."""
    n = np.array([float(v) for v in indices(lam, temp_c)])
    a = 1 / n**2
    sx, sy, big = np.sin(tx), np.sin(ty), n.mean()
    for _ in range(60):
        cz = np.sqrt(big**2 - sx**2 - sy**2)
        u = ((sx * axes[0] + sy * axes[1] + cz * axes[2]) / big) ** 2
        b = u[0] * (a[1] + a[2]) + u[1] * (a[0] + a[2]) + u[2] * (a[0] + a[1])
        c = u[0] * a[1] * a[2] + u[1] * a[0] * a[2] + u[2] * a[0] * a[1]
        d = np.sqrt(max(b * b - 4 * c, 0.0))
        big = 1 / np.sqrt((b - d) / 2 if slow else (b + d) / 2)
    return 2 * np.pi / lam * np.sqrt(big**2 - sx**2 - sy**2)


def dk(kind, lam1, cut, temp_c, tx, ty):
    """k1 + k1 - k2 (shg) or k1 + k2 - k3 (thg, thg1) [1/m], exact in both tilts."""
    x, y, z = np.eye(3)
    c, s = np.cos(cut), np.sin(cut)
    k = lambda m, ax, slow: kz(lam1 / m, temp_c, ax, slow, tx, ty)
    if kind == "shg":  # 1w polarised along Z (slow), 2w in the XY plane (fast)
        ax = np.array([z, -s * x + c * y, c * x + s * y])
        return 2 * k(1, ax, True) - k(2, ax, False)
    if kind == "thg1":  # 1w, 2w polarised along Z (slow), 3w in the XY plane (fast)
        ax = np.array([z, -s * x + c * y, c * x + s * y])
        return k(1, ax, True) + k(2, ax, True) - k(3, ax, False)
    ax = np.array([x, c * y - s * z, s * y + c * z])  # 1w, 3w along X (fast), 2w in YZ (slow)
    return k(1, ax, False) + k(2, ax, True) - k(3, ax, False)


def out_of_plane_coefficient(kind, lam1, cut, temp_c, h=5e-3):
    """Second-order coefficient c [1/m/rad^2] in dk = ... + c * tx^2."""
    return (dk(kind, lam1, cut, temp_c, h, 0.0) - dk(kind, lam1, cut, temp_c, 0.0, 0.0)) / h**2
