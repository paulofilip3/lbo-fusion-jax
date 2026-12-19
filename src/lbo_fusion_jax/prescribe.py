"""Wavefront that cancels a measured or simulated temperature map in one crystal.

Rule: a spot that is dT warmer than average needs its ray tilted by -(d(dk)/dT / d(dk)/d(tilt)) * dT in
the crystal's sensitive plane. The wavefront is that tilt integrated along the sensitive direction.
A temperature map of polynomial order n therefore needs a wavefront of order n + 1: a uniform offset
is plain re-pointing, a linear gradient needs focus and astigmatism, a parabolic profile needs a
cubic wavefront.
"""

from __future__ import annotations

import numpy as np

from .phasematch import sensitivities


def fit_tilt(tilt, order, weight=None):
    """Least-squares polynomial of total degree `order` in (x, y) on the unit square; rows are y."""
    ny, nx = tilt.shape
    yy, xx = np.meshgrid(np.linspace(-1, 1, ny), np.linspace(-1, 1, nx), indexing="ij")
    basis = np.stack([xx**i * yy**j for i in range(order + 1) for j in range(order + 1 - i)], -1)
    sw = np.sqrt(np.ones_like(tilt) if weight is None else weight)[..., None]
    coef = np.linalg.lstsq((basis * sw).reshape(-1, basis.shape[-1]), (tilt * sw[..., 0]).ravel(), rcond=None)[0]
    return basis @ coef


def wavefront(tilt, dy):
    """Optical path [m] whose slope along y (rows) is `tilt`, with the centre row as the reference.

    The reference row is a free choice: it only adds tilt along x, the direction the crystal tolerates.
    """
    path = (np.cumsum(tilt, 0) - 0.5 * tilt) * dy
    n = tilt.shape[0]
    return path - 0.5 * (path[(n - 1) // 2] + path[n // 2])


def prescription(d_t, height, kind="shg", lam=1.03e-6, t0=30.0, weight=None):
    """Correcting wavefronts for a temperature map d_t[y, x] [K]; `height` is its extent along y [m].

    y is the crystal's sensitive direction (the plane of angle tuning). Returns the tilt per kelvin and,
    for re-pointing only and for quadratic, cubic and free-form wavefronts: the wavefront [waves at lam,
    peak to valley], its map [waves], and the temperature spread left uncorrected [K rms].
    """
    d_t = np.asarray(d_t, float)
    w = np.ones_like(d_t) if weight is None else np.asarray(weight, float)
    w = w / w.sum()
    _, at, aa = sensitivities(kind, lam, t0)
    gain = -at / aa
    tilt = gain * (d_t - (w * d_t).sum())
    dy = height / d_t.shape[0]
    out = dict(tilt_per_kelvin=float(gain), options=[])
    for name, order in (("re-pointing only", 0), ("quadratic wavefront", 1), ("cubic wavefront", 2), ("free-form", None)):
        t = tilt if order is None else fit_tilt(tilt, order, w)
        t = t - (w * t).sum()
        waves = wavefront(t, dy) / lam
        left = (tilt - t) / gain
        out["options"].append(dict(name=name, waves=float(np.ptp(waves)), map=waves,
                                   residual_k=float(np.sqrt((w * (left - (w * left).sum()) ** 2).sum()))))
    return out
