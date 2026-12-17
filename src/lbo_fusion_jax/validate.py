"""Comparison with measurements. Nothing here is fitted: inputs are the published setup values.

Experiment: Aliasger et al., arXiv:2508.02395 (HiLASE Bivoj 10 J arm, 10 Hz, 2 x 20 mm LBO, 35 degC).
Angular bandwidths are internal angles, as in that paper.
"""

from __future__ import annotations

import numpy as np

from .beam import Beam
from .conversion import shg, thg
from .phasematch import dk_shg, dk_thg, ncpm_temperature_shg, pm_angle_shg, pm_angle_thg

LAM, T0, L, NZ = 1.03e-6, 35.0, 0.020, 60
SHG_BEAM = dict(fwhm_x=22.1e-3, fwhm_y=20.2e-3, fwhm_t=7.9e-9)
THG_BEAM = dict(fwhm_x=19.4e-3, fwhm_y=18.8e-3, fwhm_t=7.9e-9)


def _const(dk):
    return np.full((NZ, 1, 1, 1), float(dk))


def shg_energy(beam, cut, temp, pm=None):
    _, _, _, i, da, dt = beam.sample()
    (i1, i2), _ = shg(i, _const(dk_shg(LAM, cut, temp)) * np.ones((1, *i.shape)), L, LAM, cut)
    return np.asarray(i1), np.asarray(i2), da * dt


def thg_energy(beam, cut_s, cut_t, temp_t):
    i1, i2, dv = shg_energy(beam, cut_s, T0)
    (_, _, i3), _ = thg(i1, i2, _const(dk_thg(LAM, cut_t, temp_t)) * np.ones((1, *i1.shape)), L, LAM, cut_t)
    return float(i3.sum() * dv)


def fwhm(x, y):
    x, y = np.asarray(x), np.asarray(y)
    k, h = int(y.argmax()), y.max() / 2
    lo = np.interp(h, y[: k + 1], x[: k + 1])
    hi = np.interp(-h, -y[k:], x[k:])
    return float(hi - lo)


def best_shg_detuning(beam, n=41, span=1.6e-3):
    """Internal angle offset of the doubler that maximises 3w energy (the lab did this too)."""
    p0, t0 = pm_angle_shg(LAM, T0), pm_angle_thg(LAM, T0)
    d = np.linspace(0, span, n)
    e = [thg_energy(beam, p0 + u, t0, T0) for u in d]
    return d[int(np.argmax(e))], max(e)


def run():
    p0, t0 = pm_angle_shg(LAM, T0), pm_angle_thg(LAM, T0)
    rows = []

    def add(name, unit, measured, model, snlo=None):
        rows.append(dict(quantity=name, unit=unit, measured=measured, snlo=snlo, model=round(model, 3)))

    add("SHG non-critical phase-matching temperature, 1064.2 nm", "degC", 148.0, ncpm_temperature_shg(1.0642e-6))
    dt, da = np.linspace(-4, 4, 65), np.linspace(-2.5e-3, 2.5e-3, 65)
    b = Beam(6.5, **SHG_BEAM)
    add("SHG temperature bandwidth", "K", 2.61, fwhm(dt, [shg_energy(b, p0, T0 + u)[1].sum() for u in dt]), 2.3)
    b = Beam(6.7, **SHG_BEAM)
    add("SHG angular bandwidth", "mrad", 1.33, 1e3 * fwhm(da, [shg_energy(b, p0 + u, T0)[1].sum() for u in da]), 1.31)
    b = Beam(4.7, **THG_BEAM)
    s, _ = best_shg_detuning(b)
    add("THG temperature bandwidth", "K", 1.35, fwhm(dt, [thg_energy(b, p0 + s, t0, T0 + u) for u in dt]), 1.55)
    add("THG angular bandwidth", "mrad", 1.19, 1e3 * fwhm(da, [thg_energy(b, p0 + s, t0 + u, T0) for u in da]), 1.29)
    b = Beam(7.1, **SHG_BEAM)
    _, i2, dv = shg_energy(b, p0, T0)
    add("SHG efficiency, 7.1 J (ideal beam)", "%", 75.0, 100 * float(i2.sum() * dv) / 7.1)
    b = Beam(6.1, **THG_BEAM)
    _, e3 = best_shg_detuning(b)
    add("THG efficiency, 6.1 J (ideal beam)", "%", 56.0, 100 * e3 / 6.1)
    return rows
