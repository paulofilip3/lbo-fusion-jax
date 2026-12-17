"""Phase mismatch of the two LBO stages as a function of temperature and *local* ray angle.

SHG: Type I, XY plane, 1w(o) + 1w(o) -> 2w(e). Crystal angle = phi from X.
THG: Type II, YZ plane, 1w(o) + 2w(e) -> 3w(o). Crystal angle = theta from Z.
In both stages the critical plane contains the 2w polarisation, so one external tilt acts on both.

`tilt` is the external angle [rad] between the local ray and the crystal normal, in the critical
plane, common to all waves. Longitudinal wave numbers are computed exactly from the conserved
transverse wave number, so no small-angle expansion of dk is made.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from scipy.optimize import brentq

from .materials import T_REF_C, indices

TWO_PI = 2.0 * jnp.pi


def _kz_ordinary(lam, n, tilt):
    return TWO_PI / lam * jnp.sqrt(n**2 - jnp.sin(tilt) ** 2)


def _kz_extraordinary(lam, n_at_0, n_at_90, cut, tilt):
    """kz of an e-wave. n_at_0 / n_at_90: index for propagation along / across the reference axis."""
    s = jnp.sin(tilt)
    a = s / n_at_0
    for _ in range(6):
        psi = cut + a
        n = 1.0 / jnp.sqrt((jnp.cos(psi) / n_at_0) ** 2 + (jnp.sin(psi) / n_at_90) ** 2)
        a = jnp.arcsin(s / n)
    return TWO_PI / lam * n * jnp.cos(a)


def dk_shg(lam1, phi, temp_c=T_REF_C, tilt=0.0):
    """2 k1 - k2 [1/m]."""
    _, _, nz1 = indices(lam1, temp_c)
    nx2, ny2, _ = indices(lam1 / 2, temp_c)
    return 2 * _kz_ordinary(lam1, nz1, tilt) - _kz_extraordinary(lam1 / 2, ny2, nx2, phi, tilt)


def dk_thg(lam1, theta, temp_c=T_REF_C, tilt=0.0):
    """k1 + k2 - k3 [1/m]."""
    nx1, _, _ = indices(lam1, temp_c)
    _, ny2, nz2 = indices(lam1 / 2, temp_c)
    nx3, _, _ = indices(lam1 / 3, temp_c)
    return (
        _kz_ordinary(lam1, nx1, tilt)
        + _kz_extraordinary(lam1 / 2, ny2, nz2, theta, tilt)
        - _kz_ordinary(lam1 / 3, nx3, tilt)
    )


def pm_angle_shg(lam1, temp_c=T_REF_C):
    return brentq(lambda p: float(dk_shg(lam1, p, temp_c)), 0.0, jnp.pi / 2)


def pm_angle_thg(lam1, temp_c=T_REF_C):
    return brentq(lambda t: float(dk_thg(lam1, t, temp_c)), 0.0, jnp.pi / 2)


def ncpm_temperature_shg(lam1):
    """Temperature [deg C] at which Type-I SHG is phase matched along X (phi = 0)."""
    return brentq(lambda t: float(dk_shg(lam1, 0.0, t)), 0.0, 300.0)


def sensitivities(kind, lam1, temp_c):
    """Return (cut angle, d(dk)/dT [1/m/K], d(dk)/d(tilt) [1/m/rad]) at phase matching."""
    f, cut = (
        (dk_shg, pm_angle_shg(lam1, temp_c)) if kind == "shg" else (dk_thg, pm_angle_thg(lam1, temp_c))
    )
    d_t = jax.grad(lambda t: f(lam1, cut, t))(float(temp_c))
    d_a = jax.grad(lambda a: f(lam1, cut, float(temp_c), a))(0.0)
    return cut, float(d_t), float(d_a)


def walkoff_2w(kind, lam1, cut, temp_c=T_REF_C):
    """Walk-off angle [rad] of the 2w e-wave (the only e-wave in either stage)."""
    nx2, ny2, nz2 = indices(lam1 / 2, temp_c)
    other = nx2 if kind == "shg" else nz2
    n = 1.0 / jnp.sqrt((jnp.cos(cut) / ny2) ** 2 + (jnp.sin(cut) / other) ** 2)
    return jnp.arctan(0.5 * n**2 * (1 / other**2 - 1 / ny2**2) * jnp.sin(2 * cut))
