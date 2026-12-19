"""Coupled-wave conversion, solved independently for every ray (x, y) and time slice.

Valid when diffraction and walk-off over the crystal are small compared with the beam
(about 0.2 mm walk-off on cm-scale beams); `wavecheck.py` tests this against a full-wave solver.
Field convention: I = 2 n eps0 c |A|^2 (Boyd, Nonlinear Optics).
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from .materials import C0, DEFAULT, EPS0, LBO, indices

TWO_PI = 2 * jnp.pi


def _amp(intensity, n):
    return jnp.sqrt(jnp.maximum(intensity, 0.0) / (2 * n * EPS0 * C0)).astype(complex)


def _inten(a, n):
    return 2 * n * EPS0 * C0 * jnp.abs(a) ** 2


def _rk4(rhs, fields, dk_z, dz):
    """March `fields` through crystal slices. dk_z has shape (nz, ...)."""

    def step(carry, dk):
        f, psi = carry
        k1 = rhs(f, psi)
        mid = psi + 0.5 * dk * dz
        k2 = rhs([u + 0.5 * dz * v for u, v in zip(f, k1)], mid)
        k3 = rhs([u + 0.5 * dz * v for u, v in zip(f, k2)], mid)
        end = psi + dk * dz
        k4 = rhs([u + dz * v for u, v in zip(f, k3)], end)
        new = [u + dz / 6 * (a + 2 * b + 2 * c + d) for u, a, b, c, d in zip(f, k1, k2, k3, k4)]
        return (new, end), new

    (out, _), hist = jax.lax.scan(step, (fields, jnp.zeros_like(dk_z[0])), dk_z)
    return out, hist


def _cell_mean(start, hist, n):
    """Mean intensity in each slice (trapezoid) from the entry field and the per-slice exit fields."""
    i = jnp.concatenate([_inten(start, n)[None], _inten(hist, n)])
    return 0.5 * (i[:-1] + i[1:])


@partial(jax.jit, static_argnames=("mat",))
def shg(i1, dk_z, length, lam1, cut, mat: LBO = DEFAULT):
    """Type-I SHG. Returns exit (I1, I2) and their mean values in each slice [W/m^2]."""
    n1 = indices(lam1)[2]
    n2 = n1
    w1 = TWO_PI * C0 / lam1
    d = mat.d32 * jnp.cos(cut)
    g = 2 * w1 * d / (n1 * C0)

    def rhs(f, psi):
        a1, a2 = f
        return [
            1j * g * a2 * jnp.conj(a1) * jnp.exp(-1j * psi) - 0.5 * mat.alpha_1w * a1,
            1j * g * a1 * a1 * jnp.exp(1j * psi) - 0.5 * mat.alpha_2w * a2,
        ]

    i1, dk_z = jnp.asarray(i1), jnp.asarray(dk_z)
    a1 = _amp(i1, n1) * jnp.ones(dk_z.shape[1:])
    f0 = [a1, jnp.zeros_like(a1)]
    out, h = _rk4(rhs, f0, dk_z, length / dk_z.shape[0])
    return (_inten(out[0], n1), _inten(out[1], n2)), tuple(_cell_mean(a, b, n) for a, b, n in zip(f0, h, (n1, n2)))


@partial(jax.jit, static_argnames=("mat", "kind"))
def thg(i1, i2, dk_z, length, lam1, cut, mat: LBO = DEFAULT, kind="thg"):
    """Sum-frequency stage. Returns exit (I1, I2, I3) and their mean values in each slice [W/m^2].

    kind "thg": Type II in the YZ plane. kind "thg1": Type I in the XY plane (d32, as in the doubler).
    """
    if kind == "thg1":
        n1, n2 = indices(lam1)[2], indices(lam1 / 2)[2]
        n3 = (n1 + 2 * n2) / 3  # phase-matching condition
        d = mat.d32 * jnp.cos(cut)
    else:
        n1 = indices(lam1)[0]
        n3 = indices(lam1 / 3)[0]
        n2 = (3 * n3 - n1) / 2  # phase-matching condition
        d = mat.d31 * jnp.cos(cut)
    w1 = TWO_PI * C0 / lam1
    g1, g2, g3 = (2 * m * w1 * d / (n * C0) for m, n in ((1, n1), (2, n2), (3, n3)))

    def rhs(f, psi):
        a1, a2, a3 = f
        e = jnp.exp(1j * psi)
        return [
            1j * g1 * a3 * jnp.conj(a2) * jnp.conj(e) - 0.5 * mat.alpha_1w * a1,
            1j * g2 * a3 * jnp.conj(a1) * jnp.conj(e) - 0.5 * mat.alpha_2w * a2,
            1j * g3 * a1 * a2 * e - 0.5 * mat.alpha_3w * a3,
        ]

    one = jnp.ones(jnp.asarray(dk_z).shape[1:])
    f0 = [_amp(i1, n1) * one, _amp(i2, n2) * one, jnp.zeros(one.shape, complex)]
    out, h = _rk4(rhs, f0, jnp.asarray(dk_z), length / dk_z.shape[0])
    ns = (n1, n2, n3)
    return tuple(_inten(a, n) for a, n in zip(out, ns)), tuple(_cell_mean(a, b, n) for a, b, n in zip(f0, h, ns))
