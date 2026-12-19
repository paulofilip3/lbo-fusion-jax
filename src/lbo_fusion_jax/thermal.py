"""Steady-state anisotropic heat conduction in a rectangular crystal (finite volumes, sparse direct).

Array order is (z, y, x). x: non-critical direction, y: critical direction, z: beam direction.
Off-diagonal conductivity terms from the crystal cut are neglected.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .materials import DEFAULT, LBO

RHO_CP = 2470.0 * 1060.0  # J/m^3/K (vendor data: 2.47 g/cm^3, 1.06 J/g/K)


def lab_conductivity(kind, cut, mat: LBO = DEFAULT):
    """(k_z, k_y, k_x) in the lab frame for a given stage."""
    kx, ky, kz = mat.k_xyz
    c, s = np.cos(cut) ** 2, np.sin(cut) ** 2
    if kind in ("shg", "thg1"):  # beam in XY at phi from X; non-critical axis = Z
        return kx * c + ky * s, kx * s + ky * c, kz
    return kz * c + ky * s, kz * s + ky * c, kx  # beam in YZ at theta from Z; non-critical = X


def _films(h_edge, h_face):
    """Film coefficients for the (z, y, x) pairs of surfaces. h_edge: one value, or (y sides, x sides)."""
    hy, hx = (h_edge if np.ndim(h_edge) else (h_edge, h_edge))
    return float(h_face), float(hy), float(hx)


@lru_cache(maxsize=32)
def _factor(shape, size, k, films):
    ops, d = [], [s / n for s, n in zip(size, shape)]
    for n, dx, kk, h in zip(shape, d, k, films):
        main = np.full(n, 2 * kk / dx**2)
        g = 1 / (1 / h + dx / (2 * kk)) / dx if h > 0 else 0.0  # film + half cell in series
        main[[0, -1]] = kk / dx**2 + g
        off = np.full(n - 1, -kk / dx**2)
        ops.append(sp.diags([off, main, off], [-1, 0, 1]))
    i = [sp.identity(n) for n in shape]
    a = (
        sp.kron(sp.kron(ops[0], i[1]), i[2])
        + sp.kron(sp.kron(i[0], ops[1]), i[2])
        + sp.kron(sp.kron(i[0], i[1]), ops[2])
    )
    return splu(a.tocsc())


def steady(q, size, k, h_edge=5000.0, h_face=0.0):
    """Temperature rise [K] above the coolant for heat q(z, y, x) [W/m^3], size = (Lz, Ly, Lx) [m].

    h_edge: film coefficient of the holder, or a pair (sides across y, sides across x); 0 = insulated.
    """
    q = np.asarray(q, float)
    lu = _factor(q.shape, tuple(map(float, size)), tuple(map(float, k)), _films(h_edge, h_face))
    return lu.solve(q.ravel()).reshape(q.shape)


def sink_source(shape, size, k, h_edge, h_face, edge=(0.0, 0.0, 0.0, 0.0), face=0.0):
    """Heat source [W/m^3] equivalent to sinks that are not at the reference temperature.

    edge: temperature offsets [K] of the holder on the -y, +y, -x, +x sides (a locally heated frame).
    face: offset [K] of the gas on both faces (negative when room air is cooler than the holder).
    Add the result to q in `steady`; the rise is then still measured from the reference temperature.
    """
    q = np.zeros(shape)
    d = [s / n for s, n in zip(size, shape)]
    g = [1 / (1 / h + dx / (2 * kk)) / dx if h > 0 else 0.0 for dx, kk, h in zip(d, k, _films(h_edge, h_face))]
    q[0] += g[0] * face
    q[-1] += g[0] * face
    q[:, 0] += g[1] * edge[0]
    q[:, -1] += g[1] * edge[1]
    q[:, :, 0] += g[2] * edge[2]
    q[:, :, -1] += g[2] * edge[3]
    return q


def time_constant(size, k, h_edge=5000.0, h_face=0.0):
    """Slowest thermal relaxation time [s] (fundamental mode, separable)."""
    from scipy.optimize import brentq

    rate = 0.0
    for L, kk, h in zip(size, k, _films(h_edge, h_face)):
        if h > 0:
            b = brentq(lambda u: u * np.tan(u) - h * L / 2 / kk, 1e-9, np.pi / 2 - 1e-9)
            rate += kk * (2 * b / L) ** 2
    return RHO_CP / rate
