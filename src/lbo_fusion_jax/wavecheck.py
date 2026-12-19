"""Full-wave check of the ray model on one line through the beam (critical direction y, plus z).

Split-step Fourier solution with diffraction, walk-off, the plate as a real phase screen on the
beam, free-space gaps between the crystals and the local thermal index of every wave. It shares
only the material data with the ray model: there is no local-angle assumption here.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .conversion import C0, EPS0, shg, thg
from .materials import indices
from .phasematch import _kz_extraordinary, _kz_ordinary, dk_shg


def _index_e(n0, n90, cut):
    return 1 / np.sqrt((np.cos(cut) / n0) ** 2 + (np.sin(cut) / n90) ** 2)


def _waves(kind, lam1, cut, t0, temp, s):
    """Per wave: (kz(s) array, thermal index change(z, y), reference index)."""
    n = lambda m, t: [np.asarray(v) for v in indices(lam1 / m, t)]
    e_wave = 3 if kind == "thg1" else 2  # the harmonic polarised in the critical plane
    o, e = (0, 2) if kind == "thg" else (2, 0)  # axis of the ordinary waves; second axis of that plane
    out = []
    for m in (1, 2) if kind == "shg" else (1, 2, 3):
        a, b = n(m, t0), n(m, temp)
        tilt = jnp.arcsin(jnp.clip(s[m], -0.5, 0.5))
        if m == e_wave:
            kz = _kz_extraordinary(lam1 / m, a[1], a[e], cut, tilt)
            out.append((kz, _index_e(b[1], b[e], cut) - _index_e(a[1], a[e], cut), _index_e(a[1], a[e], cut)))
        else:
            out.append((_kz_ordinary(lam1 / m, a[o], tilt), b[o] - a[o], a[o]))
    return out


@partial(jax.jit, static_argnames=("kind",))
def _march(kind, fields, lin, therm, g, alpha, dz):
    half = [jnp.exp(0.5j * dz * k) for k in lin]

    def rhs(f):
        if kind == "shg":
            return [1j * g[0] * f[1] * jnp.conj(f[0]), 1j * g[1] * f[0] ** 2]
        return [1j * g[0] * f[2] * jnp.conj(f[1]), 1j * g[1] * f[2] * jnp.conj(f[0]), 1j * g[2] * f[0] * f[1]]

    prop = lambda f: [jnp.fft.ifft(h * jnp.fft.fft(u)) for h, u in zip(half, f)]
    add = lambda f, k, c: [u + c * v for u, v in zip(f, k)]

    def step(f, th):
        f = prop(f)
        k1 = rhs(f)
        k2 = rhs(add(f, k1, dz / 2))
        k3 = rhs(add(f, k2, dz / 2))
        k4 = rhs(add(f, k3, dz))
        f = [u + dz / 6 * (a + 2 * b + 2 * c + d) for u, a, b, c, d in zip(f, k1, k2, k3, k4)]
        f = [u * jnp.exp(1j * p * dz - 0.5 * al * dz) for u, p, al in zip(f, th, alpha)]
        return prop(f), None

    out, _ = jax.lax.scan(step, fields, therm)
    return out


def line_efficiency(solver, r, ny=16384, nz=96, gap=0.0, x_index=None, full=False):
    """3w/1w line energy ratio for a solved state `r` of tile.Solver. Returns (ray model, full wave)."""
    c, lam, mat = solver.c, solver.lam, solver.c.mat
    if c.tripler_dkdt is not None or c.split is not None or solver.crossed:
        raise NotImplementedError("the full-wave check covers no forced tripler slope, split input or crossed crystals")
    ix = c.n // 2 if x_index is None else x_index
    half = c.aperture / 2
    y = ((np.arange(ny) + 0.5) / ny * 2 - 1) * half * 1.2
    dy = y[1] - y[0]
    ky = 2 * np.pi * np.fft.fftfreq(ny, dy)
    yi = solver.y
    lift = lambda a: np.interp(y, yi, a)
    up = lambda t, n: np.stack([np.interp((np.arange(n) + 0.5) / n, (np.arange(c.nz) + 0.5) / c.nz, t[:, j]) for j in range(c.n)], 1)
    ts = np.stack([lift(v) for v in up(r["t_shg"][:, :, ix], nz)])
    tt = np.stack([lift(v) for v in up(r["t_thg"][:, :, ix], nz)])
    f = solver.flip
    d1 = lift(f * r["plate"][0][:, ix])  # lab-frame plate tilt at the doubler
    d2 = lift(r["plate"][1][:, ix])
    off_s = float((r["tilt_shg"] - r["plate"][0]).mean()) if np.ndim(r["tilt_shg"]) else r["tilt_shg"]
    off_t = float((r["tilt_thg"] - r["plate"][1]).mean()) if np.ndim(r["tilt_thg"]) else r["tilt_thg"]
    k0 = 2 * np.pi / lam
    phase = lambda d: k0 * np.cumsum(np.sin(d)) * dy
    prof = np.stack([lift(v) for v in solver.i[:, :, ix]])
    prof *= (np.abs(y) < half)

    # full wave
    s = {m: f * ky / (m * k0) + np.sin(off_s) for m in (1, 2)}
    w = _waves("shg", lam, solver.cs, c.t0, c.t0 + ts, s)
    k1, k2 = (float(v[0][0]) for v in w)
    n1, n2 = w[0][2], w[1][2]
    d = mat.d32 * np.cos(solver.cs)
    g = [2 * k0 * d / n1, 2 * k0 * d / n2]
    a1 = np.sqrt(prof / (2 * n1 * EPS0 * C0)) * np.exp(1j * phase(d1))
    # remove the mean ray drift from crystal rotation: it only shifts the picture
    slope = lambda kz, m: float((kz[1] - kz[-1]) / (ky[1] - ky[-1]))
    drift = slope(w[0][0], 1)
    lin = [np.asarray(v[0]) - m * k1 - drift * ky for m, v in zip((1, 2), w)]
    th = [jnp.asarray(2 * np.pi * m / lam * v[1]) for m, v in zip((1, 2), w)]
    out = _march("shg", [jnp.asarray(a1), jnp.zeros_like(a1)], [jnp.asarray(v) for v in lin], list(th), g,
                 (mat.alpha_1w, mat.alpha_2w), c.l_shg / nz)
    inten = [2 * n * EPS0 * C0 * np.abs(np.asarray(u)) ** 2 for n, u in zip((n1, n2), out)]
    ph = [np.exp(1j * np.angle(np.asarray(u))) for u in out]
    s = {m: ky / (m * k0) + np.sin(off_t) for m in (1, 2, 3)}
    w = _waves(c.tripler, lam, solver.ct, solver.t0t, solver.t0t + tt, s)
    n = [v[2] for v in w]
    K = [float(v[0][0]) for v in w]
    drift = slope(w[0][0], 1)
    lin = [np.asarray(v[0]) - q - drift * ky for v, q in zip(w, (K[0], K[1], K[0] + K[1]))]
    th = [jnp.asarray(2 * np.pi * m / lam * v[1]) for m, v in zip((1, 2, 3), w)]
    start = []
    for m, u, q, nn in zip((1, 2), inten, ph, n):
        e = np.sqrt(u / (2 * nn * EPS0 * C0)) * q
        if gap:
            e = np.fft.ifft(np.fft.fft(e) * np.exp(-1j * ky**2 / (2 * m * k0) * gap))
        start.append(jnp.asarray(e * np.exp(1j * m * phase(d2 - d1))))
    d = (mat.d32 if c.tripler == "thg1" else mat.d31) * np.cos(solver.ct)
    g = [2 * m * k0 * d / nn for m, nn in zip((1, 2, 3), n)]
    out = _march("thg", start + [jnp.zeros_like(start[0])], [jnp.asarray(v) for v in lin], list(th), g,
                 (mat.alpha_1w, mat.alpha_2w, mat.alpha_3w), c.l_thg / nz)
    wave = float((2 * n[2] * EPS0 * C0 * np.abs(np.asarray(out[2])) ** 2).sum() / prof.sum())

    # beam quality of the 3w output: peak focal intensity relative to a flat wavefront
    def strehl(phi):
        u = np.asarray(out[2]) * np.exp(-1j * phi)
        peak = np.abs(np.fft.fft(u, 4 * ny, axis=-1)).max(-1) ** 2  # any pure tilt is free
        return float(peak.sum() / (np.abs(u).sum(-1) ** 2).sum())

    quality = dict(raw=strehl(0.0), conjugate_plate=strehl(3 * phase(d2)), plate_waves_1w=float(np.ptp(phase(d2))) / 2 / np.pi)

    # ray model on the same line
    pick = lambda a: a[:, :, ix][:, None, :]
    tls = np.broadcast_to(r["tilt_shg"], (c.n, c.n))[:, ix]
    tlt = np.broadcast_to(r["tilt_thg"], (c.n, c.n))[:, ix]
    one = np.ones((1, c.nt, 1))
    i0 = solver.i[:, :, ix]
    (i1, i2), _ = shg(i0, dk_shg(lam, solver.cs, c.t0 + pick(r["t_shg"]), tls) * one, c.l_shg, lam, solver.cs, mat)
    o, _ = thg(i1, i2, solver.dk_t(lam, solver.ct, solver.t0t + pick(r["t_thg"]), tlt) * one, c.l_thg, lam, solver.ct, mat, c.tripler)
    ray = float(o[2].sum() / i0.sum())
    return (ray, wave, quality) if full else (ray, wave)

