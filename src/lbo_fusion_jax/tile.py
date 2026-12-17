"""One LBO tile pair (doubler + tripler) under average-power load.

The thermal state and the conversion are solved self-consistently. Operating modes:
  fixed   - crystals stay at their cold phase-matching angles
  retune  - each crystal's angle is re-optimised (what operators do today)
  plate   - retune plus one static phase plate before the doubler, shared by both crystals
  two_plates - as above with a second plate between the crystals, so each has its own profile

Plate rule: the local tilt that cancels a local temperature error dT is
  tilt(x, y) = -(d(dk)/dT / d(dk)/d(tilt)) * dT(x, y),
and the plate phase is k1 * integral(tilt dy). 2w inherits twice the 1w phase, so both colours keep
the same ray direction and one plate acts on both crystals. The crystals are oriented so that the
two required tilts have the same sign.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from .beam import Beam
from .conversion import shg, thg
from .materials import DEFAULT, LBO
from .exact import out_of_plane_coefficient
from .phasematch import dk_shg, dk_thg, sensitivities
from .thermal import lab_conductivity, steady


@dataclass(frozen=True)
class Tile:
    beam: Beam = field(default_factory=lambda: Beam(86.5, 49e-3, 49e-3, 10e-9, 10, 10))
    aperture: float = 60e-3
    l_shg: float = 13e-3
    l_thg: float = 12e-3
    t0: float = 30.0
    mat: LBO = DEFAULT
    h_edge: float = 5000.0  # conductive mount [W/m^2/K]
    h_face: float = 10.0  # 10 = still air; ~100-500 = forced gas [W/m^2/K]
    n: int = 20
    nt: int = 12
    nz: int = 12


class Solver:
    def __init__(self, tile: Tile):
        self.c = c = tile
        half = c.aperture / 2
        self.x, self.y, self.t, self.i, self.da, self.dt = c.beam.sample(c.n, c.n, c.nt, half_x=half, half_y=half)
        lam = self.lam = c.beam.lam1
        self.cs, self.at_s, self.aa_s = sensitivities("shg", lam, c.t0)
        self.ct, self.at_t, self.aa_t = sensitivities("thg", lam, c.t0)
        self.cx_s = out_of_plane_coefficient("shg", lam, self.cs, c.t0)
        self.cx_t = out_of_plane_coefficient("thg", lam, self.ct, c.t0)
        self.ks = lab_conductivity("shg", self.cs, c.mat)
        self.kt = lab_conductivity("thg", self.ct, c.mat)
        self.gain_s = -self.at_s / self.aa_s  # tilt per kelvin
        self.gain_t = -self.at_t / self.aa_t
        self.flip = np.sign(self.gain_s * self.gain_t)  # doubler rotated by 180 deg about the beam

    def cross_tilt(self, tilt):
        """Tilt along x that a plate with y-tilt map `tilt` unavoidably has (its phase is a potential)."""
        if np.ndim(tilt) == 0:
            return 0.0
        dy = self.y[1] - self.y[0]
        pot = np.cumsum(tilt, 0) * dy - 0.5 * tilt * dy
        pot = pot - 0.5 * (pot[self.c.n // 2 - 1] + pot[self.c.n // 2])
        return np.gradient(pot, self.x, axis=1)

    def convert(self, ts, tt, tilt_s, tilt_t, scale=1.0):
        """Energies and mean heating profiles. ts/tt: temperature [degC] (nz,n,n); tilts (n,n)."""
        c, m = self.c, self.c.mat
        ks = dk_shg(self.lam, self.cs, ts, np.broadcast_to(tilt_s, ts.shape))
        ks = (ks + self.cx_s * self.cross_tilt(tilt_s) ** 2)[:, None]
        (i1, i2), hs = shg(self.i * scale, ks * np.ones((1, c.nt, 1, 1)), c.l_shg, self.lam, self.cs, m)
        kt = dk_thg(self.lam, self.ct, tt, np.broadcast_to(tilt_t, tt.shape))
        kt = (kt + self.cx_t * self.cross_tilt(tilt_t) ** 2)[:, None]
        (o1, o2, o3), ht = thg(i1, i2, kt * np.ones((1, c.nt, 1, 1)), c.l_thg, self.lam, self.ct, m)
        fl = lambda h: np.asarray(h.sum(1)) * self.dt  # fluence (nz, n, n)
        qs = m.alpha_1w * fl(hs[0]) + m.alpha_2w * fl(hs[1])
        qt = m.alpha_1w * fl(ht[0]) + m.alpha_2w * fl(ht[1]) + m.alpha_3w * fl(ht[2])
        e3 = float(o3.sum()) * self.da * self.dt
        return e3, qs, qt, np.asarray(o3.sum(0)) * self.dt

    def temps(self, qs, qt, rep):
        c = self.c
        a = c.aperture
        rs = steady(qs * rep, (c.l_shg, a, a), self.ks, c.h_edge, c.h_face)
        rt = steady(qt * rep, (c.l_thg, a, a), self.kt, c.h_edge, c.h_face)
        return rs, rt

    def weight(self):
        w = self.i.sum(0)
        return w / w.sum()

    def run(self, rep, mode="retune", plate=None, iters=4, adapt_angles=True):
        """Self-consistent state at `rep` Hz. Efficiency is E3 / E1 inside the crystals.

        plate: (tilt_shg, tilt_thg) maps of a given static design; None = design it for this load.
        """
        c, w = self.c, self.weight()
        a0 = self.cold_detuning()
        cold = np.full((c.nz, c.n, c.n), c.t0)
        d0 = (0.0, 0.0) if plate is None else plate  # with a given plate, start from the cold state with it
        _, qs, qt, _ = self.convert(cold, cold, a0 + d0[0], d0[1])
        designed = plate is None and mode in ("plate", "two_plates")
        n_par = 0 if mode == "fixed" or not adapt_angles else 2
        if designed:
            n_par += 1 if mode == "plate" else 2
        u = np.array([a0 * 1e4, 0.0, 0.5 if mode == "plate" else 1.0, 1.0])[:n_par]
        zero = np.zeros((c.n, c.n))
        for _ in range(iters):
            rs, rt = self.temps(qs, qt, rep)
            ms, mt = rs.mean(0), rt.mean(0)
            us, ut = self.gain_s * (w * ms).sum(), self.gain_t * (w * mt).sum()
            ps, pt = self.gain_s * ms - us, self.gain_t * mt - ut

            def tilts(u):
                if n_par == 0:
                    base = (a0, 0.0)
                else:
                    base = (us + u[0] * 1e-4, ut + u[1] * 1e-4)
                if plate is not None:
                    d = plate
                elif mode == "plate":
                    d = (self.flip * u[2] * pt, u[2] * pt)
                elif mode == "two_plates":
                    d = (u[2] * ps, u[3] * pt)
                else:
                    d = (zero, zero)
                return (base[0] + d[0], base[1] + d[1]), d

            def loss(u):
                return -self.convert(c.t0 + rs, c.t0 + rt, *tilts(u)[0])[0]

            if n_par:
                simplex = np.vstack([u] + [u + d for d in np.diag([2.0, 2.0, 0.25, 0.25][:n_par])])
                u = minimize(loss, u, method="Nelder-Mead", options=dict(
                    initial_simplex=simplex, xatol=1e-2, fatol=1e-3, maxiter=60 * n_par)).x
            (ts, tt), d = tilts(u)
            e3, qs, qt, f3 = self.convert(c.t0 + rs, c.t0 + rt, ts, tt)
        a2 = c.aperture**2
        return dict(
            rep=rep, mode=mode, eff=e3 / c.beam.energy, param=u, plate=d,
            power=c.beam.energy * rep, heat_shg=float(qs.mean() * c.l_shg * a2 * rep),
            heat_thg=float(qt.mean() * c.l_thg * a2 * rep), rise_shg=float(rs.max()), rise_thg=float(rt.max()),
            tilt_shg=ts, tilt_thg=tt, t_shg=rs, t_thg=rt, f3=f3,
        )

    def cold_detuning(self):
        if not hasattr(self, "_a0"):
            cold = np.full((self.c.nz, self.c.n, self.c.n), self.c.t0)
            g = np.linspace(0, 2.5e-3, 26)
            e = [self.convert(cold, cold, a, 0.0)[0] for a in g]
            b = g[int(np.argmax(e))]
            r = minimize_scalar(lambda a: -self.convert(cold, cold, a, 0.0)[0], bounds=(max(b - 1e-4, 0), b + 1e-4), method="bounded")
            self._a0 = float(r.x)
            self.cold_eff = -r.fun / self.c.beam.energy
        return self._a0


def with_absorption(tile: Tile, alpha_3w):
    return replace(tile, mat=replace(tile.mat, alpha_3w=alpha_3w))
