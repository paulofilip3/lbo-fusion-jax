"""One LBO tile pair (doubler + tripler) under average-power load.

The thermal state and the conversion are solved self-consistently. Operating modes:
  fixed   - crystals stay at their cold phase-matching angles
  retune  - each crystal's angle is re-optimised (what operators do today)
  plate   - retune plus one static wavefront-shaping optic before the doubler, shared by both crystals
            (its tilt map is the best mix of the two crystals' own maps)
  two_plates - as above with a second plate between the crystals, so each has its own profile

With `Tile.crossed` (Type-I tripler only) the tripler's sensitive direction lies along lab x, across the
doubler's. All tripler maps are then kept in the tripler's own frame (rows along its sensitive direction),
which is the lab frame transposed. One plate then gives the doubler its slope along y and the tripler
its slope along x; the plate is the least-squares surface for the two wanted slope maps.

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
from . import stress as st
from .materials import DEFAULT, LBO, indices
from .exact import out_of_plane_coefficient
from .phasematch import DK, dk_shg, sensitivities
from .prescribe import wavefront
from .thermal import lab_conductivity, sink_source, steady


@dataclass(frozen=True)
class Mechanics:
    """Elastic data in the optical frame (X, Y, Z). See docs/SOURCES.md for the values used.

    c: 6x6 stiffness [Pa]. alpha: thermal expansion along X, Y, Z [1/K].
    piezo: 6x6 piezo-optic matrix [1/Pa] or None when unknown (then stress changes no index).
    tuning_shg, tuning_thg: measured d(dk)/d(stress) [1/m/Pa] for tensile stress along X, Y, Z, in
    this code's sign convention for dk (heating the doubler raises dk). None = no data.
    plate_knows: whether plates are designed from the full mismatch map or from temperature alone.
    """

    c: tuple
    alpha: tuple[float, float, float]
    piezo: tuple | None = None
    tuning_shg: tuple[float, float, float] | None = None
    tuning_thg: tuple[float, float, float] | None = None
    plate_knows: bool = True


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
    mech: Mechanics | None = None
    # None = free-form plate. 1 = tilt linear in x, y (a quadratic wavefront: focus and astigmatism).
    # 2 = tilt quadratic in x, y (a cubic wavefront).
    plate_order: int | None = None
    edge_shg: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # doubler holder offsets -y, +y, -x, +x [K]
    # "thg" = Type II in YZ (the usual cut). "thg1" = Type I in XY: both inputs polarised along Z, which
    # needs a rotator between the crystals. Its losses and its own heating are not modelled.
    tripler: str = "thg"
    # If set, the tripler's first-order thermal sensitivity d(dk)/dT is moved to this value [1/m/K],
    # to test thermo-optic data other than the built-in dispersion model.
    tripler_dkdt: float | None = None
    # Type-I tripler without a rotator: only this fraction of the 1w energy is polarised for the doubler.
    # The rest crosses the doubler unconverted and is the tripler's 1w input; what the doubler leaves of
    # its own share is then wasted. None = a rotator turns the doubler's leftover 1w instead.
    split: float | None = None
    # Type-I tripler: True = its sensitive direction is across the doubler's (a half-wave plate that
    # turns 1w, or the split scheme, which allows nothing else). False = parallel (a half-wave plate
    # that turns 2w). None = True with `split`, otherwise False.
    crossed: bool | None = None
    # Film coefficient of the two holder sides that bound the non-critical direction of each crystal
    # [W/m^2/K]; None = h_edge. 0 makes the heat leave along the critical direction only.
    h_side: float | None = None
    # Holder temperature of the tripler [degC]; None = t0. Its cut is phase matched at this temperature.
    # When set, plates are designed from the tripler's full temperature curve instead of its slope,
    # so a value equal to t0 designs slightly different plates than None does.
    t0_thg: float | None = None
    # Fractional change of h_face from the centre to the edge of the aperture, along (y, x). Free
    # convection on an upright face is stronger at the bottom; (0.15, 0) puts that along the doubler's
    # sensitive direction.
    face_gradient: tuple[float, float] = (0.0, 0.0)
    # True = the surroundings of each crystal are set so that its beam-weighted mean temperature stays
    # at the design value, whatever the load. The mean rises taken out are kept in `Solver.mean_rise`.
    track_mean: bool = False


class Solver:
    def __init__(self, tile: Tile):
        self.c = c = tile
        half = c.aperture / 2
        self.x, self.y, self.t, self.i, self.da, self.dt = c.beam.sample(c.n, c.n, c.nt, half_x=half, half_y=half)
        lam = self.lam = c.beam.lam1
        self.cs, self.at_s, self.aa_s = sensitivities("shg", lam, c.t0)
        self.t0t = c.t0 if c.t0_thg is None else c.t0_thg
        self.ct, self.at_t, self.aa_t = sensitivities(c.tripler, lam, self.t0t)
        self.dk_t = DK[c.tripler]
        if c.split is not None and c.tripler != "thg1":
            raise ValueError("split applies to the Type-I tripler only")
        self.crossed = c.split is not None if c.crossed is None else c.crossed
        if self.crossed and c.tripler != "thg1":
            raise ValueError("crossed applies to the Type-I tripler only: Type II fixes the planes parallel")
        if c.split is not None and not self.crossed:
            raise ValueError("the split scheme has crossed sensitive directions")
        self.he = c.h_edge if c.h_side is None else (c.h_edge, c.h_side)
        self.at_extra = 0.0 if c.tripler_dkdt is None else c.tripler_dkdt - self.at_t
        self.at_t += self.at_extra
        self.cx_s = out_of_plane_coefficient("shg", lam, self.cs, c.t0)
        self.cx_t = out_of_plane_coefficient(c.tripler, lam, self.ct, self.t0t)
        self.ks = lab_conductivity("shg", self.cs, c.mat)
        self.kt = lab_conductivity(c.tripler, self.ct, c.mat)
        self.gain_s = -self.at_s / self.aa_s  # tilt per kelvin
        self.gain_t = -self.at_t / self.aa_t
        # Doubler rotated by 180 deg about the beam when the two tilt-per-kelvin gains differ in sign.
        self.flip = -1.0 if self.gain_s * self.gain_t < 0 else 1.0
        ex, ey, ez = np.eye(3)
        self.axes = {}  # lab x, y, z written in the crystal frame (same as exact.dk)
        for kind, cut in (("shg", self.cs), ("thg", self.ct)):
            co, si = np.cos(cut), np.sin(cut)
            self.axes[kind] = (
                np.array([ez, -si * ex + co * ey, co * ex + si * ey]) if kind == "shg" or c.tripler == "thg1"
                else np.array([ex, co * ey - si * ez, si * ey + co * ez])
            )

    def mechanics(self, rise, kind):
        """Mechanical terms for one crystal: (rot, slope, dk_piezo, peak tensile stress [Pa])."""
        c, me = self.c, self.c.mech
        ax, cut = self.axes[kind], (self.cs if kind == "shg" else self.ct)
        length = c.l_shg if kind == "shg" else c.l_thg
        alpha = st.rotate_rank2(me.alpha, ax)
        m = st.mesh(rise.shape, (length, c.aperture, c.aperture), st.rotate_stiffness(np.array(me.c), ax))
        u = m.solve(rise, alpha)
        rot, slope = st.optics_terms(m, u)
        sig = m.stress(u, rise, alpha)
        dkp = np.zeros_like(rise)
        if me.piezo is not None and kind == "thg" and c.tripler != "thg":
            raise NotImplementedError("piezo-optic terms are written for the Type-II tripler only")
        if me.piezo is not None:
            db = sig @ st.rotate_piezooptic(np.array(me.piezo), ax).T  # change of 1/n^2, Voigt, lab frame
            k1 = 2 * np.pi / self.lam
            if kind == "shg":  # 1w along lab x, 2w along lab y, equal indices at phase matching
                n = float(indices(self.lam, c.t0)[2])
                dkp = 2 * k1 * (-0.5 * n**3) * (db[..., 0] - db[..., 1])
            else:  # 1w and 3w along lab x, 2w along lab y
                n1, n3 = float(indices(self.lam, self.t0t)[0]), float(indices(self.lam / 3, self.t0t)[0])
                n2 = (3 * n3 - n1) / 2  # phase matching
                dkp = k1 * (-0.5) * (n1**3 * db[..., 0] + 2 * n2**3 * db[..., 1] - 3 * n3**3 * db[..., 0])
        tuning = me.tuning_shg if kind == "shg" else me.tuning_thg
        if tuning is not None:
            dkp = dkp + st.crystal_normal_stress(sig, ax) @ np.array(tuning)
        return rot, slope, dkp, float(st.principal_max(sig).max())

    def smooth(self, tilt, weight=None):
        """Beam-weighted least-squares fit of a tilt map by a polynomial of total degree `plate_order`."""
        order = self.c.plate_order
        if order is None:
            return tilt
        weight = self.weight() if weight is None else weight
        xx, yy = np.meshgrid(self.x / self.x.max(), self.y / self.y.max())
        basis = np.stack([xx**i * yy**j for i in range(order + 1) for j in range(order + 1 - i)], -1)
        sw = np.sqrt(weight)[..., None]
        coef = np.linalg.lstsq((basis * sw).reshape(-1, basis.shape[-1]), (tilt * sw[..., 0]).ravel(), rcond=None)[0]
        return basis @ coef

    def cross_tilt(self, tilt):
        """Tilt along x that a plate with y-tilt map `tilt` unavoidably has (its phase is a potential)."""
        if np.ndim(tilt) == 0:
            return 0.0
        return np.gradient(wavefront(tilt, self.y[1] - self.y[0]), self.x, axis=1)

    def convert(self, ts, tt, tilt_s, tilt_t, scale=1.0, mech=None, cross=(None, None)):
        """Energies and mean heating profiles. ts/tt: temperature [degC] (nz,n,n); tilts (n,n).

        mech: ((rot, slope, dk_piezo), (rot, slope, dk_piezo)) for doubler and tripler, or None.
        cross: tilt maps out of each crystal's critical plane; None = what a plate with that tilt map has.
        Tripler arrays are in the tripler's frame (see `Tile.crossed`); the returned 3w fluence is in the lab frame.
        """
        c, m = self.c, self.c.mat
        turn = (lambda v: v.swapaxes(-1, -2)) if self.crossed else (lambda v: v)
        xs, xt = (self.cross_tilt(t) if x is None else x for t, x in zip((tilt_s, tilt_t), cross))
        (rs_, ns_, ps_), (rt_, nt_, pt_) = mech or ((0.0, 0.0, 0.0),) * 2
        ks = dk_shg(self.lam, self.cs + rs_ + ns_, ts, np.broadcast_to(tilt_s - ns_, ts.shape)) + ps_
        ks = (ks + self.cx_s * xs**2)[:, None]
        f = 1.0 if c.split is None else c.split
        (i1, i2), hs = shg(self.i * scale * f, ks * np.ones((1, c.nt, 1, 1)), c.l_shg, self.lam, self.cs, m)
        spare = 0.0  # 1w fluence that crosses a crystal without taking part (n, n)
        if c.split is not None:
            spare, i1 = (np.asarray(v.sum(0)) * self.dt for v in (self.i * scale * (1 - f), i1))
            spare, i1 = (spare, turn(i1)), self.i * scale * (1 - f)
        i1, i2 = turn(i1), turn(i2)
        kt = self.dk_t(self.lam, self.ct + rt_ + nt_, tt, np.broadcast_to(tilt_t - nt_, tt.shape)) + pt_
        kt = (kt + self.at_extra * (tt - self.t0t) + self.cx_t * xt**2)[:, None]
        (o1, o2, o3), ht = thg(i1, i2, kt * np.ones((1, c.nt, 1, 1)), c.l_thg, self.lam, self.ct, m, c.tripler)
        fl = lambda h: np.asarray(h.sum(1)) * self.dt  # fluence (nz, n, n)
        qs = m.alpha_1w * fl(hs[0]) + m.alpha_2w * fl(hs[1])
        qt = m.alpha_1w * fl(ht[0]) + m.alpha_2w * fl(ht[1]) + m.alpha_3w * fl(ht[2])
        if c.split is not None:
            qs, qt = qs + m.alpha_1w * spare[0], qt + m.alpha_1w * spare[1]
        if m.beta_3w or m.gamma_3w:  # heat only; the extra attenuation of the 3w field is neglected
            qt = qt + m.beta_3w * fl(ht[2] ** 2) + m.gamma_3w * fl(ht[2] ** 3)
        e3 = float(o3.sum()) * self.da * self.dt
        return e3, qs, qt, turn(np.asarray(o3.sum(0))) * self.dt

    def shared_surface(self, ps, pt):
        """One plate for crossed crystals: optical-path maps whose slopes best match each wanted tilt map.

        ps: doubler tilt map (rows along y). pt: tripler tilt map in its own frame (rows along lab x).
        Returns (w_s, w_t): surfaces for (ps, nothing) and (nothing, pt); any mix a * w_s + b * w_t is the
        least-squares surface for (a * ps, b * pt). Errors are weighted by the beam and by each crystal's
        angular sensitivity times its length. With `plate_order` the surface is a polynomial of one
        degree more than the tilt maps.

        The slopes are matched half-way between grid points, as differences of neighbours. Matching them
        at the points themselves, as centred differences, leaves a surface free to alternate from point
        to point: the centred difference cannot see that, a real beam does.
        """
        c, n = self.c, self.c.n
        mid = lambda a, axis: 0.5 * (a.take(range(1, n), axis) + a.take(range(n - 1), axis))
        if not hasattr(self, "_grad"):
            order = c.plate_order
            if order is None:
                basis = np.eye(n * n).reshape(n * n, n, n)
            else:
                xx, yy = np.meshgrid(self.x / self.x.max(), self.y / self.y.max())
                basis = np.stack([xx**i * yy**j for i in range(order + 2) for j in range(order + 2 - i) if i + j])
            gy = np.diff(basis, axis=1) / (self.y[1] - self.y[0])
            gx = np.diff(basis, axis=2) / (self.x[1] - self.x[0])
            w = self.weight() + 1e-6 / n**2
            wy, wx = np.sqrt(mid(w, 0)).ravel() * abs(self.aa_s) * c.l_shg, np.sqrt(mid(w, 1)).ravel() * abs(self.aa_t) * c.l_thg
            a = np.concatenate([(gy.reshape(len(basis), -1) * wy).T, (gx.reshape(len(basis), -1) * wx).T])
            self._grad = basis, np.linalg.pinv(a, rcond=1e-8), wy, wx
        basis, inv, wy, wx = self._grad
        fit = lambda s, t: np.tensordot(inv @ np.concatenate([s, t]), basis, 1)
        return (fit(mid(ps, 0).ravel() * wy, np.zeros(len(wx))),
                fit(np.zeros(len(wy)), mid(pt.T, 1).ravel() * wx))

    def slopes(self, surface):
        """(doubler tilt, tripler tilt, doubler cross tilt, tripler cross tilt) of a plate before crossed crystals."""
        gy, gx = np.gradient(surface, self.y, axis=0), np.gradient(surface, self.x, axis=1)
        return gy, gx.T, gx, gy.T

    def temps(self, qs, qt, rep):
        c = self.c
        a = c.aperture
        qs = qs * rep
        if any(c.edge_shg):
            qs = qs + sink_source(qs.shape, (c.l_shg, a, a), self.ks, self.he, c.h_face, c.edge_shg)
        rs, rt = self._rise(qs, c.l_shg, self.ks), self._rise(qt * rep, c.l_thg, self.kt, self.crossed)
        if c.track_mean:
            w = self.weight()
            self.mean_rise = (float((w * rs.mean(0)).sum()), float(((w.T if self.crossed else w) * rt.mean(0)).sum()))
            rs, rt = rs - self.mean_rise[0], rt - self.mean_rise[1]
        return rs, rt

    def _rise(self, q, length, k, turned=False):
        c = self.c
        size = (length, c.aperture, c.aperture)
        r = steady(q, size, k, self.he, c.h_face)
        if any(c.face_gradient):  # uneven face film, as the heat it adds or removes in the outer layers
            gy, gx = c.face_gradient[::-1] if turned else c.face_gradient
            yy, xx = np.meshgrid(self.y / self.y.max(), self.x / self.x.max(), indexing="ij")
            dz = length / q.shape[0]
            film = lambda h: 1 / (1 / h + dz / (2 * k[0]))  # film and half a cell in series, as in `thermal`
            dg = film(c.h_face * (1 + gy * yy + gx * xx)) - film(c.h_face)
            for _ in range(60):
                extra = np.zeros_like(q)
                extra[0], extra[-1] = -dg * r[0] / dz, -dg * r[-1] / dz
                r, last = steady(q + extra, size, k, self.he, c.h_face), r
                if np.abs(r - last).max() < 1e-9 * np.abs(r).max():
                    break
        return r

    def weight(self):
        w = self.i.sum(0)
        return w / w.sum()

    def run(self, rep, mode="retune", plate=None, iters=4, adapt_angles=True, scale=1.0):
        """Self-consistent state at `rep` Hz. Efficiency is E3 / E1 inside the crystals.

        plate: (tilt_shg, tilt_thg) maps of a given static design, as returned under "plate" (with the
        two cross-tilt maps appended when the crystals are crossed); None = design it for this load.
        scale: pulse energy relative to the nominal beam.
        Tripler maps in the result are in the tripler's frame (see `Tile.crossed`); "f3" is in the lab frame.
        """
        c, w = self.c, self.weight()
        a0 = self.cold_detuning()
        cold, cold_t = (np.full((c.nz, c.n, c.n), t) for t in (c.t0, self.t0t))
        none = (None, None)
        d0 = (0.0, 0.0, *none) if plate is None else (*plate, *none)[:4]  # a given plate: start cold with it
        _, qs, qt, _ = self.convert(cold, cold_t, a0 + d0[0], d0[1], scale, cross=d0[2:])
        designed = plate is None and mode in ("plate", "two_plates")
        angles = mode != "fixed" and adapt_angles
        free = [i for i in range(4) if (angles if i < 2 else designed)]  # two angles, two plate strengths
        u = np.array([a0 * 1e4, 0.0, *((0.5, 0.0) if mode == "plate" and not self.crossed else (1.0, 1.0))])
        w_t = w.T if self.crossed else w  # beam weights in the tripler's frame
        zero = np.zeros((c.n, c.n))
        for _ in range(iters):
            rs, rt = self.temps(qs, qt, rep)
            ms, mt = rs.mean(0), rt.mean(0)
            # Tilt maps that would cancel each crystal's mismatch. The doubler's is linear in its rise; the
            # tripler's follows its full temperature curve, which matters where the linear term is small.
            need_s = self.gain_s * ms
            need_t = -np.asarray(self.dk_t(self.lam, self.ct, self.t0t + mt, 0.0) + self.at_extra * mt) / self.aa_t
            if c.t0_thg is None:
                need_t = self.gain_t * mt
            mech, peak = None, (0.0, 0.0)
            if c.mech is not None:
                a, b = self.mechanics(rs, "shg"), self.mechanics(rt, "thg")
                mech, peak = (a[:3], b[:3]), (a[3], b[3])
                if c.mech.plate_knows:  # the plate design also cancels the mechanical mismatch
                    for kind, (rot, slope, dkp) in (("shg", a[:3]), ("thg", b[:3])):
                        f, cut, t0, aa = (dk_shg, self.cs, c.t0, self.aa_s) if kind == "shg" else (self.dk_t, self.ct, self.t0t, self.aa_t)
                        d = f(self.lam, cut + rot + slope, t0, np.broadcast_to(-slope, rot.shape)) + dkp
                        extra = -np.asarray(d - f(self.lam, cut, t0, 0.0)).mean(0) / aa
                        need_s, need_t = (need_s + extra, need_t) if kind == "shg" else (need_s, need_t + extra)
            us, ut = (w * need_s).sum(), (w_t * need_t).sum()
            ps, pt = self.smooth(need_s - us), self.smooth(need_t - ut, w_t)
            if designed and mode == "plate" and self.crossed:
                ws, wt = self.shared_surface(need_s - us, need_t - ut)

            def tilts(u):
                base = (us + u[0] * 1e-4, ut + u[1] * 1e-4) if angles else (a0, 0.0)
                if plate is not None:
                    d = d0
                elif mode == "plate" and self.crossed:
                    d = self.slopes(u[2] * wt + u[3] * ws)
                elif mode == "plate":
                    shared = u[2] * pt + self.flip * u[3] * ps  # as seen by the tripler
                    d = (self.flip * shared, shared)
                elif mode == "two_plates":
                    d = (u[2] * ps, u[3] * pt)
                else:
                    d = (zero, zero)
                d = (*d, *none)[:4]
                return (base[0] + d[0], base[1] + d[1]), d

            def full(v):
                out = u.copy()
                out[free] = v
                return out

            def loss(v):
                t, d = tilts(full(v))
                return -self.convert(c.t0 + rs, self.t0t + rt, *t, scale, mech, d[2:])[0]

            if free:
                step = np.array([2.0, 2.0, 0.25, 0.25])[free]
                simplex = np.vstack([u[free]] + [u[free] + d for d in np.diag(step)])
                u = full(minimize(loss, u[free], method="Nelder-Mead", options=dict(
                    initial_simplex=simplex, xatol=1e-2, fatol=1e-3, maxiter=60 * len(free))).x)
            (ts, tt), d = tilts(u)
            e3, qs, qt, f3 = self.convert(c.t0 + rs, self.t0t + rt, ts, tt, scale, mech, d[2:])
        a2 = c.aperture**2
        surface = u[2] * wt + u[3] * ws if designed and mode == "plate" and self.crossed else None
        return dict(
            rep=rep, mode=mode, eff=e3 / (c.beam.energy * scale), param=u[free], surface=surface,
            want=(need_s - us, need_t - ut),  # tilt maps that would cancel each crystal's error
            plate=d if d[2] is not None else d[:2],
            power=c.beam.energy * scale * rep, heat_shg=float(qs.mean() * c.l_shg * a2 * rep),
            heat_thg=float(qt.mean() * c.l_thg * a2 * rep), rise_shg=float(rs.max()), rise_thg=float(rt.max()),
            tilt_shg=ts, tilt_thg=tt, t_shg=rs, t_thg=rt, f3=f3, stress_shg=peak[0], stress_thg=peak[1],
        )

    def doubler(self, rep, iters=4, air=0.0, at_faces=False):
        """The doubler alone with its angle re-tuned, as in a doubling-only experiment.

        air: room air minus holder temperature [K], seen by both faces (negative in a warm open oven).
        at_faces: put the absorbed heat in the two face layers (coatings) instead of the bulk.
        Returns cold and hot efficiency (E2 / E1), the peak laser-induced rise [K] and the absorbed power [W].
        """
        c, m = self.c, self.c.mat
        size = (c.l_shg, c.aperture, c.aperture)
        shape = (c.nz, c.n, c.n)
        q0 = sink_source(shape, size, self.ks, self.he, c.h_face, c.edge_shg, air)

        def conv(rise, tilt, me=(0.0, 0.0, 0.0)):
            rot, nu, dkp = me
            dk = dk_shg(self.lam, self.cs + rot + nu, c.t0 + rise, np.broadcast_to(tilt - nu, shape)) + dkp
            (_, i2), h = shg(self.i, dk[:, None] * np.ones((1, c.nt, 1, 1)), c.l_shg, self.lam, self.cs, m)
            fl = lambda v: np.asarray(v.sum(1)) * self.dt
            q = m.alpha_1w * fl(h[0]) + m.alpha_2w * fl(h[1])
            if at_faces:
                q = np.concatenate([q.sum(0, keepdims=True) / 2, np.zeros_like(q[2:]), q.sum(0, keepdims=True) / 2])
            return float(i2.sum()) * self.da * self.dt / c.beam.energy, q

        def best(rise):
            me = self.mechanics(rise, "shg")[:3] if c.mech is not None else (0.0, 0.0, 0.0)
            u0 = self.gain_s * (self.weight() * rise.mean(0)).sum()
            r = minimize_scalar(lambda u: -conv(rise, u, me)[0], bounds=(u0 - 3e-3, u0 + 3e-3), method="bounded",
                                options=dict(xatol=2e-6))
            return conv(rise, r.x, me)

        rise0 = steady(q0, size, self.ks, self.he, c.h_face)
        cold, q = best(rise0)
        for _ in range(iters):
            rise = steady(q0 + q * rep, size, self.ks, self.he, c.h_face)
            hot, q = best(rise)
        return dict(cold=cold, hot=hot, rise=float((rise - rise0).max()), heat=float(q.mean() * c.l_shg * c.aperture**2 * rep))

    def plate_shapes(self, result):
        """Depth and slope of each plate of a designed result, at 1030 nm.

        Returns one dict per plate: peak-to-valley optical path in waves over the whole aperture and
        inside the beam's half-maximum, and the largest slope [rad] inside the half-maximum, after
        removing the mean tilt (a wedge, which is the same as re-pointing).
        """
        d, w = result["plate"], self.i.sum(0)
        core = w > 0.5 * w.max()
        dy, out, tilts = self.y[1] - self.y[0], [], (None, None)
        if self.crossed:  # surfaces: the single plate, or the first plate and what the second adds
            if result["mode"] == "plate":
                if result["surface"] is None:
                    raise ValueError("plate_shapes needs the run that designed the plate, not a replay of it")
                maps = (result["surface"],)
            else:
                first = wavefront(d[0], dy)
                maps = (first, wavefront(d[1], dy).T - first)
        else:
            first = self.flip * d[0] if result["mode"] == "two_plates" else d[1]
            tilts = tuple(t - t[core].mean() for t in ((first, d[1] - first) if result["mode"] == "two_plates" else (first,)))
            maps = tuple(wavefront(t, dy) for t in tilts)
        yy, xx = np.meshgrid(self.y, self.x, indexing="ij")
        for path, t in zip(maps, tilts):
            gy, gx = np.gradient(path, self.y, axis=0), np.gradient(path, self.x, axis=1)
            if self.crossed:  # remove the mean tilt in both directions
                path = path - gy[core].mean() * yy - gx[core].mean() * xx
                gy, gx = gy - gy[core].mean(), gx - gx[core].mean()
            else:  # the tilt map itself along y, as in earlier versions
                gy = t
            waves = path / self.lam
            out.append(dict(waves_aperture=float(np.ptp(waves)), waves_beam=float(np.ptp(waves[core])),
                            slope_beam=float(np.hypot(gy, gx)[core].max())))
        return out

    def cold_detuning(self):
        if not hasattr(self, "_a0"):
            cold, cold_t = (np.full((self.c.nz, self.c.n, self.c.n), t) for t in (self.c.t0, self.t0t))
            g = np.linspace(0, 2.5e-3, 26)
            e = [self.convert(cold, cold_t, a, 0.0)[0] for a in g]
            b = g[int(np.argmax(e))]
            r = minimize_scalar(lambda a: -self.convert(cold, cold_t, a, 0.0)[0], bounds=(max(b - 1e-4, 0), b + 1e-4), method="bounded")
            self._a0 = float(r.x)
            self.cold_eff = -r.fun / self.c.beam.energy
        return self._a0


def with_absorption(tile: Tile, alpha_3w):
    return replace(tile, mat=replace(tile.mat, alpha_3w=alpha_3w))
