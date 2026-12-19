"""Produces the data behind the page: docs/data/results.json and the two length contests.

Two heat-load scenarios are carried through the study:
  bulk     - published bulk absorption of LBO (the optimistic floor)
  measured - all absorption scaled until the model loses what a kilowatt doubling experiment lost
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from . import materials as M
from . import stress as st
from .thermal import steady
from .tile import Mechanics, Solver, Tile
from .validate import run as validate
from .wavecheck import line_efficiency

MODES = ("fixed", "retune", "plate", "two_plates")
POWERS_KW = {"bulk": (0.865, 10, 20, 40, 80, 160), "measured": (0.25, 0.5, 0.865, 2, 4, 8)}
COOLING = (10.0, 400.0)
DOUBLING = dict(energy=121.0, rep=10.0, before=79.0, after=76.0)  # Divoky et al. 2023
TRIPLING = dict(rep=10.0, before=55.0, after=50.0)  # Pilar et al. 2024; 86.5 J is the default beam
ELASTIC = dict(guo_dilatometry=(M.STIFFNESS_GUO, M.EXPANSION_GUO), guo_xray=(M.STIFFNESS_GUO, M.EXPANSION_XRAY),
               wang_dilatometry=(M.STIFFNESS_WANG, M.EXPANSION_GUO), wang_xray=(M.STIFFNESS_WANG, M.EXPANSION_XRAY))


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def lossy(mult, where="all", base: Tile | None = None, **kw):
    """Tile whose absorption is `mult` times the bulk value at the named wavelengths (both crystals share it)."""
    base = base or Tile()
    a = base.mat
    k = dict(uv=dict(alpha_3w=a.alpha_3w * mult), ir_green=dict(alpha_1w=a.alpha_1w * mult, alpha_2w=a.alpha_2w * mult),
             all=dict(alpha_1w=a.alpha_1w * mult, alpha_2w=a.alpha_2w * mult, alpha_3w=a.alpha_3w * mult))[where]
    return replace(base, mat=replace(a, **k), **kw)


def mechanics(name, knows=True):
    c, a = ELASTIC[name]
    return Mechanics(c=tuple(map(tuple, st.orthorhombic(*c))), alpha=a, tuning_shg=M.TUNING_SHG, plate_knows=knows)


def power_limit(powers, effs, cold, loss=0.05):
    """Average power [kW] at which efficiency has fallen by `loss` (relative); None if never in range."""
    p, r = np.array([0.0, *powers]), np.array([cold, *effs]) / cold
    below = np.nonzero(r < 1 - loss)[0]
    if not len(below):
        return None
    k = below[0]
    return float(np.interp(1 - loss, [r[k], r[k - 1]], [p[k], p[k - 1]]))


def doubling_anchor():
    """Absorption that reproduces the loss of a doubling-only experiment, under several cooling assumptions.

    121 J on the crystal at 10 Hz; efficiency fell from 79 % to 76 % once the crystal had warmed, with
    the angle re-tuned (Divoky et al. 2023). Bulk absorption predicts no loss.
    """
    e = DOUBLING
    beam = replace(Tile().beam, energy=e["energy"])
    variants = [("Baseline: still air, good edge contact", {}, {}),
                ("Poor edge contact (500 W/m²/K)", dict(h_edge=500.0), {}),
                ("Faces insulated", dict(h_face=0.0), {}),
                ("Room air 9 K cooler than the holder", {}, dict(air=-9.0)),
                ("Heat deposited at the faces", {}, dict(at_faces=True)),
                ("With stress (Guo, dilatometry)", dict(mech=mechanics("guo_dilatometry")), {}),
                ("With stress (Wang, X-ray)", dict(mech=mechanics("wang_xray")), {})]
    rows = []
    for label, tk, rk in variants:
        run = lambda m: Solver(lossy(m, "ir_green", replace(Tile(), beam=beam, **tk))).doubler(e["rep"], **rk)
        m = brentq(lambda m: (lambda r: r["hot"] / r["cold"])(run(m)) - e["after"] / e["before"], 1, 800, xtol=1.0)
        r = run(m)
        rows.append(dict(case=label, multiplier=float(m), absorbed_w=r["heat"], rise_k=r["rise"],
                         fraction=r["heat"] / (e["energy"] * e["rep"]), cold=float(r["cold"]), hot=float(r["hot"])))
        log(rows[-1])
    return rows


TRIPLING_CASES = {  # name -> (tile for a strength v and plate order o, search range for v)
    "ir_green": (lambda v, o: lossy(v, "ir_green", plate_order=o), (1, 400)),
    "all": (lambda v, o: lossy(v, "all", plate_order=o), (1, 400)),
    "uv": (lambda v, o: lossy(v, "uv", plate_order=o), (1, 400)),
    "side_y": (lambda v, o: replace(Tile(), edge_shg=(0.0, v, 0.0, 0.0), plate_order=o), (0.1, 40)),
    "side_x": (lambda v, o: replace(Tile(), edge_shg=(0.0, 0.0, 0.0, v), plate_order=o), (0.1, 40)),
}


def _cold():
    s = Solver(Tile())
    s.cold_detuning()
    return s._a0, s.cold_eff


def _solver(tile, cold):
    v = Solver(tile)
    v._a0, v.cold_eff = cold
    return v


def _tripling_case(name):
    """One heat case scaled to the tripling experiment's loss, and what correcting optics would recover.

    Ultraviolet energy fell from about 55 J to about 50 J at 10 Hz and angle tuning could not recover
    it (Pilar et al. 2024). Where the heat went is uncertain, so five cases are each scaled to the
    measured loss: infrared and green absorption (both crystals), all three wavelengths, or the
    ultraviolet alone, and a
    holder that is warmer on one side of the doubler (along or across its sensitive direction).
    """
    e, cold = TRIPLING, _cold()
    make, (lo, hi) = TRIPLING_CASES[name]
    eff = lambda v: _solver(make(v, None), cold).run(e["rep"], "retune")
    v = brentq(lambda v: eff(v)["eff"] / cold[1] - e["after"] / e["before"], lo, hi, rtol=5e-3)
    r = eff(v)
    row = dict(heat_in=name, value=float(v), cold=float(cold[1]), retune=float(r["eff"]), rise_shg=r["rise_shg"],
               rise_thg=r["rise_thg"], heat_shg=r["heat_shg"], heat_thg=r["heat_thg"], optics={})
    for order, tag in ((None, "free"), (2, "cubic"), (1, "quadratic")):
        sv = _solver(make(v, order), cold)
        for mode in MODES[2:]:
            r = sv.run(e["rep"], mode)
            row["optics"][f"{mode}_{tag}"] = dict(eff=float(r["eff"]), shape=sv.plate_shapes(r))
    log(name, round(v, 2), {k: round(o["eff"], 4) for k, o in row["optics"].items()})
    return row


def _tripling_prediction(m_doubling):
    """Out-of-sample check: the loss the doubling experiment's heat load predicts for the tripling run."""
    cold = _cold()
    return {w: float(_solver(lossy(m_doubling, w), cold).run(TRIPLING["rep"], "retune")["eff"] / cold[1])
            for w in ("ir_green", "all")}


def rod_check(n=24, nz=16):
    """Mann's (2003, Sec. 5.5.2) case: free 3 x 3 x 15 mm LBO rod, Gaussian beam of radius 0.75 mm along X.

    Returns the stress-induced mismatch as a fraction of the peak thermal mismatch at the points that
    can be read from his Fig. 5.7 (peak thermal 85 /m; stress about +10 /m at the centre, +20 to +25 /m
    at 0.7 mm along y, about -55 to -75 /m at the z edge).
    """
    ex, ey, ez = np.eye(3)
    axes = np.array([ez, ey, ex])
    size = (15e-3, 3e-3, 3e-3)
    c = (np.arange(n) + 0.5) / n * 3e-3 - 1.5e-3
    yy, xx = np.meshgrid(c, c, indexing="ij")
    q = np.exp(-2 * (xx**2 + yy**2) / 0.75e-3**2)[None].repeat(nz, 0)
    t = steady(q, size, (3.9, 3.9, 3.1), h_edge=1e8, h_face=0.0)
    m = st.mesh(t.shape, size, st.rotate_stiffness(st.orthorhombic(*M.STIFFNESS_GUO), axes))
    al = st.rotate_rank2(M.EXPANSION_GUO, axes)
    sig = st.crystal_normal_stress(m.stress(m.solve(t, al), t, al), axes)[nz // 2]
    ds = -1.09e-4 * sig[..., 1] + 0.39e-4 * sig[..., 2]  # Mann's averaged acceptances, at 1064 nm
    k = n // 2
    peak = 132.5 * t[nz // 2, k - 1 : k + 1, k - 1 : k + 1].mean()
    along_y, along_z = ds[:, k - 1 : k + 1].mean(1) / peak, ds[k - 1 : k + 1].mean(0) / peak
    return dict(centre=float(along_y[k - 1 : k + 1].mean()), y_0p7mm=float(np.interp(0.7e-3, c, along_y)),
                z_edge=float(along_z[-1]), mann=dict(centre=10 / 85, y_0p7mm=22.5 / 85, z_edge=-65 / 85))


def _stress_case(args):
    """How much heat-induced stress changes phase matching in the doubler, with measured LBO data."""
    label, tile, rep = args
    s0 = Solver(tile)
    s0.cold_detuning()
    cold = (s0._a0, s0.cold_eff)
    base = {m: s0.run(rep, m) for m in ("retune", "two_plates")}
    w = s0.weight()
    rms = lambda f: float(np.sqrt((w * (f - (w * f).sum()) ** 2).sum()))
    row = dict(case=label, retune=float(base["retune"]["eff"]), two_plates=float(base["two_plates"]["eff"]), data=[])
    for name in ELASTIC:
        s = _solver(replace(tile, mech=mechanics(name)), cold)
        d = dict(data=name)
        for kind, at in (("shg", s.at_s), ("thg", s.at_t)):
            rise = base["retune"]["t_" + kind]
            rot, slope, dkp, peak = s.mechanics(rise, kind)
            d["peak_tension_mpa_" + kind] = peak / 1e6
            if kind == "shg":
                th, sp = at * rise.mean(0), dkp.mean(0)
                d.update(ratio=rms(sp) / rms(th), combined=rms(th + sp) / rms(th))
        if name in ("guo_dilatometry", "wang_xray"):
            d["retune"] = float(s.run(rep, "retune")["eff"])
            d["two_plates"] = float(s.run(rep, "two_plates")["eff"])
            blind = _solver(replace(tile, mech=mechanics(name, knows=False)), cold)
            d["two_plates_blind"] = float(blind.run(rep, "two_plates")["eff"])
        log(label, d)
        row["data"].append(d)
    return row


def _scan(args):
    name, h, m = args
    base = lossy(m if name == "measured" else 1.0, h_face=h)
    s = Solver(base)
    s.cold_detuning()
    rows = []
    for kw in POWERS_KW[name]:
        rr = {mo: s.run(kw * 1e3 / base.beam.energy, mo) for mo in MODES}
        t = rr["two_plates"]
        rows.append(dict(power_kw=kw, rise_shg=t["rise_shg"], rise_thg=t["rise_thg"],
                         absorbed_w=t["heat_shg"] + t["heat_thg"], **{mo: float(rr[mo]["eff"]) for mo in MODES}))
        log(name, h, {k: round(v, 4) for k, v in rows[-1].items()})
    return dict(heat=name, h_face=h, cold=float(s.cold_eff), rows=rows,
                limit_kw={mo: power_limit([r["power_kw"] for r in rows], [r[mo] for r in rows], s.cold_eff) for mo in MODES})


def _check(args):
    """Ray model against the full-wave solver, and (measured case) plates away from their design load."""
    name, tile, kw = args
    s = Solver(tile)
    s.cold_detuning()
    rep, checks, off = kw * 1e3 / s.c.beam.energy, [], []
    for mo in MODES[1:]:
        r = s.run(rep, mo)
        ray, wave, q = line_efficiency(s, r, full=True)
        _, gap = line_efficiency(s, r, gap=0.5)
        checks.append(dict(heat=name, power_kw=kw, mode=mo, ray=float(ray), full_wave=float(wave),
                           full_wave_gap_0p5m=float(gap), **{k: float(v) for k, v in q.items()}))
        log(checks[-1])
        if mo != "retune" and name == "measured":
            for f in (0.0, 0.5, 0.8, 0.9, 1.0, 1.1, 1.2):
                a = s.run(max(rep * f, 1e-3), mo, plate=r["plate"], iters=6)["eff"]
                b = s.run(max(rep * f, 1e-3), "retune")["eff"]
                off.append(dict(mode=mo, load=f, power_kw=kw, with_plate=float(a), retune_only=float(b)))
    return checks, off


def _task(job):
    return globals()[job[0]](job[1])


def main(out="docs/data/results.json", workers=6):
    import multiprocessing as mp

    res = dict(validation=validate(), doubling=doubling_anchor(), rod=rod_check())
    m = res["multiplier"] = res["doubling"][0]["multiplier"]
    log("rod", res["rod"])
    jobs = [("_scan", (n, h, m)) for n in ("measured", "bulk") for h in COOLING]
    jobs += [("_tripling_case", n) for n in TRIPLING_CASES] + [("_tripling_prediction", m)]
    jobs += [("_stress_case", a) for a in (("measured, 0.865 kW", lossy(m), 10.0), ("bulk, 80 kW", Tile(), 80e3 / 86.5))]
    jobs += [("_check", a) for a in (("measured", lossy(m), 2.0), ("bulk", Tile(), 80.0))]
    with mp.get_context("spawn").Pool(workers) as pool:
        r = pool.map(_task, jobs, chunksize=1)
    res["scans"] = r[:4]
    res["tripling"] = dict(cases=r[4:9], measured_ratio=TRIPLING["after"] / TRIPLING["before"], predicted_from_doubling=r[9])
    res["stress"] = r[10:12]
    res["checks"] = r[12][0] + r[13][0]
    res["off_design"] = r[12][1]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))


def _length_case(args):
    """Nominal and worst-case efficiency with plates fixed and angles re-tuned.

    Worst case over repetition rate +-10 % and, separately, pulse energy +-10 %.
    """
    h, ls, lt, kw, mult = args
    s = Solver(lossy(mult, l_shg=ls * 1e-3, l_thg=lt * 1e-3, h_face=h, n=16, nt=12, nz=10))
    s.cold_detuning()
    rep = kw * 1e3 / s.c.beam.energy
    row = dict(h_face=h, l_shg_mm=ls, l_thg_mm=lt, cold=float(s.cold_eff), nominal={}, worst={})
    for m in MODES[1:]:
        r = s.run(rep, m)
        fixed = None if m == "retune" else r["plate"]
        e = [r["eff"]] + [s.run(rep * f, m, plate=fixed, iters=5)["eff"] for f in (0.9, 1.1)]
        e += [s.run(rep, m, plate=fixed, iters=5, scale=f)["eff"] for f in (0.9, 1.1)]
        row["nominal"][m], row["worst"][m] = float(e[0]), float(min(e))
        if fixed is not None:
            row.setdefault("shape", {})[m] = s.plate_shapes(r)
            c = Solver(replace(s.c, plate_order=2))
            c._a0, c.cold_eff = s._a0, s.cold_eff
            row.setdefault("cubic", {})[m] = float(c.run(rep, m)["eff"])
    print(json.dumps(row), file=sys.stderr, flush=True)
    return row


def lengths(out, kw, mult=1.0, workers=4):
    """Fair contest: every option picks the crystal lengths that maximise its own worst case."""
    import multiprocessing as mp

    cases = [(h, ls, lt, kw, mult) for h in COOLING for ls in (7, 10, 13, 16) for lt in (9, 12, 15, 18, 21, 24, 27)]
    with mp.get_context("spawn").Pool(workers) as pool:
        rows = pool.map(_length_case, cases, chunksize=1)
    best = [dict(max((r for r in rows if r["h_face"] == h), key=lambda r: r["worst"][m]), mode=m)
            for h in COOLING for m in MODES[1:]]
    Path(out).write_text(json.dumps(dict(power_kw=kw, multiplier=mult, rows=rows, best=best), indent=1))


def _registration_case(args):
    """Efficiency when optics designed for this load sit off-centre by a few millimetres (angles re-tuned)."""
    from scipy.ndimage import shift as move

    kw, mode, mult = args
    s = Solver(lossy(mult))
    s.cold_detuning()
    rep = kw * 1e3 / s.c.beam.energy
    r = s.run(rep, mode)
    cell = float(s.y[1] - s.y[0])
    rows = [dict(power_kw=kw, mode=mode, shift_mm=0.0, along=float(r["eff"]), across=float(r["eff"]),
                 retune=float(s.run(rep, "retune")["eff"]))]
    for mm in (0.5, 1.0, 2.0, 4.0):
        row = dict(power_kw=kw, mode=mode, shift_mm=mm)
        for name, axis in (("along", 0), ("across", 1)):  # along = the crystals' sensitive direction (y)
            d = [mm * 1e-3 / cell if i == axis else 0.0 for i in range(2)]
            plate = tuple(move(np.asarray(m, float), d, order=1, mode="nearest") for m in r["plate"])
            row[name] = float(s.run(rep, mode, plate=plate, iters=6)["eff"])
        rows.append(row)
        log(row)
    return rows


def registration(out="docs/data/registration.json", mult=59.0, workers=4):
    """Cost of a sideways offset between the optics and the heat pattern, heat load as the experiments imply."""
    import multiprocessing as mp

    cases = [(kw, mode, mult) for kw in (0.865, 2.0) for mode in MODES[2:]]
    with mp.get_context("spawn").Pool(workers) as pool:
        rows = sum(pool.map(_registration_case, cases, chunksize=1), [])
    Path(out).write_text(json.dumps(dict(multiplier=mult, rows=rows), indent=1))


def _pattern_case(args):
    """Ultraviolet fluence of the warm, re-tuned beam divided by the cold beam's, cell by cell."""
    name, v = args
    cold = _cold()
    s = _solver(TRIPLING_CASES[name][0](v, None), cold)
    f0 = np.asarray(_solver(Tile(), cold).run(1e-3, "retune")["f3"])
    f1 = np.asarray(s.run(TRIPLING["rep"], "retune")["f3"])
    keep = f0 > 0.25 * f0.max()  # inside the beam; rows run along the sensitive direction (y)
    ratio = np.where(keep, f1 / np.where(keep, f0, 1.0), np.nan)
    return dict(heat_in=name, value=v, total=float(f1.sum() / f0.sum()),
                ratio=[[None if np.isnan(q) else round(float(q), 3) for q in row] for row in ratio])


def patterns(results="docs/data/results.json", out="docs/data/patterns.json", workers=5):
    """What each heat case of the tripling comparison would do to the picture of the converted beam."""
    import multiprocessing as mp

    cases = [(c["heat_in"], c["value"]) for c in json.loads(Path(results).read_text())["tripling"]["cases"]]
    with mp.get_context("spawn").Pool(workers) as pool:
        rows = pool.map(_pattern_case, cases, chunksize=1)
    Path(out).write_text(json.dumps(dict(cases=rows)))


def _type1_case(args):
    tag, heat, mult, kw, trip, ls, lt, slope, elastic, stress, split, h = args
    kw_t = dict(tripler=trip, l_shg=ls * 1e-3, l_thg=lt * 1e-3, tripler_dkdt=slope, split=split, h_face=h)
    tile = lossy(mult, **kw_t) if mult != 1 else replace(Tile(), **kw_t)
    if elastic:
        me = mechanics(elastic)
        tile = replace(tile, mech=replace(me, tuning_thg=tuple(stress * v for v in M.TUNING_SHG)) if stress else me)
    s = Solver(tile)
    s.cold_detuning()
    r = s.run(kw * 1e3 / tile.beam.energy, "retune")
    row = dict(case=tag, heat=heat, power_kw=kw, tripler=trip, l_shg_mm=ls, l_thg_mm=lt, dkdt=float(s.at_t),
               elastic=elastic, stress_factor=stress, split=split, h_face=h, cold=float(s.cold_eff),
               retune=float(r["eff"]), rise_shg=r["rise_shg"], rise_thg=r["rise_thg"])
    if tag == "check":
        ray, wave = line_efficiency(s, r)
        row.update(ray=float(ray), full_wave=float(wave))
    if tag == "optics":  # the wavefront optics of the main study, added to the Type-I tripler
        row.update({m: float(s.run(kw * 1e3 / tile.beam.energy, m)["eff"]) for m in MODES[2:]})
    log(row)
    return row


def thermo_models(lam=1030e-9, temp=30.0):
    """Temperature sensitivities under three published thermo-optic models, next to three measurements."""
    from .phasematch import dk_shg, sensitivities

    out = {}
    for name, n in M.INDEX_MODELS.items():
        sens = {k: sensitivities(k, lam, temp, name) for k in ("shg", "thg", "thg1")}
        out[name] = dict(
            dkdt={k: v[1] for k, v in sens.items()},
            cut_deg={k: float(np.degrees(v[0])) for k, v in sens.items()},
            # low-gain FWHM temperature range x length [K cm] where measurements exist
            type2_1030nm_35c=556.61 / abs(sensitivities("thg", 1030e-9, 35.0, name)[1]),
            type1_1064nm_110c=556.61 / abs(sensitivities("thg1", 1064e-9, 110.0, name)[1]),
            ncpm_1064nm_c=brentq(lambda t: float(dk_shg(1064.2e-9, 0.0, t, indices=n)), 100.0, 200.0),
        )
    # arXiv:2508.02395 (1.35 K in 20 mm, at high conversion); Zhong et al., Opt. Express 22, 4267
    # (2014) (8 mm, low conversion); supplier datasheets.
    out["measured"] = dict(type2_1030nm_35c=2.70, type1_1064nm_110c=19.2, ncpm_1064nm_c=148.0)
    return out


def type1(out="docs/data/type1.json", mult=59.0, workers=6):
    """A Type-I tripler (XY plane, both inputs polarised along Z) against the usual Type-II one.

    Published thermo-optic models disagree about the Type-I cut (22 to 53 /m/K at 1030 nm and 30 C), so
    its sensitivity is also forced to values between -60 and +60 /m/K. Stress tuning is unknown for
    every tripler cut; as a what-if it is set to +-1.5 times the doubler's measured coefficients
    (1.5 = the ratio of the generated frequencies). `split` rows drop the rotator (see Tile.split).
    """
    import multiprocessing as mp

    loads = (("measured", mult, 0.865), ("measured", mult, 2.0), ("bulk", 1.0, 80.0))
    job = lambda tag, load, trip, ls, lt, slope=None, el=None, st_=0.0, split=None, h=10.0: (
        tag, *load, trip, ls, lt, slope, el, st_, split, h)
    jobs = []
    for load in loads:
        jobs += [job("today", load, "thg", 13, 12), job("same lengths", load, "thg", 10, 12),
                 job("same cold efficiency", load, "thg", 10, 18), job("model", load, "thg1", 10, 12)]
        jobs += [job("slope", load, "thg1", 10, 12, v) for v in (-60.0, -29.0, 0.0, 29.0, 60.0)]
        for el in ("guo_dilatometry", "wang_xray"):
            jobs += [job("rotation", load, "thg1", 10, 12, None, el)]
            jobs += [job("stress", load, "thg1", 10, 12, None, el, f) for f in (1.5, -1.5)]
        jobs += [job("split", load, "thg1", ls, lt, None, None, 0.0, f) for f in (0.6, 0.667) for ls in (16, 20, 25) for lt in (12, 15)]
    for load in loads[1:]:
        jobs += [job("lengths", load, "thg1", ls, lt, v) for v in (None, 60.0) for ls in (8, 10, 13) for lt in (10, 12, 15, 18)]
    scans = dict(measured=(1, 2, 3, 4, 6, 8), bulk=(40, 80, 120, 160, 240, 320))
    for heat, m in (("measured", mult), ("bulk", 1.0)):
        jobs += [job("power", (heat, m, kw), "thg1", 10, 12, v, None, 0.0, None, h)
                 for kw in scans[heat] for v in (None, 60.0) for h in COOLING]
    jobs += [job("check", loads[1], "thg1", 10, 12)]
    jobs += [job("optics", ("measured", mult, kw), "thg1", 10, 12) for kw in (2.0, 4.0)]
    with mp.get_context("spawn").Pool(workers) as pool:
        rows = pool.map(_type1_case, jobs, chunksize=1)
    Path(out).write_text(json.dumps(_type1_summary(rows, mult), indent=1))


def _type1_summary(rows, mult):
    from .phasematch import sensitivities

    limits = []
    for heat in ("measured", "bulk"):
        for v in (None, 60.0):
            for h in COOLING:
                sel = sorted((r for r in rows if r["case"] == "power" and r["heat"] == heat and r["h_face"] == h
                              and (r["dkdt"] > 59) == (v is not None)), key=lambda r: r["power_kw"])
                limits.append(dict(heat=heat, forced_slope=v, h_face=h, cold=sel[0]["cold"],
                                   limit_kw=power_limit([r["power_kw"] for r in sel], [r["retune"] for r in sel], sel[0]["cold"])))
    thermo = thermo_models()
    d_eff = {k: float((M.DEFAULT.d32 if k == "thg1" else M.DEFAULT.d31) * np.cos(np.radians(thermo["kato"]["cut_deg"][k])) * 1e12)
             for k in ("thg", "thg1")}
    tilt = {k: sensitivities(k, Tile().beam.lam1, Tile().t0)[2] * 1e-3 for k in ("thg", "thg1")}
    return dict(multiplier=mult, thermo=thermo, d_eff_pm_v=d_eff, dkdtilt_per_mrad=tilt, limits=limits, rows=rows)


if __name__ == "__main__":
    if sys.argv[1:2] == ["type1"]:
        type1()
    elif sys.argv[1:2] == ["patterns"]:
        patterns()
    elif sys.argv[1:2] == ["registration"]:
        registration(*(["docs/data/registration.json", float(sys.argv[2])] if len(sys.argv) > 2 else []))
    elif sys.argv[1:2] == ["lengths"]:
        # usage: study lengths <bulk|measured> <power kW> [multiplier]
        name, kw = sys.argv[2], float(sys.argv[3])
        mult = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
        lengths(f"docs/data/lengths_{name}.json", kw, mult)
    else:
        main(*sys.argv[1:])
