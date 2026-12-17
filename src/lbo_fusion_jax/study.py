"""Produces docs/data/results.json: validation table, load scans and checks shown on the site."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from .tile import Solver, Tile
from .validate import run as validate
from .wavecheck import line_efficiency

MODES = ("fixed", "retune", "plate", "two_plates")
PPM_CM = 1e-4  # 1 ppm/cm in 1/m
CASES = [(30, 10.0), (30, 100.0), (30, 400.0), (300, 10.0), (300, 400.0)]
POWERS_KW = {30: (0.865, 10, 20, 40, 80, 160), 300: (0.865, 2, 5, 10, 20, 40)}


def power_limit(powers, effs, cold, loss=0.05):
    """Average power [kW] at which efficiency has fallen by `loss` (relative); None if never in range."""
    p, r = np.array([0.0, *powers]), np.array([cold, *effs]) / cold
    below = np.nonzero(r < 1 - loss)[0]
    if not len(below):
        return None
    k = below[0]
    return float(np.interp(1 - loss, [r[k], r[k - 1]], [p[k], p[k - 1]]))


def main(out="docs/data/results.json"):
    log = lambda *a: print(*a, file=sys.stderr, flush=True)
    res = dict(validation=validate(), scans=[])
    log("validated")
    for ppm, h in CASES:
        base = Tile()
        s = Solver(replace(base, h_face=h, mat=replace(base.mat, alpha_3w=ppm * PPM_CM)))
        s.cold_detuning()
        rows = []
        for kw in POWERS_KW[ppm]:
            rep = kw * 1e3 / base.beam.energy
            rr = {m: s.run(rep, m) for m in MODES}
            t = rr["two_plates"]
            rows.append(dict(power_kw=kw, rise_shg=t["rise_shg"], rise_thg=t["rise_thg"],
                             absorbed_w=t["heat_shg"] + t["heat_thg"], **{m: rr[m]["eff"] for m in MODES}))
            log(ppm, h, {k: round(v, 4) for k, v in rows[-1].items()})
        res["scans"].append(dict(
            alpha_3w_ppm_cm=ppm, h_face=h, cold=s.cold_eff, rows=rows,
            limit_kw={m: power_limit([r["power_kw"] for r in rows], [r[m] for r in rows], s.cold_eff) for m in MODES}))
    s = Solver(Tile())
    s.cold_detuning()
    rep = 80e3 / s.c.beam.energy
    res["checks"], res["off_design"] = [], []
    for m in MODES[1:]:
        r = s.run(rep, m)
        ray, wave, q = line_efficiency(s, r, full=True)
        _, gap = line_efficiency(s, r, gap=0.5)
        res["checks"].append(dict(mode=m, ray=ray, full_wave=wave, full_wave_gap_0p5m=gap, **q))
        if m != "retune":
            for f in (0.0, 0.5, 0.8, 0.9, 1.0, 1.1, 1.2):
                a = s.run(max(rep * f, 1e-3), m, plate=r["plate"], iters=6)["eff"]
                b = s.run(max(rep * f, 1e-3), "retune")["eff"]
                res["off_design"].append(dict(mode=m, load=f, with_plate=a, retune_only=b))
        log(res["checks"][-1])
        if m == "two_plates":
            k = s.c.n // 2
            res["profile"] = dict(y_mm=(s.y * 1e3).tolist(), dT_thg=r["t_thg"].mean(0)[:, k].tolist(),
                                  tilt_thg_mrad=(r["plate"][1][:, k] * 1e3).tolist())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))


def _length_case(args):
    """Nominal and worst-case efficiency over +-10 % load, with plates fixed and angles re-tuned."""
    h, ls, lt, kw = args
    s = Solver(replace(Tile(), l_shg=ls * 1e-3, l_thg=lt * 1e-3, h_face=h, n=16, nt=12, nz=10))
    s.cold_detuning()
    rep = kw * 1e3 / s.c.beam.energy
    row = dict(h_face=h, l_shg_mm=ls, l_thg_mm=lt, cold=float(s.cold_eff), nominal={}, worst={})
    for m in MODES[1:]:
        r = s.run(rep, m)
        fixed = None if m == "retune" else r["plate"]
        e = [r["eff"]] + [s.run(rep * f, m, plate=fixed, iters=5)["eff"] for f in (0.9, 1.1)]
        row["nominal"][m], row["worst"][m] = float(e[0]), float(min(e))
    print(json.dumps(row), file=sys.stderr, flush=True)
    return row


def lengths(out="docs/data/lengths.json", kw=80.0, workers=4):
    """Fair contest: every option picks the crystal lengths that maximise its own worst case."""
    import multiprocessing as mp

    cases = [(h, ls, lt, kw) for h in (10.0, 400.0) for ls in (7, 10, 13, 16) for lt in (9, 12, 15, 18, 21, 24, 27)]
    with mp.get_context("spawn").Pool(workers) as pool:
        rows = pool.map(_length_case, cases, chunksize=1)
    best = [dict(max((r for r in rows if r["h_face"] == h), key=lambda r: r["worst"][m]), mode=m)
            for h in (10.0, 400.0) for m in MODES[1:]]
    Path(out).write_text(json.dumps(dict(power_kw=kw, rows=rows, best=best), indent=1))


if __name__ == "__main__":
    lengths() if sys.argv[1:] == ["lengths"] else main(*sys.argv[1:])
