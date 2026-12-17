"""Command line: phase matching, validation against experiments, and a loaded crystal pair."""

from __future__ import annotations

import argparse
import math

from .phasematch import pm_angle_shg, pm_angle_thg, sensitivities


def _angles(a):
    lam = a.wavelength_nm * 1e-9
    print(f"LBO phase matching at {a.wavelength_nm} nm, {a.temp} degC")
    for kind, f, name in (("shg", pm_angle_shg, "doubler, Type I XY, phi"), ("thg", pm_angle_thg, "tripler, Type II YZ, theta")):
        cut = f(lam, a.temp)
        _, t, ang = sensitivities(kind, lam, a.temp)
        print(f"  {name}: {math.degrees(cut):.2f} deg | low-gain FWHM for {a.length_mm} mm: "
              f"{5.5661 / (a.length_mm * 1e-3) / abs(t):.2f} K, {5.5661e3 / (a.length_mm * 1e-3) / abs(ang):.2f} mrad outside the crystal")


def _validate(_):
    from .validate import run

    print(f"{'quantity':<58}{'measured':>10}{'model':>10}{'SNLO':>8}")
    for r in run():
        print(f"{r['quantity'] + ' [' + r['unit'] + ']':<58}{r['measured']:>10}{r['model']:>10.2f}{r['snlo'] or '-':>8}")


def _tile(a):
    from dataclasses import replace

    from .tile import Solver, Tile

    base = Tile(l_shg=a.l_shg_mm * 1e-3, l_thg=a.l_thg_mm * 1e-3, h_face=a.h_face)
    s = Solver(replace(base, mat=replace(base.mat, alpha_3w=a.uv_absorption * 1e-4)))
    s.cold_detuning()
    print(f"cold efficiency {100 * s.cold_eff:.1f}% (86.5 J, 10 ns, 49 mm beam, 60 mm crystals)")
    for m in ("fixed", "retune", "plate", "two_plates"):
        r = s.run(a.power_kw * 1e3 / s.c.beam.energy, m)
        print(f"  {m:<11}{100 * r['eff']:5.1f}%   rise {r['rise_shg']:.2f} K doubler, {r['rise_thg']:.2f} K tripler")


def main(argv=None):
    p = argparse.ArgumentParser(prog="lbo-sim", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("angles", help="cut angles and bandwidths")
    q.add_argument("--wavelength-nm", type=float, default=1030.0)
    q.add_argument("--temp", type=float, default=30.0, help="degC")
    q.add_argument("--length-mm", type=float, default=20.0)
    q.set_defaults(run=_angles)
    sub.add_parser("validate", help="compare with published measurements").set_defaults(run=_validate)
    q = sub.add_parser("tile", help="doubler + tripler under average power")
    q.add_argument("--power-kw", type=float, default=80.0)
    q.add_argument("--uv-absorption", type=float, default=30.0, help="ppm/cm at the third harmonic")
    q.add_argument("--h-face", type=float, default=10.0, help="face cooling, W/m^2/K (10 = still air)")
    q.add_argument("--l-shg-mm", type=float, default=13.0)
    q.add_argument("--l-thg-mm", type=float, default=12.0)
    q.set_defaults(run=_tile)
    a = p.parse_args(argv)
    a.run(a)


if __name__ == "__main__":
    main()
