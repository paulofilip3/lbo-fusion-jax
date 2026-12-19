"""Command line: phase matching, validation against experiments, a loaded crystal pair, and correcting wavefronts."""

from __future__ import annotations

import argparse
import math

from .phasematch import sensitivities


def _angles(a):
    lam = a.wavelength_nm * 1e-9
    print(f"LBO phase matching at {a.wavelength_nm} nm, {a.temp} degC")
    names = (("shg", "doubler, Type I XY, phi"), ("thg", "tripler, Type II YZ, theta"), ("thg1", "tripler, Type I XY, phi"))
    for kind, name in names:
        cut, t, ang = sensitivities(kind, lam, a.temp, a.thermo)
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

    base = Tile(l_shg=a.l_shg_mm * 1e-3, l_thg=a.l_thg_mm * 1e-3, h_face=a.h_face,
                tripler="thg1" if a.tripler == "type1" else "thg")
    s = Solver(replace(base, mat=replace(base.mat, alpha_3w=a.uv_absorption * 1e-4)))
    s.cold_detuning()
    print(f"cold efficiency {100 * s.cold_eff:.1f}% (86.5 J, 10 ns, 49 mm beam, 60 mm crystals)")
    for m in ("fixed", "retune", "plate", "two_plates"):
        r = s.run(a.power_kw * 1e3 / s.c.beam.energy, m)
        print(f"  {m:<11}{100 * r['eff']:5.1f}%   rise {r['rise_shg']:.2f} K doubler, {r['rise_thg']:.2f} K tripler")


def _prescribe(a):
    import numpy as np

    from .prescribe import prescription

    d_t = np.loadtxt(a.map, delimiter=",", ndmin=2)
    r = prescription(d_t, a.height_mm * 1e-3, "shg" if a.crystal == "doubler" else "thg", a.wavelength_nm * 1e-9, a.temp)
    print(f"{a.crystal}: tilt needed {1e3 * r['tilt_per_kelvin']:+.3f} mrad per kelvin (outside the crystal)")
    print(f"{'correction':<22}{'wavefront, waves p-v':>22}{'left uncorrected, K rms':>26}")
    for o in r["options"]:
        print(f"{o['name']:<22}{o['waves']:>22.2f}{o['residual_k']:>26.3f}")
    if a.out:
        np.savetxt(a.out, r["options"][{"quadratic": 1, "cubic": 2, "free": 3}[a.shape]]["map"], delimiter=",", fmt="%.5f")
        print(f"wrote the {a.shape} wavefront [waves at {a.wavelength_nm:g} nm] to {a.out}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="lbo-sim", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("angles", help="cut angles and bandwidths")
    q.add_argument("--wavelength-nm", type=float, default=1030.0)
    q.add_argument("--temp", type=float, default=30.0, help="degC")
    q.add_argument("--length-mm", type=float, default=20.0)
    q.add_argument("--thermo", choices=("kato", "tang", "chen"), default="kato", help="thermo-optic data")
    q.set_defaults(run=_angles)
    sub.add_parser("validate", help="compare with published measurements").set_defaults(run=_validate)
    q = sub.add_parser("tile", help="doubler + tripler under average power")
    q.add_argument("--power-kw", type=float, default=80.0)
    q.add_argument("--uv-absorption", type=float, default=30.0, help="ppm/cm at the third harmonic")
    q.add_argument("--h-face", type=float, default=10.0, help="face cooling, W/m^2/K (10 = still air)")
    q.add_argument("--l-shg-mm", type=float, default=13.0)
    q.add_argument("--l-thg-mm", type=float, default=12.0)
    q.add_argument("--tripler", choices=("type2", "type1"), default="type2", help="tripler cut")
    q.set_defaults(run=_tile)
    q = sub.add_parser("prescribe", help="wavefront that cancels a temperature map in one crystal")
    q.add_argument("map", help="CSV of temperatures [K or degC]; rows run along the crystal's sensitive direction")
    q.add_argument("--crystal", choices=("doubler", "tripler"), default="doubler")
    q.add_argument("--height-mm", type=float, default=49.0, help="extent of the map along the sensitive direction")
    q.add_argument("--wavelength-nm", type=float, default=1030.0)
    q.add_argument("--temp", type=float, default=30.0, help="degC")
    q.add_argument("--shape", choices=("quadratic", "cubic", "free"), default="cubic")
    q.add_argument("--out", help="write the chosen wavefront map to this CSV [waves]")
    q.set_defaults(run=_prescribe)
    a = p.parse_args(argv)
    a.run(a)


if __name__ == "__main__":
    main()
