"""Checks against measurements, closed-form results and an independent solver."""

import numpy as np
import pytest

from lbo_fusion_jax import exact, thermal
from lbo_fusion_jax.beam import Beam
from lbo_fusion_jax.conversion import shg, thg
from lbo_fusion_jax.materials import LBO
from lbo_fusion_jax.phasematch import (
    dk_shg, dk_thg, ncpm_temperature_shg, pm_angle_shg, pm_angle_thg, sensitivities,
)
from lbo_fusion_jax.tile import Solver, Tile
from lbo_fusion_jax.validate import fwhm
from lbo_fusion_jax.wavecheck import line_efficiency

LAM = 1.03e-6
NO_LOSS = LBO(alpha_1w=0.0, alpha_2w=0.0, alpha_3w=0.0)


def test_noncritical_temperature_matches_measurement():
    assert ncpm_temperature_shg(1.0642e-6) == pytest.approx(148.0, abs=1.5)


def test_cut_angles_match_commercial_crystals():
    # catalogue cuts for 1064 nm: SHG phi = 11.6 deg, THG theta = 42.2 deg
    assert np.degrees(pm_angle_shg(1.0642e-6)) == pytest.approx(11.6, abs=0.2)
    assert np.degrees(pm_angle_thg(1.0642e-6)) == pytest.approx(42.2, abs=0.2)


def test_energy_is_conserved_without_absorption():
    dk = np.full((60, 1), 30.0)
    (a, b), _ = shg(np.array([3e12]), dk, 0.02, LAM, 0.23, NO_LOSS)
    assert float(a[0] + b[0]) == pytest.approx(3e12, rel=1e-6)
    out, _ = thg(a, b, dk, 0.02, LAM, 0.89, NO_LOSS)
    assert sum(float(v[0]) for v in out) == pytest.approx(3e12, rel=1e-6)


@pytest.mark.parametrize("kind", ["shg", "thg"])
def test_low_gain_temperature_bandwidth_is_the_textbook_sinc(kind):
    cut, per_k, _ = sensitivities(kind, LAM, 35.0)
    length, t = 0.02, np.linspace(-4, 4, 401)
    f = dk_shg if kind == "shg" else dk_thg
    dk = np.array([float(f(LAM, cut, 35.0 + u)) for u in t])
    grid = np.broadcast_to(dk, (40, dk.size))
    weak = np.full(dk.size, 1e6)
    if kind == "shg":
        out = shg(weak, grid, length, LAM, cut, NO_LOSS)[0][1]
    else:
        out = thg(weak, weak, grid, length, LAM, cut, NO_LOSS)[0][2]
    assert fwhm(t, out) == pytest.approx(5.5661 / length / abs(per_k), rel=0.01)


def test_measured_bandwidths_are_reproduced():
    """arXiv:2508.02395: 2.61 K and 1.33 mrad for SHG, 1.35 K for the tripler, 20 mm crystals at 35 degC."""
    cut = pm_angle_shg(LAM, 35.0)
    i = Beam(6.5, 22.1e-3, 20.2e-3, 7.9e-9).sample(8, 8, 12)[3]
    one = np.ones((50, *i.shape))
    run = lambda dk: float(shg(i, one * dk, 0.02, LAM, cut)[0][1].sum())
    t, a = np.linspace(-3, 3, 31), np.linspace(-2e-3, 2e-3, 31)
    assert fwhm(t, [run(float(dk_shg(LAM, cut, 35 + u))) for u in t]) == pytest.approx(2.61, rel=0.15)
    assert 1e3 * fwhm(a, [run(float(dk_shg(LAM, cut + u, 35.0))) for u in a]) == pytest.approx(1.33, rel=0.15)
    ct = pm_angle_thg(LAM, 35.0)
    i = Beam(4.7, 19.4e-3, 18.8e-3, 7.9e-9).sample(8, 8, 12)[3]
    (i1, i2), _ = shg(i, one * 45.0, 0.02, LAM, cut)
    e3 = [float(thg(i1, i2, one * float(dk_thg(LAM, ct, 35 + u)), 0.02, LAM, ct)[0][2].sum()) for u in t]
    assert fwhm(t, e3) == pytest.approx(1.35, rel=0.15)


@pytest.mark.parametrize("kind,f,angle", [("shg", dk_shg, pm_angle_shg), ("thg", dk_thg, pm_angle_thg)])
def test_fast_phase_mismatch_matches_exact_biaxial_optics(kind, f, angle):
    cut = angle(LAM, 30.0)
    for tilt in (-0.01, 0.002, 0.01):
        assert float(f(LAM, cut, 30.0, tilt)) == pytest.approx(exact.dk(kind, LAM, cut, 30.0, 0.0, tilt), abs=0.5)


def test_heat_solver_against_closed_forms():
    q, k = 1e4, 3.0
    t = thermal.steady(np.full((2, 32, 32), q), (0.02, 0.1, 0.1), (k, k, k), h_edge=1e9)
    assert t.max() == pytest.approx(0.07367 * q * 0.1**2 / k, rel=0.005)  # square bar, cold edges
    t = thermal.steady(np.full((32, 2, 2), q), (0.02, 0.1, 0.1), (k, k, k), h_edge=0, h_face=100.0)
    assert t.max() == pytest.approx(q * 0.02 / 200 + q * 0.02**2 / (8 * k), rel=0.005)  # slab, gas on faces


def test_plates_recover_efficiency_and_full_wave_solver_agrees():
    s = Solver(Tile(n=16, nt=2, nz=8))
    s.cold_detuning()
    r = {m: s.run(700, m, iters=3) for m in ("retune", "plate", "two_plates")}
    e = {m: v["eff"] for m, v in r.items()}
    assert e["retune"] < e["plate"] < e["two_plates"]
    assert e["two_plates"] == pytest.approx(s.cold_eff, rel=0.01)
    for v in r.values():
        ray, wave = line_efficiency(s, v, ny=8192, nz=48)
        assert wave == pytest.approx(ray, abs=0.01)


def test_cli(capsys):
    from lbo_fusion_jax.cli import main

    main(["angles", "--wavelength-nm", "1064.2", "--temp", "20"])
    assert "42.1" in capsys.readouterr().out
