"""Checks against measurements, closed-form results and an independent solver."""

import numpy as np
import pytest

from lbo_fusion_jax import exact, thermal
from lbo_fusion_jax.beam import Beam
from lbo_fusion_jax.conversion import shg, thg
from lbo_fusion_jax.materials import LBO
from lbo_fusion_jax.phasematch import (
    DK, dk_shg, dk_thg, ncpm_temperature_shg, pm_angle, pm_angle_shg, pm_angle_thg, sensitivities,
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


@pytest.mark.parametrize("kind", ["shg", "thg", "thg1"])
def test_fast_phase_mismatch_matches_exact_biaxial_optics(kind):
    cut = pm_angle(kind, LAM, 30.0)
    for tilt in (-0.01, 0.002, 0.01):
        assert float(DK[kind](LAM, cut, 30.0, tilt)) == pytest.approx(exact.dk(kind, LAM, cut, 30.0, 0.0, tilt), abs=0.5)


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


def test_uniform_heating_gives_no_stress_and_the_known_shear():
    """A free crystal heated uniformly stays stress-free; a tilted cut shears (Arapov et al. 2014, eq. 6)."""
    from lbo_fusion_jax import stress as st

    alpha, phi = np.array([60e-6, -50e-6, 27e-6]), np.radians(37.3)
    x, y, z = np.eye(3)
    axes = np.array([z, -np.sin(phi) * x + np.cos(phi) * y, np.cos(phi) * x + np.sin(phi) * y])
    c = st.rotate_stiffness(st.orthorhombic(130e9, 90e9, 150e9, 40e9, 50e9, 60e9, 30e9, 40e9, 20e9), axes)
    a = st.rotate_rank2(alpha, axes)
    m = st.Mesh((4, 6, 6), (12e-3, 60e-3, 60e-3), c)
    dt = np.ones(m.shape)
    u = m.solve(dt, a)
    assert abs(m.stress(u, dt, a)).max() < 1.0  # Pa
    g = m.gradient(u)
    assert np.allclose(0.5 * (g[..., 1, 2] + g[..., 2, 1]), 0.5 * (alpha[1] - alpha[0]) * np.sin(2 * phi), rtol=1e-9)


def test_plate_with_parabolic_profile_matches_closed_form():
    """Thin free isotropic plate, T = dT (1 - (2z/L)^2): stress = alpha E / (1 - nu) * (mean T - T)."""
    from lbo_fusion_jax import stress as st

    young, nu, a, nz = 100e9, 0.25, 1e-5, 16
    m = st.Mesh((nz, 16, 16), (2e-3, 60e-3, 60e-3), st.isotropic(young, nu))
    zc = ((np.arange(nz) + 0.5) / nz - 0.5) * 2
    t = (1 - zc**2)[:, None, None] * np.ones(m.shape)
    s = m.stress(m.solve(t, np.eye(3) * a), t, np.eye(3) * a)[:, 8, 8, 0]
    exact = a * young / (1 - nu) * (2 / 3 - (1 - zc**2))
    assert np.allclose(s, exact, atol=0.01 * abs(exact).max())


def test_sinks_at_one_offset_give_a_uniform_rise():
    k, size, shape = (3.0, 3.5, 4.0), (13e-3, 60e-3, 60e-3), (6, 8, 8)
    q = thermal.sink_source(shape, size, k, 5000.0, 10.0, edge=(2.0,) * 4, face=2.0)
    assert np.allclose(thermal.steady(q, size, k, 5000.0, 10.0), 2.0)
    one = thermal.steady(thermal.sink_source(shape, size, k, 5000.0, 10.0, edge=(0.0, 2.0, 0.0, 0.0)), size, k, 5000.0, 10.0)
    assert np.all(np.diff(one.mean((0, 2))) > 0)  # warmer towards the heated side


def test_stress_tuning_reproduces_a_published_rod_calculation():
    """Mann (2003), Fig. 5.7: stress-induced mismatch in a free LBO rod, as a fraction of the thermal peak."""
    from lbo_fusion_jax.study import rod_check

    r = rod_check(16, 8)
    assert abs(r["centre"] - r["mann"]["centre"]) < 0.15
    assert r["y_0p7mm"] == pytest.approx(r["mann"]["y_0p7mm"], rel=0.4)
    assert r["z_edge"] == pytest.approx(r["mann"]["z_edge"], rel=0.25)


def test_wavefront_order_is_one_above_temperature_order(tmp_path, capsys):
    from lbo_fusion_jax.cli import main
    from lbo_fusion_jax.prescribe import prescription

    y = np.linspace(-1, 1, 40)[:, None] * np.ones((1, 40))
    lin, par = prescription(y, 0.049)["options"], prescription(y**2, 0.049)["options"]
    assert lin[0]["residual_k"] > 0.5 and lin[1]["residual_k"] < 1e-9
    assert par[1]["residual_k"] == pytest.approx(par[0]["residual_k"]) and par[2]["residual_k"] < 1e-9
    assert lin[1]["waves"] == pytest.approx(0.916e-3 * 0.049 / 4 / 1.03e-6, rel=0.05)  # tilt range x height / 4
    np.savetxt(tmp_path / "t.csv", y, delimiter=",")
    main(["prescribe", str(tmp_path / "t.csv"), "--out", str(tmp_path / "w.csv")])
    assert "quadratic wavefront" in capsys.readouterr().out and np.loadtxt(tmp_path / "w.csv", delimiter=",").shape == y.shape


def test_doubling_experiment_needs_far_more_than_bulk_absorption():
    """121 J at 10 Hz lost 3.8 % of its green output once warm (Divoky et al. 2023)."""
    from dataclasses import replace

    from lbo_fusion_jax.study import lossy

    small = replace(Tile(), beam=replace(Tile().beam, energy=121.0), n=12, nt=8, nz=8)
    bulk = Solver(small).doubler(10.0, iters=2)
    assert bulk["hot"] / bulk["cold"] > 0.999
    hot = Solver(lossy(59.0, "ir_green", small)).doubler(10.0, iters=3)
    assert 0.945 < hot["hot"] / hot["cold"] < 0.975 and 0.7 < hot["heat"] < 1.2



def test_type1_tripler_cut_and_thermo_optic_models():
    """Published SNLO values at 1064 nm, 150 degC: phi = 36.1 deg, theta = 49.7 deg (Type I and II)."""
    assert np.degrees(pm_angle("thg1", 1.064e-6, 150.0)) == pytest.approx(36.1, abs=0.1)
    assert np.degrees(pm_angle("thg", 1.064e-6, 150.0)) == pytest.approx(49.7, abs=0.1)
    for model in ("kato", "tang", "chen"):
        d = {k: sensitivities(k, LAM, 30.0, model)[1] for k in ("shg", "thg", "thg1")}
        assert d["shg"] == pytest.approx(92.0, rel=0.06)  # the models agree on the doubler
        assert 0 < d["thg1"] < 60 and d["thg"] < -90  # and that Type I is the less sensitive tripler
    # only Kato's reproduces the Type-II range measured at 1030 nm (2.70 K cm, arXiv:2508.02395)
    width = {m: 556.61 / abs(sensitivities("thg", LAM, 35.0, m)[1]) for m in ("kato", "tang", "chen")}
    assert width["kato"] == pytest.approx(2.70, rel=0.2) and min(width["tang"], width["chen"]) > 5.0
    # Type I measured at 1064 nm near 110 degC: 19.2 K cm (Zhong et al. 2014). No model is within 50 %.
    wide = {m: 556.61 / abs(sensitivities("thg1", 1.064e-6, 110.0, m)[1]) for m in ("kato", "tang", "chen")}
    assert wide["kato"] < 19.2 / 3 and wide["chen"] > 19.2 * 1.5


def test_type1_tripler_loses_less_to_heat():
    from dataclasses import replace

    from lbo_fusion_jax.study import lossy

    eff = {}
    for kind, slope in (("thg", None), ("thg1", None), ("thg1", 60.0)):
        s = Solver(lossy(59.0, l_shg=0.010, l_thg=0.012, tripler=kind, tripler_dkdt=slope, n=12, nt=8, nz=8))
        s.cold_detuning()
        r = s.run(2e3 / s.c.beam.energy, "retune", iters=3)
        eff[kind, slope] = r["eff"] / s.cold_eff
        if slope is None:
            ray, wave = line_efficiency(s, r, ny=8192, nz=48)
            assert wave == pytest.approx(ray, abs=0.015)
    assert eff["thg", None] < 0.7 < 0.85 < eff["thg1", 60.0] < eff["thg1", None]
    with pytest.raises(ValueError):
        Solver(replace(Tile(), split=0.667))
    split = Solver(replace(Tile(n=12, nt=8, nz=8), tripler="thg1", split=0.667, l_shg=0.020, l_thg=0.015))
    split.cold_detuning()
    assert 0.75 < split.cold_eff < 0.9
