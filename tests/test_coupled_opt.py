"""End-to-end validation tests against HiLASE 10J/50J benchmarks & high-rep-rate JAX recovery."""

from dataclasses import replace

from lbo_fusion_jax import (
    DEFAULT_LBO,
    hilase_10j_config,
    hilase_50j_config,
    ife_high_rep_config,
    optimize_lbo_converter,
    simulate_cascade_3d,
)


def test_hilase_10j_and_50j_experimental_ballpark() -> None:
    """Reproduce HiLASE arXiv:2508.02395 (SHG ~75%, THG ~56%) and arXiv:2407.11662 (THG ~53%)."""
    cfg10 = replace(hilase_10j_config(), nx=14, ny=14, nz=14, n_time_slices=5, thermal_iters=3)
    base10 = simulate_cascade_3d(cfg10)
    opt10 = optimize_lbo_converter(cfg10, steps=18, lr=0.10)

    # Un-detuned SHG sits near HiLASE's 75%; optimized THG cascade reaches >= 55%
    assert 0.55 <= float(base10["eta_shg"]) <= 0.88
    assert 0.50 <= opt10.optimized_eta_thg <= 0.82

    cfg50 = replace(hilase_50j_config(), nx=14, ny=14, nz=14, n_time_slices=5, thermal_iters=3)
    opt50 = optimize_lbo_converter(cfg50, steps=18, lr=0.10)
    assert 0.45 <= opt50.optimized_eta_thg <= 0.82


def test_high_rep_rate_thermal_rollover_and_jax_autodiff_recovery() -> None:
    """At 200 Hz (10 kW fundamental), uncompensated cold-aligned LBO suffers strong thermal dephasing
    rollover; JAX autodiff angle + multi-zone oven optimization recovers significant UV efficiency."""
    mat_ife = replace(DEFAULT_LBO, alpha_3w_per_m=0.18, alpha_2w_per_m=0.030, alpha_1w_per_m=0.010)
    cfg_cold = replace(ife_high_rep_config(), rep_rate_hz=1.0, nx=14, ny=14, nz=14, n_time_slices=5, thermal_iters=4)
    opt_cold = optimize_lbo_converter(cfg_cold, mat=mat_ife, steps=18, lr=0.10)

    cfg_hot = replace(
        cfg_cold,
        rep_rate_hz=200.0,
        delta_phi_shg_mrad=opt_cold.opt_delta_phi_shg_mrad,
        delta_theta_thg_mrad=opt_cold.opt_delta_theta_thg_mrad,
    )
    uncomp = simulate_cascade_3d(cfg_hot, mat=mat_ife)
    opt_hot = optimize_lbo_converter(cfg_hot, mat=mat_ife, steps=25, lr=0.12)

    # Confirm real thermal heating and rollover occurred
    assert float(uncomp["thg_delta_t_max_k"]) > 2.0
    assert float(uncomp["eta_thg"]) < opt_cold.optimized_eta_thg - 0.05
    # Confirm JAX autodiff meaningfully recovers efficiency & stays below LIDT
    assert opt_hot.optimized_eta_thg > float(uncomp["eta_thg"]) + 0.05
    assert opt_hot.optimized_peak_fluence_j_cm2 < mat_ife.lidt_3w_j_per_cm2
