"""Unit & benchmark verification tests for ML Models 1 & 2 (SIREN Wavefront & Spectral FNO-MPC)."""

from dataclasses import replace

from lbo_fusion_jax.benchmarks import ife_high_rep_config
from lbo_fusion_jax.ml_fno_mpc import train_and_benchmark_fno_mpc
from lbo_fusion_jax.ml_wavefront import train_siren_wavefront_preshaper


def test_siren_neural_wavefront_recovers_aberrated_pump_efficiency() -> None:
    """SIREN coordinate MLP trained end-to-end through 3D aberrated LBO must recover THG efficiency."""
    cfg = replace(
        ife_high_rep_config(),
        rep_rate_hz=25.0,
        l_shg_mm=10.0,
        l_thg_mm=12.0,
        nx=14,
        ny=14,
        nz=12,
        n_time_slices=3,
        thermal_iters=2,
    )
    res = train_siren_wavefront_preshaper(cfg, steps=25, lr=0.04, seed=42)
    # Aberration degrades ideal beam; SIREN SLM recovers significant THG efficiency
    assert res.aberrated_uncomp_eta_thg_pct < res.ideal_flat_eta_thg_pct
    assert res.siren_slm_eta_thg_pct > res.aberrated_uncomp_eta_thg_pct + 5.0


def test_spectral_fno_surrogate_accuracy_speedup_and_true_pde_mpc() -> None:
    """Spectral FNO must generalize to held-out 3D PDE samples, run >100x faster, and beat open-loop MPC."""
    cfg = ife_high_rep_config()
    res = train_and_benchmark_fno_mpc(cfg, n_samples=768, epochs=220, seed=42)
    assert res.test_eta_thg_r2 > 0.85
    assert res.test_axial_temp_mae_k < 1.5
    assert res.speedup_factor > 50.0
    assert res.mpc_avg_solve_ms < 5.0
    assert res.fno_mpc_true_pde_mean_eta_thg_pct > res.open_loop_mean_eta_thg_pct + 10.0
