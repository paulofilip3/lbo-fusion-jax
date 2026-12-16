"""Physics and optimization tests for Multi-Slab He-Cooled Thin LBO Stacks."""

from dataclasses import replace

import jax.numpy as jnp

from lbo_fusion_jax.benchmarks import ife_high_rep_config
from lbo_fusion_jax.materials import DEFAULT_LBO
from lbo_fusion_jax.multislab import optimize_multislab_lbo, simulate_multislab_cascade_3d


def test_interslab_phase_pi_causes_destructive_back_conversion() -> None:
    """An uncompensated pi phase slip between two LBO slabs must strongly suppress UV output."""
    # Use l_shg_mm=7.0 so SHG delivers near-optimal ~65% 2w photon split (avoiding 1w depletion)
    cfg = replace(
        ife_high_rep_config(),
        l_shg_mm=7.0,
        rep_rate_hz=1.0,
        nx=12,
        ny=12,
        nz=12,
        n_time_slices=3,
        thermal_iters=2,
    )
    out_locked = simulate_multislab_cascade_3d(
        cfg, num_slabs=2, delta_phi_shg_rad=0.0, inter_slab_phases_rad=jnp.array([0.0])
    )
    out_pi = simulate_multislab_cascade_3d(
        cfg, num_slabs=2, delta_phi_shg_rad=0.0, inter_slab_phases_rad=jnp.array([jnp.pi])
    )
    assert float(out_locked["eta_thg"]) > 0.45
    assert float(out_pi["eta_thg"]) < float(out_locked["eta_thg"]) * 0.15


def test_multislab_he_cooled_breaks_200hz_monolithic_ceiling() -> None:
    """Splitting a 16 mm LBO monolith into 4x4 mm He-cooled slabs at 200 Hz (10 kW) must slash peak
    Delta T per kW UV and push JAX-optimized UV conversion dramatically above the monolithic ceiling."""
    mat_ife = replace(DEFAULT_LBO, alpha_3w_per_m=0.18, alpha_2w_per_m=0.030, alpha_1w_per_m=0.010)
    cfg = replace(ife_high_rep_config(), rep_rate_hz=200.0, nx=14, ny=14, nz=14, n_time_slices=3, thermal_iters=3)

    mono = optimize_multislab_lbo(cfg, num_slabs=1, mat=mat_ife, steps=20, lr=0.10)
    quad = optimize_multislab_lbo(cfg, num_slabs=4, mat=mat_ife, steps=20, lr=0.10)

    # 4x4 mm He-cooled stack stays cooler in absolute K AND >5x cooler per kW of delivered UV!
    assert quad.max_slab_delta_t_k < mono.max_slab_delta_t_k
    assert (quad.max_slab_delta_t_k / quad.uv_power_kw) < 0.25 * (mono.max_slab_delta_t_k / mono.uv_power_kw)
    assert quad.eta_thg_pct > mono.eta_thg_pct + 35.0
    assert quad.uv_power_kw > mono.uv_power_kw * 2.5
