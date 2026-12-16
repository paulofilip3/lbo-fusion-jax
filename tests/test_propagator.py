"""Gold-standard physics verification of the 3D split-step RK4 nonlinear propagator.

Tests:
  1. Exact analytical Boyd plane-wave SHG tanh^2(Gamma * L) conversion law (< 1e-5 error)
  2. Exact Manley-Rowe energy conservation in lossless SHG and THG (< 1e-6 relative error)
  3. Exact jax.grad through 3D split-step propagation vs. central finite differences
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest

from lbo_fusion_jax.materials import (
    C0,
    DEFAULT_LBO,
    T_REF_C,
    shg_type1_deff,
    shg_type1_xy_indices,
    shg_type1_xy_pm_angle_rad,
    thg_type2_yz_indices,
    thg_type2_yz_pm_angle_rad,
)
from lbo_fusion_jax.propagator import (
    amplitude_from_intensity,
    field_intensity,
    propagate_shg_3d,
    propagate_thg_3d,
)


def test_shg_matches_exact_analytical_tanh_squared_law() -> None:
    """Lossless plane-wave Type-I SHG at exact phase matching must satisfy eta = tanh^2(Gamma * L)."""
    lam1 = 1030e-9
    phi_pm = shg_type1_xy_pm_angle_rad(lam1, T_REF_C)
    n1, n2, _ = shg_type1_xy_indices(lam1, phi_pm, T_REF_C)
    assert float(n1) == pytest.approx(float(n2), abs=1e-10)

    mat_lossless = replace(DEFAULT_LBO, alpha_1w_per_m=0.0, alpha_2w_per_m=0.0, alpha_3w_per_m=0.0, beta_3w_m_per_w=0.0)
    i0 = 1.5e12  # 150 MW/cm^2
    a0 = amplitude_from_intensity(jnp.full((8, 8), i0), n1).astype(jnp.complex128)
    a2_0 = jnp.zeros_like(a0)
    lz = 0.015  # 15 mm
    temp_3d = jnp.full((8, 8, 40), T_REF_C, dtype=jnp.float64)

    a1_out, a2_out, _ = propagate_shg_3d(a0, a2_0, temp_3d, lam1, phi_pm, 0.03, 0.03, lz, mat_lossless)

    i1_out = float(jnp.mean(field_intensity(a1_out, n1)))
    i2_out = float(jnp.mean(field_intensity(a2_out, n2)))
    eta_sim = i2_out / i0

    # Exact Boyd formula: Gamma = (w1 * deff / (n1 * c)) * |A0|
    w1 = 2.0 * jnp.pi * C0 / lam1
    deff = float(shg_type1_deff(phi_pm, mat_lossless))
    gamma = (w1 * deff / (float(n1) * C0)) * float(jnp.abs(a0[0, 0]))
    eta_exact = float(jnp.tanh(gamma * lz) ** 2)

    assert eta_sim == pytest.approx(eta_exact, abs=1e-5)
    # Exact Manley-Rowe total intensity conservation
    assert abs((i1_out + i2_out - i0) / i0) < 1e-7


def test_thg_manley_rowe_energy_conservation_and_autodiff() -> None:
    """Lossless Type-II YZ THG must conserve total optical energy and produce exact jax.grad."""
    lam1 = 1030e-9
    th_pm = thg_type2_yz_pm_angle_rad(lam1, T_REF_C)
    n1, n2, n3, _ = thg_type2_yz_indices(lam1, th_pm, T_REF_C)
    mat_lossless = replace(DEFAULT_LBO, alpha_1w_per_m=0.0, alpha_2w_per_m=0.0, alpha_3w_per_m=0.0, beta_3w_m_per_w=0.0)

    # Optimal 1:2 energy split (equal photon flux) entering THG crystal
    i1_in = 1.0e12
    i2_in = 2.0e12
    a1 = amplitude_from_intensity(jnp.full((8, 8), i1_in), n1).astype(jnp.complex128)
    a2 = amplitude_from_intensity(jnp.full((8, 8), i2_in), n2).astype(jnp.complex128)
    a3 = jnp.zeros_like(a1)
    temp_3d = jnp.full((8, 8, 32), T_REF_C, dtype=jnp.float64)

    u1, u2, u3, _ = propagate_thg_3d(a1, a2, a3, temp_3d, lam1, th_pm, 0.03, 0.03, 0.012, mat_lossless)
    e_in = i1_in + i2_in
    e_out = float(
        jnp.mean(field_intensity(u1, n1) + field_intensity(u2, n2) + field_intensity(u3, n3))
    )
    assert abs((e_out - e_in) / e_in) < 1e-6
    assert float(jnp.mean(field_intensity(u3, n3))) / e_in > 0.70

    # Verify jax.grad w.r.t. phase-matching angle matches finite differences
    def thg_eff(dth: float) -> jnp.ndarray:
        _, _, out3, _ = propagate_thg_3d(a1, a2, a3, temp_3d, lam1, th_pm + dth, 0.03, 0.03, 0.012, mat_lossless)
        return jnp.mean(field_intensity(out3, n3)) / e_in

    test_dth = 3e-4  # off-peak where gradient is non-zero
    g_auto = float(jax.grad(thg_eff)(test_dth))
    eps = 1e-6
    g_fd = float((thg_eff(test_dth + eps) - thg_eff(test_dth - eps)) / (2.0 * eps))
    assert g_auto == pytest.approx(g_fd, rel=1e-4)
