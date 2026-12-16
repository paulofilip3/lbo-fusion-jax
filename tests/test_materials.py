"""Verification tests for Kato (1994) LBO Sellmeier, thermo-optic, and phase-matching physics."""

import jax
import jax.numpy as jnp
import pytest

from lbo_fusion_jax.materials import (
    T_REF_C,
    shg_type1_delta_k,
    shg_type1_xy_indices,
    shg_type1_xy_pm_angle_rad,
    thg_type2_delta_k,
    thg_type2_yz_pm_angle_rad,
)


def test_kato_phase_matching_angles_match_snlo_and_hilase() -> None:
    """Verify exact Type-I XY SHG & Type-II YZ THG phase-matching angles at 1064 nm and 1030 nm."""
    phi_1064 = float(jnp.degrees(shg_type1_xy_pm_angle_rad(1064e-9, T_REF_C)))
    th_1064 = float(jnp.degrees(thg_type2_yz_pm_angle_rad(1064e-9, T_REF_C)))
    phi_1030 = float(jnp.degrees(shg_type1_xy_pm_angle_rad(1030e-9, T_REF_C)))
    th_1030 = float(jnp.degrees(thg_type2_yz_pm_angle_rad(1030e-9, T_REF_C)))

    assert 11.1 < phi_1064 < 11.7
    assert 42.2 < th_1064 < 43.0
    assert 13.3 < phi_1030 < 13.9
    assert 50.1 < th_1030 < 51.0

    # Zero phase mismatch at exact analytical angles
    assert abs(float(shg_type1_delta_k(1030e-9, jnp.radians(phi_1030), T_REF_C))) < 1e-6
    assert abs(float(thg_type2_delta_k(1030e-9, jnp.radians(th_1030), T_REF_C))) < 1e-6


def test_walkoff_and_autodiff_temperature_sensitivity() -> None:
    """Verify physical walk-off (~7 mrad) and exact jax.grad vs. finite-difference d(dk)/dT."""
    phi = shg_type1_xy_pm_angle_rad(1064e-9, T_REF_C)
    _, _, tan_rho = shg_type1_xy_indices(1064e-9, phi, T_REF_C)
    rho_mrad = float(jnp.arctan(tan_rho) * 1e3)
    assert 5.0 < rho_mrad < 9.0

    # Autodiff d(dk)/dT matches central finite differences to <1e-6 relative error
    grad_fn = jax.grad(lambda t: shg_type1_delta_k(1030e-9, phi, t))
    g_auto = float(grad_fn(25.0))
    eps = 1e-4
    g_fd = float(
        (shg_type1_delta_k(1030e-9, phi, 25.0 + eps) - shg_type1_delta_k(1030e-9, phi, 25.0 - eps))
        / (2.0 * eps)
    )
    assert g_auto == pytest.approx(g_fd, rel=1e-6)
