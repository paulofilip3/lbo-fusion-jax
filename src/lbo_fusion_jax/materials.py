"""LBO (LiB3O5) dispersion, thermo-optic, phase-matching, walk-off, and nonlinear tensor physics.

All functions are pure JAX and end-to-end differentiable w.r.t. angles, wavelength, and temperature.

References:
  - K. Kato, "Temperature-tuned 90 deg phase-matching properties of LiB3O5," IEEE J. Quantum
    Electron. 30(12), 2950-2952 (1994).
  - V. G. Dmitriev, G. G. Gurzadyan, D. N. Nikogosyan, "Handbook of Nonlinear Optical Crystals."
  - HiLASE Centre LBO benchmarks: arXiv:2407.11662 (2024) & arXiv:2508.02395 (2025).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

# Physical constants (exact SI)
C0 = 299_792_458.0  # m/s
EPS0 = 8.8541878128e-12  # F/m
T_REF_C = 20.0  # Kato room-temperature reference (deg C)


@dataclass(frozen=True)
class LBOMaterial:
    """Material parameters for orthorhombic mm2 Lithium Triborate (LiB3O5)."""

    # Nonlinear tensor magnitudes (m/V); standard SNLO/Kato values at ~1 um
    d31_m_per_v: float = 0.85e-12
    d32_m_per_v: float = 0.85e-12
    # Thermal conductivity W/(m*K)
    k_thermal_w_per_mk: float = 3.5
    # Linear bulk absorption coefficients (1/m) at 1w (IR), 2w (green), 3w (UV)
    # High-grade IFE LBO: ~50 ppm/cm IR, ~100 ppm/cm 2w, ~350-600 ppm/cm 3w
    alpha_1w_per_m: float = 0.005  # 0.005 m^-1 = 50 ppm/cm
    alpha_2w_per_m: float = 0.015  # 0.015 m^-1 = 150 ppm/cm
    alpha_3w_per_m: float = 0.080  # 0.080 m^-1 = 800 ppm/cm (dominant UV thermal load)
    # Two-photon absorption coefficient at 3w UV (m/W)
    beta_3w_m_per_w: float = 1.5e-14
    # Laser-induced damage threshold guideline at 3w ns pulse (J/cm^2)
    lidt_3w_j_per_cm2: float = 12.0


DEFAULT_LBO = LBOMaterial()


def principal_indices_room_temp(lam_m: float | jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Kato (1994) Sellmeier principal refractive indices (nx, ny, nz) at T = 20 deg C."""
    lam_um = lam_m * 1e6
    l2 = lam_um * lam_um
    l4 = l2 * l2
    nx2 = 2.454140 + 0.011249 / (l2 - 0.011350) - 0.014591 * l2 - 6.60e-5 * l4
    ny2 = 2.539070 + 0.012711 / (l2 - 0.012523) - 0.018540 * l2 + 2.00e-4 * l4
    nz2 = 2.586179 + 0.013099 / (l2 - 0.011893) - 0.017968 * l2 - 2.26e-4 * l4
    return jnp.sqrt(nx2), jnp.sqrt(ny2), jnp.sqrt(nz2)


def dn_dt_principal(lam_m: float | jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Thermo-optic coefficients (dnx/dT, dny/dT, dnz/dT) in K^-1."""
    lam_um = lam_m * 1e6
    dnx = jnp.asarray(-9.3e-6)
    dny = jnp.asarray(-13.6e-6)
    dnz = (-6.3 - 2.1 * lam_um) * 1e-6
    return dnx, dny, dnz


def principal_indices(
    lam_m: float | jnp.ndarray, temp_c: float | jnp.ndarray = T_REF_C
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Temperature-dependent principal refractive indices (nx, ny, nz) at temp_c (deg C)."""
    nx0, ny0, nz0 = principal_indices_room_temp(lam_m)
    dnx, dny, dnz = dn_dt_principal(lam_m)
    dt = temp_c - T_REF_C
    return nx0 + dnx * dt, ny0 + dny * dt, nz0 + dnz * dt


def shg_type1_xy_indices(
    lam1_m: float,
    phi_rad: float | jnp.ndarray,
    temp_c: float | jnp.ndarray = T_REF_C,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Type-I SHG (o + o -> e) in XY plane (theta=90 deg, azimuth phi from X axis).

    Returns (n1_o, n2_e, walkoff_tan_rho).
    """
    _, _, nz1 = principal_indices(lam1_m, temp_c)
    nx2, ny2, _ = principal_indices(lam1_m * 0.5, temp_c)
    c_phi = jnp.cos(phi_rad)
    s_phi = jnp.sin(phi_rad)
    inv_n2_sq = (c_phi * c_phi) / (ny2 * ny2) + (s_phi * s_phi) / (nx2 * nx2)
    n2_e = 1.0 / jnp.sqrt(inv_n2_sq)
    # Poynting-vector walk-off tan(rho) in XY plane
    tan_rho = 0.5 * (n2_e * n2_e) * (1.0 / (nx2 * nx2) - 1.0 / (ny2 * ny2)) * jnp.sin(2.0 * phi_rad)
    return nz1, n2_e, tan_rho


def shg_type1_xy_pm_angle_rad(lam1_m: float, temp_c: float = T_REF_C) -> jnp.ndarray:
    """Exact analytical Type-I XY phase-matching azimuth angle phi (radians) where n2_e(phi) == nz1."""
    _, _, nz1 = principal_indices(lam1_m, temp_c)
    nx2, ny2, _ = principal_indices(lam1_m * 0.5, temp_c)
    sin2_phi = (1.0 / (nz1 * nz1) - 1.0 / (ny2 * ny2)) / (1.0 / (nx2 * nx2) - 1.0 / (ny2 * ny2))
    sin2_phi = jnp.clip(sin2_phi, 0.0, 1.0)
    return jnp.arcsin(jnp.sqrt(sin2_phi))


def shg_type1_delta_k(
    lam1_m: float,
    phi_rad: float | jnp.ndarray,
    temp_c: float | jnp.ndarray = T_REF_C,
) -> jnp.ndarray:
    """Phase mismatch dk = k2 - 2*k1 [1/m] for Type-I XY SHG."""
    n1, n2, _ = shg_type1_xy_indices(lam1_m, phi_rad, temp_c)
    return (4.0 * jnp.pi / lam1_m) * (n2 - n1)


def shg_type1_deff(phi_rad: float | jnp.ndarray, mat: LBOMaterial = DEFAULT_LBO) -> jnp.ndarray:
    """Effective nonlinear coefficient |d_eff| = d32 * cos(phi) [m/V] in XY plane."""
    return mat.d32_m_per_v * jnp.cos(phi_rad)


def thg_type2_yz_indices(
    lam1_m: float,
    theta_rad: float | jnp.ndarray,
    temp_c: float | jnp.ndarray = T_REF_C,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Type-II THG/SFG (1w(o) + 2w(e) -> 3w(o)) in YZ plane (phi=90 deg, polar theta from Z axis).

    Returns (n1_o, n2_e, n3_o, walkoff_tan_rho_2w).
    """
    nx1, _, _ = principal_indices(lam1_m, temp_c)
    _, ny2, nz2 = principal_indices(lam1_m / 2.0, temp_c)
    nx3, _, _ = principal_indices(lam1_m / 3.0, temp_c)
    c_th = jnp.cos(theta_rad)
    s_th = jnp.sin(theta_rad)
    inv_n2_sq = (c_th * c_th) / (ny2 * ny2) + (s_th * s_th) / (nz2 * nz2)
    n2_e = 1.0 / jnp.sqrt(inv_n2_sq)
    tan_rho = 0.5 * (n2_e * n2_e) * (1.0 / (ny2 * ny2) - 1.0 / (nz2 * nz2)) * jnp.sin(2.0 * theta_rad)
    return nx1, n2_e, nx3, tan_rho


def thg_type2_yz_pm_angle_rad(lam1_m: float, temp_c: float = T_REF_C) -> jnp.ndarray:
    """Exact analytical Type-II YZ phase-matching polar angle theta (radians) where n1 + 2*n2_e == 3*n3."""
    nx1, _, _ = principal_indices(lam1_m, temp_c)
    _, ny2, nz2 = principal_indices(lam1_m / 2.0, temp_c)
    nx3, _, _ = principal_indices(lam1_m / 3.0, temp_c)
    n2_req = (3.0 * nx3 - nx1) / 2.0
    sin2_th = (1.0 / (n2_req * n2_req) - 1.0 / (ny2 * ny2)) / (
        1.0 / (nz2 * nz2) - 1.0 / (ny2 * ny2)
    )
    sin2_th = jnp.clip(sin2_th, 0.0, 1.0)
    return jnp.arcsin(jnp.sqrt(sin2_th))


def thg_type2_delta_k(
    lam1_m: float,
    theta_rad: float | jnp.ndarray,
    temp_c: float | jnp.ndarray = T_REF_C,
) -> jnp.ndarray:
    """Phase mismatch dk = k3 - k2 - k1 [1/m] for Type-II YZ THG."""
    n1, n2, n3, _ = thg_type2_yz_indices(lam1_m, theta_rad, temp_c)
    return (2.0 * jnp.pi / lam1_m) * (3.0 * n3 - 2.0 * n2 - n1)


def thg_type2_deff(theta_rad: float | jnp.ndarray, mat: LBOMaterial = DEFAULT_LBO) -> jnp.ndarray:
    """Effective nonlinear coefficient |d_eff| = d31 * cos(theta) [m/V] in YZ plane."""
    return mat.d31_m_per_v * jnp.cos(theta_rad)
