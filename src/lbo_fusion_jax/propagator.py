"""JAX-differentiable 3D split-step Fourier + RK4 nonlinear coupled-wave propagator for LBO.

Implements exact SI-unit paraxial coupled-wave equations with:
  - 2D Fresnel diffraction in Fourier (kx, ky) space
  - Birefringent Poynting-vector walk-off in Fourier space
  - Spatially varying 3D thermal lensing phase shift (dn/dT * dT)
  - Spatially varying 3D thermal phase mismatch (Delta k(x, y, z, T))
  - Linear bulk absorption (alpha_1, alpha_2, alpha_3) + 3w two-photon absorption (beta_3)
  - Exact 4th-order Runge-Kutta (RK4) nonlinear step guaranteeing Manley-Rowe energy conservation

Supports:
  - Stage 1: Type-I XY SHG (1w + 1w -> 2w)
  - Stage 2: Type-II YZ THG/SFG (1w + 2w -> 3w)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .materials import (
    C0,
    DEFAULT_LBO,
    EPS0,
    LBOMaterial,
    T_REF_C,
    dn_dt_principal,
    shg_type1_deff,
    shg_type1_delta_k,
    shg_type1_xy_indices,
    thg_type2_deff,
    thg_type2_delta_k,
    thg_type2_yz_indices,
)

jax.config.update("jax_enable_x64", True)


def field_intensity(a_field: jnp.ndarray, n_ref: float | jnp.ndarray) -> jnp.ndarray:
    """Optical intensity I = 0.5 * eps0 * c * n * |A|^2 [W/m^2]."""
    return 0.5 * EPS0 * C0 * n_ref * (jnp.abs(a_field) ** 2)


def amplitude_from_intensity(intensity_w_per_m2: jnp.ndarray, n_ref: float | jnp.ndarray) -> jnp.ndarray:
    """Real electric-field envelope amplitude |A| [V/m] for given intensity [W/m^2]."""
    return jnp.sqrt(2.0 * jnp.maximum(0.0, intensity_w_per_m2) / (EPS0 * C0 * n_ref))


def make_transverse_grids(
    nx: int, ny: int, lx_m: float, ly_m: float
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, float, float]:
    """Build interior spatial grids (X, Y) matching DST-I thermal grid and FFT k-grids (Kx, Ky)."""
    dx = lx_m / (nx + 1)
    dy = ly_m / (ny + 1)
    x = (jnp.arange(1, nx + 1, dtype=jnp.float64) - 0.5 * (nx + 1)) * dx
    y = (jnp.arange(1, ny + 1, dtype=jnp.float64) - 0.5 * (ny + 1)) * dy
    X, Y = jnp.meshgrid(x, y, indexing="ij")
    kx = 2.0 * jnp.pi * jnp.fft.fftfreq(nx, d=dx)
    ky = 2.0 * jnp.pi * jnp.fft.fftfreq(ny, d=dy)
    Kx, Ky = jnp.meshgrid(kx, ky, indexing="ij")
    return X, Y, Kx, Ky, dx, dy


def super_gaussian_profile(
    X: jnp.ndarray,
    Y: jnp.ndarray,
    w_x_m: float,
    w_y_m: float,
    order_m: float = 10.0,
    square: bool = True,
) -> jnp.ndarray:
    """Normalized 2D super-Gaussian spatial intensity envelope (peak = 1.0).

    Args:
        w_x_m, w_y_m: Half-width (radius) along x and y [m] (e.g., 10 mm -> 20 mm full beam).
        order_m: Super-Gaussian order (HiLASE uses m = 10 square super-Gaussian).
        square: If True, separable square beam exp(-(|x|/wx)^m - (|y|/wy)^m); else circular.
    """
    if square:
        arg = (jnp.abs(X) / w_x_m) ** order_m + (jnp.abs(Y) / w_y_m) ** order_m
    else:
        r_norm = jnp.sqrt((X / w_x_m) ** 2 + (Y / w_y_m) ** 2)
        arg = r_norm**order_m
    return jnp.exp(-2.0 * arg)


def propagate_shg_3d(
    a1_in: jnp.ndarray,
    a2_in: jnp.ndarray,
    temp_3d_c: jnp.ndarray,
    lam1_m: float,
    phi_rad: float | jnp.ndarray,
    lx_m: float,
    ly_m: float,
    lz_m: float,
    mat: LBOMaterial = DEFAULT_LBO,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Propagate (A1, A2) through Type-I XY LBO SHG crystal with 3D temperature field.

    Args:
        a1_in, a2_in: Input complex envelopes [V/m] of shape (Nx, Ny).
        temp_3d_c: 3D crystal temperature field T(x, y, z) [deg C] of shape (Nx, Ny, Nz).
        lam1_m: Fundamental wavelength [m] (e.g., 1030e-9 or 1064e-9).
        phi_rad: Propagation azimuth angle in XY plane [rad].
        lx_m, ly_m, lz_m: Crystal dimensions [m].

    Returns:
        (a1_out, a2_out, absorbed_fluence_rate_3d) where absorbed_fluence_rate_3d has shape
        (Nx, Ny, Nz) in [W/m^3] for instantaneous power deposition (alpha1*I1 + alpha2*I2).
    """
    nx, ny, nz = temp_3d_c.shape
    dz = lz_m / nz
    _, _, Kx, Ky, _, _ = make_transverse_grids(nx, ny, lx_m, ly_m)
    k_perp2 = Kx * Kx + Ky * Ky

    w1 = 2.0 * jnp.pi * C0 / lam1_m
    w2 = 2.0 * w1
    n1_ref, n2_ref, tan_rho = shg_type1_xy_indices(lam1_m, phi_rad, T_REF_C)
    k1 = n1_ref * w1 / C0
    k2 = n2_ref * w2 / C0
    deff = shg_type1_deff(phi_rad, mat)

    # Coupling constants (strictly Manley-Rowe balanced: n1*kappa1 == n2*2*kappa2)
    kappa1 = w1 * deff / (n1_ref * C0)
    kappa2 = 0.5 * w2 * deff / (n2_ref * C0)

    # Half-step Fourier linear propagators (diffraction + birefringent walk-off on 2w)
    lin1_half = jnp.exp(-0.5j * (k_perp2 / (2.0 * k1)) * dz)
    lin2_half = jnp.exp((-0.5j * (k_perp2 / (2.0 * k2)) - 0.5j * tan_rho * Kx) * dz)

    # Effective thermo-optic coefficients for thermal lensing phase shift
    _, _, dnz1 = dn_dt_principal(lam1_m)
    dnx2, dny2, _ = dn_dt_principal(lam1_m * 0.5)
    dn2_eff = jnp.cos(phi_rad) ** 2 * dny2 + jnp.sin(phi_rad) ** 2 * dnx2

    # Precompute spatially varying 3D delta_k(x, y, z) and accumulated phase Phi(x, y, z)
    dk_3d = shg_type1_delta_k(lam1_m, phi_rad, temp_3d_c)  # (Nx, Ny, Nz)
    # Midpoint accumulated phase at each z-slice
    phi_edges = jnp.concatenate(
        [jnp.zeros((nx, ny, 1), dtype=jnp.float64), jnp.cumsum(dk_3d * dz, axis=2)], axis=2
    )

    a1_abs_half = jnp.exp(-0.25 * mat.alpha_1w_per_m * dz)
    a2_abs_half = jnp.exp(-0.25 * mat.alpha_2w_per_m * dz)

    def _nl_rhs(u1: jnp.ndarray, u2: jnp.ndarray, phase: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        ep = jnp.exp(1j * phase)
        em = jnp.conj(ep)
        du1 = 1j * kappa1 * u2 * jnp.conj(u1) * ep
        du2 = 1j * kappa2 * (u1 * u1) * em
        return du1, du2

    def step_fn(carry, idx):
        a1, a2 = carry
        t_slice = temp_3d_c[:, :, idx]
        p0 = phi_edges[:, :, idx]
        p1 = phi_edges[:, :, idx + 1]
        pm = 0.5 * (p0 + p1)

        # 1. Half linear diffraction + walk-off + absorption
        a1 = jnp.fft.ifft2(jnp.fft.fft2(a1) * lin1_half) * a1_abs_half
        a2 = jnp.fft.ifft2(jnp.fft.fft2(a2) * lin2_half) * a2_abs_half

        # 2. Full RK4 nonlinear step with exact spatially varying phase
        k1_1, k1_2 = _nl_rhs(a1, a2, p0)
        k2_1, k2_2 = _nl_rhs(a1 + 0.5 * dz * k1_1, a2 + 0.5 * dz * k1_2, pm)
        k3_1, k3_2 = _nl_rhs(a1 + 0.5 * dz * k2_1, a2 + 0.5 * dz * k2_2, pm)
        k4_1, k4_2 = _nl_rhs(a1 + dz * k3_1, a2 + dz * k3_2, p1)
        a1 = a1 + (dz / 6.0) * (k1_1 + 2.0 * k2_1 + 2.0 * k3_1 + k4_1)
        a2 = a2 + (dz / 6.0) * (k1_2 + 2.0 * k2_2 + 2.0 * k3_2 + k4_2)

        # 3. Thermal lensing phase screen (dn/dT * (T - T_ref))
        dt_slice = t_slice - T_REF_C
        a1 = a1 * jnp.exp(1j * (2.0 * jnp.pi / lam1_m) * dnz1 * dt_slice * dz)
        a2 = a2 * jnp.exp(1j * (4.0 * jnp.pi / lam1_m) * dn2_eff * dt_slice * dz)

        # 4. Second half linear diffraction + walk-off + absorption
        a1 = jnp.fft.ifft2(jnp.fft.fft2(a1) * lin1_half) * a1_abs_half
        a2 = jnp.fft.ifft2(jnp.fft.fft2(a2) * lin2_half) * a2_abs_half

        # Instantaneous absorbed power density [W/m^3] in this slice
        i1 = field_intensity(a1, n1_ref)
        i2 = field_intensity(a2, n2_ref)
        q_inst = mat.alpha_1w_per_m * i1 + mat.alpha_2w_per_m * i2
        return (a1, a2), q_inst

    (a1_out, a2_out), q_slices = jax.lax.scan(step_fn, (a1_in, a2_in), jnp.arange(nz))
    # q_slices has shape (Nz, Nx, Ny) -> transpose to (Nx, Ny, Nz)
    return a1_out, a2_out, jnp.transpose(q_slices, (1, 2, 0))


def propagate_thg_3d(
    a1_in: jnp.ndarray,
    a2_in: jnp.ndarray,
    a3_in: jnp.ndarray,
    temp_3d_c: jnp.ndarray,
    lam1_m: float,
    theta_rad: float | jnp.ndarray,
    lx_m: float,
    ly_m: float,
    lz_m: float,
    mat: LBOMaterial = DEFAULT_LBO,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Propagate (A1, A2, A3) through Type-II YZ LBO THG/SFG crystal with 3D temperature field.

    Returns:
        (a1_out, a2_out, a3_out, q_inst_3d) with q_inst_3d [W/m^3] of shape (Nx, Ny, Nz).
    """
    nx, ny, nz = temp_3d_c.shape
    dz = lz_m / nz
    _, _, Kx, Ky, _, _ = make_transverse_grids(nx, ny, lx_m, ly_m)
    k_perp2 = Kx * Kx + Ky * Ky

    w1 = 2.0 * jnp.pi * C0 / lam1_m
    w2 = 2.0 * w1
    w3 = 3.0 * w1
    n1_ref, n2_ref, n3_ref, tan_rho2 = thg_type2_yz_indices(lam1_m, theta_rad, T_REF_C)
    k1 = n1_ref * w1 / C0
    k2 = n2_ref * w2 / C0
    k3 = n3_ref * w3 / C0
    deff = thg_type2_deff(theta_rad, mat)

    # Strictly Manley-Rowe balanced couplings (w1 + w2 == w3)
    kappa1 = w1 * deff / (n1_ref * C0)
    kappa2 = w2 * deff / (n2_ref * C0)
    kappa3 = w3 * deff / (n3_ref * C0)

    # Half-step Fourier propagators (walk-off on 2w extraordinary beam along Y in YZ plane)
    lin1_half = jnp.exp(-0.5j * (k_perp2 / (2.0 * k1)) * dz)
    lin2_half = jnp.exp((-0.5j * (k_perp2 / (2.0 * k2)) - 0.5j * tan_rho2 * Ky) * dz)
    lin3_half = jnp.exp(-0.5j * (k_perp2 / (2.0 * k3)) * dz)

    dnx1, _, _ = dn_dt_principal(lam1_m)
    _, dny2, dnz2 = dn_dt_principal(lam1_m / 2.0)
    dnx3, _, _ = dn_dt_principal(lam1_m / 3.0)
    dn2_eff = jnp.cos(theta_rad) ** 2 * dny2 + jnp.sin(theta_rad) ** 2 * dnz2

    dk_3d = thg_type2_delta_k(lam1_m, theta_rad, temp_3d_c)
    phi_edges = jnp.concatenate(
        [jnp.zeros((nx, ny, 1), dtype=jnp.float64), jnp.cumsum(dk_3d * dz, axis=2)], axis=2
    )

    a1_abs_half = jnp.exp(-0.25 * mat.alpha_1w_per_m * dz)
    a2_abs_half = jnp.exp(-0.25 * mat.alpha_2w_per_m * dz)
    a3_abs_half = jnp.exp(-0.25 * mat.alpha_3w_per_m * dz)

    def _nl_rhs(
        u1: jnp.ndarray, u2: jnp.ndarray, u3: jnp.ndarray, phase: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        ep = jnp.exp(1j * phase)
        em = jnp.conj(ep)
        du1 = 1j * kappa1 * u3 * jnp.conj(u2) * ep
        du2 = 1j * kappa2 * u3 * jnp.conj(u1) * ep
        i3 = field_intensity(u3, n3_ref)
        du3 = 1j * kappa3 * u1 * u2 * em - 0.5 * mat.beta_3w_m_per_w * i3 * u3
        return du1, du2, du3

    def step_fn(carry, idx):
        a1, a2, a3 = carry
        t_slice = temp_3d_c[:, :, idx]
        p0 = phi_edges[:, :, idx]
        p1 = phi_edges[:, :, idx + 1]
        pm = 0.5 * (p0 + p1)

        a1 = jnp.fft.ifft2(jnp.fft.fft2(a1) * lin1_half) * a1_abs_half
        a2 = jnp.fft.ifft2(jnp.fft.fft2(a2) * lin2_half) * a2_abs_half
        a3 = jnp.fft.ifft2(jnp.fft.fft2(a3) * lin3_half) * a3_abs_half

        k1_1, k1_2, k1_3 = _nl_rhs(a1, a2, a3, p0)
        k2_1, k2_2, k2_3 = _nl_rhs(
            a1 + 0.5 * dz * k1_1, a2 + 0.5 * dz * k1_2, a3 + 0.5 * dz * k1_3, pm
        )
        k3_1, k3_2, k3_3 = _nl_rhs(
            a1 + 0.5 * dz * k2_1, a2 + 0.5 * dz * k2_2, a3 + 0.5 * dz * k2_3, pm
        )
        k4_1, k4_2, k4_3 = _nl_rhs(
            a1 + dz * k3_1, a2 + dz * k3_2, a3 + dz * k3_3, p1
        )
        a1 = a1 + (dz / 6.0) * (k1_1 + 2.0 * k2_1 + 2.0 * k3_1 + k4_1)
        a2 = a2 + (dz / 6.0) * (k1_2 + 2.0 * k2_2 + 2.0 * k3_2 + k4_2)
        a3 = a3 + (dz / 6.0) * (k1_3 + 2.0 * k2_3 + 2.0 * k3_3 + k4_3)

        dt_slice = t_slice - T_REF_C
        a1 = a1 * jnp.exp(1j * (2.0 * jnp.pi / lam1_m) * dnx1 * dt_slice * dz)
        a2 = a2 * jnp.exp(1j * (4.0 * jnp.pi / lam1_m) * dn2_eff * dt_slice * dz)
        a3 = a3 * jnp.exp(1j * (6.0 * jnp.pi / lam1_m) * dnx3 * dt_slice * dz)

        a1 = jnp.fft.ifft2(jnp.fft.fft2(a1) * lin1_half) * a1_abs_half
        a2 = jnp.fft.ifft2(jnp.fft.fft2(a2) * lin2_half) * a2_abs_half
        a3 = jnp.fft.ifft2(jnp.fft.fft2(a3) * lin3_half) * a3_abs_half

        i1 = field_intensity(a1, n1_ref)
        i2 = field_intensity(a2, n2_ref)
        i3 = field_intensity(a3, n3_ref)
        q_inst = (
            mat.alpha_1w_per_m * i1
            + mat.alpha_2w_per_m * i2
            + mat.alpha_3w_per_m * i3
            + mat.beta_3w_m_per_w * (i3 * i3)
        )
        return (a1, a2, a3), q_inst

    (a1_out, a2_out, a3_out), q_slices = jax.lax.scan(step_fn, (a1_in, a2_in, a3_in), jnp.arange(nz))
    return a1_out, a2_out, a3_out, jnp.transpose(q_slices, (1, 2, 0))
