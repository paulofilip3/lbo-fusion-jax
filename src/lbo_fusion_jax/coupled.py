"""Self-consistent 3D coupled thermal-nonlinear SHG + THG cascade solver in JAX.

Couples:
  1. Temporal quadrature over ns Gaussian pulses (parallelized via jax.vmap)
  2. 3D split-step Fourier + RK4 propagation through LBO1 (Type-I SHG) and LBO2 (Type-II THG)
  3. Average volumetric heat deposition Q(x,y,z) = f_rep * integral(q_inst(x,y,z,t) dt)
  4. Exact O(N log N) 3D DST + Thomas heat diffusion solver -> updated T(x,y,z)
  5. Fixed-point iteration until thermal-optical self-consistency (fully differentiable via jax.grad!)
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from .materials import (
    DEFAULT_LBO,
    LBOMaterial,
    T_REF_C,
    shg_type1_xy_indices,
    shg_type1_xy_pm_angle_rad,
    thg_type2_yz_indices,
    thg_type2_yz_pm_angle_rad,
)
from .propagator import (
    amplitude_from_intensity,
    field_intensity,
    make_transverse_grids,
    propagate_shg_3d,
    propagate_thg_3d,
    super_gaussian_profile,
)
from .thermal import solve_3d_heat_equation

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class HarmonicCascadeConfig:
    """Physical and numerical configuration for an LBO SHG -> THG laser-fusion beamline."""

    name: str
    lam1_nm: float = 1030.0
    pulse_energy_j: float = 7.5
    pulse_fwhm_ns: float = 8.0
    rep_rate_hz: float = 10.0
    # Spatial beam profile (square or circular super-Gaussian)
    beam_width_x_mm: float = 18.0  # Full width (2 * w_x)
    beam_width_y_mm: float = 18.0
    super_gaussian_order: float = 10.0
    square_beam: bool = True
    # Crystal 1 (SHG Type-I XY) & Crystal 2 (THG Type-II YZ)
    aperture_x_mm: float = 30.0
    aperture_y_mm: float = 30.0
    l_shg_mm: float = 20.0
    l_thg_mm: float = 20.0
    # Angle detunings from exact room-temperature phase-matching [mrad]
    delta_phi_shg_mrad: float = 0.0
    delta_theta_thg_mrad: float = 0.0
    # Oven temperatures & face cooling
    t_oven_shg_c: float = 20.0
    t_oven_thg_c: float = 20.0
    t_amb_c: float = 20.0
    h_face_w_per_m2k: float = 80.0  # Gas/He convective face cooling
    # Surface coating transmission per crystal (2 faces)
    coating_transmission_per_crystal: float = 0.990
    # Numerical discretization (fast on CPU, accurate for 3D beam + thermal gradients)
    nx: int = 24
    ny: int = 24
    nz: int = 20
    n_time_slices: int = 7
    thermal_iters: int = 4


def _temporal_pulse_weights(fwhm_s: float, n_slices: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Gauss-Hermite-like symmetric quadrature over Gaussian pulse exp(-4 ln(2) (t/fwhm)^2).

    Returns (rel_intensity_t, dt_weights_s) such that:
        sum(rel_intensity_t * dt_weights_s) == fwhm_s * sqrt(pi / (4 * ln(2))) (exact Gaussian integral).
    """
    sigma_t = fwhm_s / (2.0 * jnp.sqrt(2.0 * jnp.log(2.0)))
    if n_slices == 1:
        t_eff = fwhm_s * jnp.sqrt(jnp.pi / (4.0 * jnp.log(2.0)))
        return jnp.array([1.0]), jnp.array([t_eff])
    t_max = 2.6 * sigma_t
    t_grid = jnp.linspace(-t_max, t_max, n_slices)
    dt = t_grid[1] - t_grid[0]
    rel = jnp.exp(-0.5 * (t_grid / sigma_t) ** 2)
    # Normalize weights so discrete time integral matches exact continuous Gaussian energy
    exact_area = sigma_t * jnp.sqrt(2.0 * jnp.pi)
    dt_weights = jnp.full(n_slices, dt) * (exact_area / jnp.sum(rel * dt))
    return rel, dt_weights


def build_input_beam(
    cfg: HarmonicCascadeConfig,
    lam1_m: float,
    phi_shg: float | jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, float, float]:
    """Build normalized spatial intensity profile and peak temporal intensity for input pulse."""
    lx = cfg.aperture_x_mm * 1e-3
    ly = cfg.aperture_y_mm * 1e-3
    X, Y, _, _, dx, dy = make_transverse_grids(cfg.nx, cfg.ny, lx, ly)
    spatial_env = super_gaussian_profile(
        X,
        Y,
        w_x_m=0.5 * cfg.beam_width_x_mm * 1e-3,
        w_y_m=0.5 * cfg.beam_width_y_mm * 1e-3,
        order_m=cfg.super_gaussian_order,
        square=cfg.square_beam,
    )
    rel_t, dt_weights = _temporal_pulse_weights(cfg.pulse_fwhm_ns * 1e-9, cfg.n_time_slices)
    spatial_area_m2 = jnp.sum(spatial_env) * dx * dy
    temporal_eff_s = jnp.sum(rel_t * dt_weights)
    # Peak intensity I0 [W/m^2] such that integral I(x,y,t) dx dy dt == pulse_energy_j
    i_peak = cfg.pulse_energy_j / (spatial_area_m2 * temporal_eff_s)
    i_xy_peak = i_peak * spatial_env
    return i_xy_peak, rel_t, dt_weights, dx, dy


def simulate_shg_stage(
    i1_xy_peak: jnp.ndarray,
    rel_t: jnp.ndarray,
    dt_weights: jnp.ndarray,
    dx: float,
    dy: float,
    cfg: HarmonicCascadeConfig,
    phi_shg: float | jnp.ndarray,
    t_oven_z: jnp.ndarray,
    lz_shg_m: float | jnp.ndarray,
    mat: LBOMaterial = DEFAULT_LBO,
    rep_rate_hz: float | jnp.ndarray | None = None,
) -> dict[str, jnp.ndarray]:
    """Self-consistent 3D optical + thermal solver for Stage 1 (Type-I XY SHG)."""
    lam1_m = cfg.lam1_nm * 1e-9
    lx = cfg.aperture_x_mm * 1e-3
    ly = cfg.aperture_y_mm * 1e-3
    rep_hz = cfg.rep_rate_hz if rep_rate_hz is None else rep_rate_hz
    n1_ref, n2_ref, _ = shg_type1_xy_indices(lam1_m, phi_shg, T_REF_C)
    surf_amp = jnp.sqrt(cfg.coating_transmission_per_crystal)

    a1_slices = jax.vmap(lambda rt: amplitude_from_intensity(i1_xy_peak * rt, n1_ref) * surf_amp)(
        rel_t
    ).astype(jnp.complex128)
    a2_zero = jnp.zeros_like(a1_slices)

    temp_init = jnp.broadcast_to(t_oven_z[None, None, :], (cfg.nx, cfg.ny, cfg.nz))

    def _run_optical(temp_3d):
        a1_out, a2_out, q_inst_t = jax.vmap(
            lambda u1, u2: propagate_shg_3d(u1, u2, temp_3d, lam1_m, phi_shg, lx, ly, lz_shg_m, mat)
        )(a1_slices, a2_zero)
        # Average volumetric heat load Q(x,y,z) [W/m^3] = f_rep * sum_t(q_inst_t * dt_w)
        q_avg = rep_hz * jnp.tensordot(dt_weights, q_inst_t, axes=([0], [0]))
        return a1_out, a2_out, q_avg

    def _thermal_step(temp_3d, _):
        _, _, q_avg = _run_optical(temp_3d)
        temp_next = solve_3d_heat_equation(
            q_avg,
            lx_m=lx,
            ly_m=ly,
            lz_m=lz_shg_m,
            k_thermal=mat.k_thermal_w_per_mk,
            t_oven_z=t_oven_z,
            h_face_w_per_m2k=cfg.h_face_w_per_m2k,
            t_amb_c=cfg.t_amb_c,
        )
        return temp_next, jnp.max(jnp.abs(temp_next - temp_3d))

    temp_final, residuals = jax.lax.scan(_thermal_step, temp_init, None, length=cfg.thermal_iters)
    a1_out, a2_out, q_avg = _run_optical(temp_final)

    # Energy accounting [J]
    i1_out_t = field_intensity(a1_out, n1_ref)
    i2_out_t = field_intensity(a2_out, n2_ref)
    f1_out_xy = jnp.tensordot(dt_weights, i1_out_t, axes=([0], [0]))  # [J/m^2]
    f2_out_xy = jnp.tensordot(dt_weights, i2_out_t, axes=([0], [0]))
    e1_out = jnp.sum(f1_out_xy) * dx * dy
    e2_out = jnp.sum(f2_out_xy) * dx * dy
    eta_shg = e2_out / cfg.pulse_energy_j

    return {
        "a1_out_t": a1_out,
        "a2_out_t": a2_out,
        "temp_3d_c": temp_final,
        "q_avg_3d": q_avg,
        "thermal_residual_k": residuals[-1],
        "e1_out_j": e1_out,
        "e2_out_j": e2_out,
        "eta_shg": eta_shg,
        "delta_t_max_k": jnp.max(temp_final) - jnp.min(t_oven_z),
        "peak_fluence_2w_j_cm2": jnp.max(f2_out_xy) * 1e-4,
    }


def simulate_cascade_3d(
    cfg: HarmonicCascadeConfig,
    *,
    delta_phi_shg_rad: float | jnp.ndarray | None = None,
    delta_theta_thg_rad: float | jnp.ndarray | None = None,
    t_oven_shg_z: jnp.ndarray | None = None,
    t_oven_thg_z: jnp.ndarray | None = None,
    lz_shg_m: float | jnp.ndarray | None = None,
    lz_thg_m: float | jnp.ndarray | None = None,
    rep_rate_hz: float | jnp.ndarray | None = None,
    mat: LBOMaterial = DEFAULT_LBO,
) -> dict[str, jnp.ndarray]:
    """Full differentiable 3D coupled thermal-nonlinear SHG -> THG simulation."""
    lam1_m = cfg.lam1_nm * 1e-9
    lx = cfg.aperture_x_mm * 1e-3
    ly = cfg.aperture_y_mm * 1e-3
    rep_hz = cfg.rep_rate_hz if rep_rate_hz is None else rep_rate_hz

    phi0 = shg_type1_xy_pm_angle_rad(lam1_m, T_REF_C)
    th0 = thg_type2_yz_pm_angle_rad(lam1_m, T_REF_C)

    dphi = (cfg.delta_phi_shg_mrad * 1e-3) if delta_phi_shg_rad is None else delta_phi_shg_rad
    dth = (cfg.delta_theta_thg_mrad * 1e-3) if delta_theta_thg_rad is None else delta_theta_thg_rad
    phi_shg = phi0 + dphi
    theta_thg = th0 + dth

    t_shg_z = (
        jnp.full((cfg.nz,), cfg.t_oven_shg_c, dtype=jnp.float64)
        if t_oven_shg_z is None
        else t_oven_shg_z
    )
    t_thg_z = (
        jnp.full((cfg.nz,), cfg.t_oven_thg_c, dtype=jnp.float64)
        if t_oven_thg_z is None
        else t_oven_thg_z
    )
    l1 = (cfg.l_shg_mm * 1e-3) if lz_shg_m is None else lz_shg_m
    l2 = (cfg.l_thg_mm * 1e-3) if lz_thg_m is None else lz_thg_m

    i1_xy_peak, rel_t, dt_weights, dx, dy = build_input_beam(cfg, lam1_m, phi_shg)

    # --- Stage 1: SHG ---
    shg = simulate_shg_stage(
        i1_xy_peak, rel_t, dt_weights, dx, dy, cfg, phi_shg, t_shg_z, l1, mat, rep_rate_hz=rep_hz
    )

    # --- Stage 2: THG/SFG (preserve flux across crystal interface index change) ---
    n1_shg, n2_shg, _ = shg_type1_xy_indices(lam1_m, phi_shg, T_REF_C)
    n1_thg, n2_thg, n3_thg, _ = thg_type2_yz_indices(lam1_m, theta_thg, T_REF_C)
    surf_amp = jnp.sqrt(cfg.coating_transmission_per_crystal)
    a1_thg_in = shg["a1_out_t"] * jnp.sqrt(n1_shg / n1_thg) * surf_amp
    a2_thg_in = shg["a2_out_t"] * jnp.sqrt(n2_shg / n2_thg) * surf_amp
    a3_zero = jnp.zeros_like(a1_thg_in)

    temp2_init = jnp.broadcast_to(t_thg_z[None, None, :], (cfg.nx, cfg.ny, cfg.nz))

    def _run_thg_optical(temp_3d):
        u1, u2, u3, q_inst_t = jax.vmap(
            lambda a1, a2, a3: propagate_thg_3d(
                a1, a2, a3, temp_3d, lam1_m, theta_thg, lx, ly, l2, mat
            )
        )(a1_thg_in, a2_thg_in, a3_zero)
        q_avg = rep_hz * jnp.tensordot(dt_weights, q_inst_t, axes=([0], [0]))
        return u1, u2, u3, q_avg

    def _thg_thermal_step(temp_3d, _):
        _, _, _, q_avg = _run_thg_optical(temp_3d)
        temp_next = solve_3d_heat_equation(
            q_avg,
            lx_m=lx,
            ly_m=ly,
            lz_m=l2,
            k_thermal=mat.k_thermal_w_per_mk,
            t_oven_z=t_thg_z,
            h_face_w_per_m2k=cfg.h_face_w_per_m2k,
            t_amb_c=cfg.t_amb_c,
        )
        return temp_next, jnp.max(jnp.abs(temp_next - temp_3d))

    temp2_final, res2 = jax.lax.scan(_thg_thermal_step, temp2_init, None, length=cfg.thermal_iters)
    u1_out, u2_out, u3_out, q2_avg = _run_thg_optical(temp2_final)

    f1_xy = jnp.tensordot(dt_weights, field_intensity(u1_out, n1_thg), axes=([0], [0]))
    f2_xy = jnp.tensordot(dt_weights, field_intensity(u2_out, n2_thg), axes=([0], [0]))
    f3_xy = jnp.tensordot(dt_weights, field_intensity(u3_out, n3_thg), axes=([0], [0]))

    e1_final = jnp.sum(f1_xy) * dx * dy
    e2_final = jnp.sum(f2_xy) * dx * dy
    e3_final = jnp.sum(f3_xy) * dx * dy
    eta_thg = e3_final / cfg.pulse_energy_j
    peak_f3_j_cm2 = jnp.max(f3_xy) * 1e-4
    # Spatial beam flatness in the central top-hat region (mean/peak ratio)
    uv_fill_factor = jnp.mean(f3_xy) / jnp.maximum(1e-12, jnp.max(f3_xy))

    return {
        "eta_shg": shg["eta_shg"],
        "eta_thg": eta_thg,
        "e1_final_j": e1_final,
        "e2_final_j": e2_final,
        "e3_final_j": e3_final,
        "avg_uv_power_w": e3_final * rep_hz,
        "peak_fluence_3w_j_cm2": peak_f3_j_cm2,
        "uv_fill_factor": uv_fill_factor,
        "shg_delta_t_max_k": shg["delta_t_max_k"],
        "thg_delta_t_max_k": jnp.max(temp2_final) - jnp.min(t_thg_z),
        "shg_temp_center_z": shg["temp_3d_c"][cfg.nx // 2, cfg.ny // 2, :],
        "thg_temp_center_z": temp2_final[cfg.nx // 2, cfg.ny // 2, :],
        "shg_thermal_residual_k": shg["thermal_residual_k"],
        "thg_thermal_residual_k": res2[-1],
        "fluence_3w_xy_j_cm2": f3_xy * 1e-4,
    }
