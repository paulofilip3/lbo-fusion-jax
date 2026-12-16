"""End-to-end JAX autodiff inverse optimizer for high-repetition-rate LBO IFE harmonic converters.

Uses exact reverse-mode automatic differentiation (`jax.value_and_grad`) through BOTH:
  - 3D nonlinear split-step Fourier + RK4 propagation (SHG + THG), AND
  - The self-consistent 3D steady-state heat diffusion fixed-point loop!

Simultaneously optimizes:
  1. SHG crystal angle detuning (Delta phi_1) -> automatically discovers optimal 1w:2w photon split
  2. THG crystal angle detuning (Delta theta_2) -> compensates mean thermal phase mismatch
  3. Multi-zone axial oven temperature profile T_oven_THG(z) (cubic/linear axial gradient!)
     -> pre-compensates non-uniform axial UV absorption heating toward the crystal exit face!
  4. Optional LIDT peak UV fluence soft-barrier penalty so optimized designs stay damage-safe.
"""

from __future__ import annotations

from functools import lru_cache
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from .coupled import HarmonicCascadeConfig, simulate_cascade_3d
from .materials import (
    DEFAULT_LBO,
    LBOMaterial,
    T_REF_C,
    shg_type1_xy_pm_angle_rad,
    thg_type2_yz_pm_angle_rad,
)

jax.config.update("jax_enable_x64", True)


@lru_cache(maxsize=16)
def _get_compiled_val_and_grad(
    static_cfg: HarmonicCascadeConfig,
    mat: LBOMaterial,
    lidt_penalty_weight: float,
):
    """Compile the 3D optical<->thermal value_and_grad XLA kernel ONCE per geometry/material.

    `rep_rate_hz` is passed as a dynamic traced JAX scalar so sweeping 1 Hz -> 200 Hz
    triggers ZERO XLA recompilations.
    """

    def _loss_and_metrics(params: jnp.ndarray, rep_rate_hz: jnp.ndarray):
        dphi_rad = params[0] * 1e-3
        dth_rad = params[1] * 1e-3
        t_shg_mean_opt = static_cfg.t_oven_shg_c + 20.0 * jnp.tanh(params[2] * 0.25)
        t_thg_mean_opt = static_cfg.t_oven_thg_c + 25.0 * jnp.tanh(params[3] * 0.25)
        t_slope = 10.0 * jnp.tanh(params[4] * 0.25)
        t_quad = 5.0 * jnp.tanh(params[5] * 0.25)

        t_shg_z = jnp.full((static_cfg.nz,), t_shg_mean_opt, dtype=jnp.float64)
        t_thg_z = _oven_profile_from_coeffs(static_cfg.nz, t_thg_mean_opt, t_slope, t_quad)

        out = simulate_cascade_3d(
            static_cfg,
            delta_phi_shg_rad=dphi_rad,
            delta_theta_thg_rad=dth_rad,
            t_oven_shg_z=t_shg_z,
            t_oven_thg_z=t_thg_z,
            rep_rate_hz=rep_rate_hz,
            mat=mat,
        )
        lidt_excess = jnp.maximum(0.0, out["peak_fluence_3w_j_cm2"] - 0.9 * mat.lidt_3w_j_per_cm2)
        loss = -out["eta_thg"] + lidt_penalty_weight * (lidt_excess * lidt_excess)
        return loss, (out, t_shg_mean_opt, t_thg_mean_opt, t_slope, t_quad)

    return jax.jit(jax.value_and_grad(_loss_and_metrics, has_aux=True))


@dataclass(frozen=True)
class OptimizationResult:
    """Comparison of uncompensated baseline vs. JAX autodiff-optimized LBO converter."""

    baseline_eta_thg: float
    optimized_eta_thg: float
    efficiency_gain_abs_pct: float
    efficiency_gain_rel_pct: float
    baseline_uv_power_w: float
    optimized_uv_power_w: float
    baseline_peak_fluence_j_cm2: float
    optimized_peak_fluence_j_cm2: float
    opt_delta_phi_shg_mrad: float
    opt_delta_theta_thg_mrad: float
    opt_oven_shg_mean_c: float
    opt_oven_thg_mean_c: float
    opt_oven_thg_slope_c: float
    opt_oven_thg_quad_c: float
    history_eta_thg: list[float]


def _oven_profile_from_coeffs(
    nz: int, mean_c: jnp.ndarray, slope_c: jnp.ndarray, quad_c: jnp.ndarray
) -> jnp.ndarray:
    """Smooth 3-zone axial oven temperature profile along normalized z in [-1, 1]."""
    z_norm = jnp.linspace(-1.0, 1.0, nz)
    return mean_c + slope_c * z_norm + quad_c * (z_norm * z_norm - 1.0 / 3.0)


def optimize_lbo_converter(
    cfg: HarmonicCascadeConfig,
    mat: LBOMaterial = DEFAULT_LBO,
    *,
    steps: int = 30,
    lr: float = 0.08,
    lidt_penalty_weight: float = 0.05,
) -> OptimizationResult:
    """Physics-informed warm-start + Adam gradient ascent via cached `jax.value_and_grad`."""
    from dataclasses import replace

    lam1_m = cfg.lam1_nm * 1e-9
    # Canonical static key (strip rep_rate_hz & initial detunings so XLA cache hits across sweeps!)
    static_cfg = replace(cfg, name="cached", rep_rate_hz=1.0, delta_phi_shg_mrad=0.0, delta_theta_thg_mrad=0.0)
    val_and_grad = _get_compiled_val_and_grad(static_cfg, mat, float(lidt_penalty_weight))
    rep_arr = jnp.asarray(cfg.rep_rate_hz, dtype=jnp.float64)

    base_params = jnp.array([cfg.delta_phi_shg_mrad, cfg.delta_theta_thg_mrad, 0.0, 0.0, 0.0, 0.0])
    (_, (base_out, _, _, _, _)), _ = val_and_grad(base_params, rep_arr)

    # Physics-informed thermal feedforward to enter the main sinc^2 phase-matching basin:
    t_shg_mean = float(jnp.mean(base_out["shg_temp_center_z"]))
    t_thg_mean = float(jnp.mean(base_out["thg_temp_center_z"]))
    phi_cold = float(shg_type1_xy_pm_angle_rad(lam1_m, T_REF_C))
    th_cold = float(thg_type2_yz_pm_angle_rad(lam1_m, T_REF_C))
    dphi_ff_mrad = (float(shg_type1_xy_pm_angle_rad(lam1_m, t_shg_mean)) - phi_cold) * 1e3
    dth_ff_mrad = (float(thg_type2_yz_pm_angle_rad(lam1_m, t_thg_mean)) - th_cold) * 1e3

    candidates = [
        jnp.array([cfg.delta_phi_shg_mrad + 0.05, cfg.delta_theta_thg_mrad, 0.0, 0.0, 0.0, 0.0]),
        jnp.array([dphi_ff_mrad + 0.25, dth_ff_mrad, 0.0, 0.0, 0.0, 0.0]),
        jnp.array([dphi_ff_mrad + 0.25, 1.5 * dth_ff_mrad, 0.0, -0.5, -0.3, 0.0]),
        jnp.array([dphi_ff_mrad - 0.25, 1.5 * dth_ff_mrad, 0.0, -0.5, -0.3, 0.0]),
    ]
    best_init_eta = -1.0
    params = candidates[0]
    for cand in candidates:
        (_, (cand_out, _, _, _, _)), _ = val_and_grad(cand, rep_arr)
        ce = float(cand_out["eta_thg"])
        if ce > best_init_eta:
            best_init_eta = ce
            params = cand

    m = jnp.zeros_like(params)
    v = jnp.zeros_like(params)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_eta = float(base_out["eta_thg"])
    best_params = params
    best_meta = (base_out, float(cfg.t_oven_shg_c), float(cfg.t_oven_thg_c), 0.0, 0.0)
    history: list[float] = [best_eta]

    for step in range(1, steps + 1):
        (_, (out, tshg, tm, ts, tq)), grads = val_and_grad(params, rep_arr)
        eta_val = float(out["eta_thg"])
        history.append(eta_val)
        if eta_val > best_eta:
            best_eta = eta_val
            best_params = params
            best_meta = (out, float(tshg), float(tm), float(ts), float(tq))

        m = beta1 * m + (1.0 - beta1) * grads
        v = beta2 * v + (1.0 - beta2) * (grads * grads)
        m_hat = m / (1.0 - beta1**step)
        v_hat = v / (1.0 - beta2**step)
        params = params - lr * m_hat / (jnp.sqrt(v_hat) + eps)

    opt_out, tshg_opt, tm_opt, ts_opt, tq_opt = best_meta
    base_eta = float(base_out["eta_thg"])
    opt_eta = float(opt_out["eta_thg"])

    return OptimizationResult(
        baseline_eta_thg=base_eta,
        optimized_eta_thg=opt_eta,
        efficiency_gain_abs_pct=(opt_eta - base_eta) * 100.0,
        efficiency_gain_rel_pct=100.0 * (opt_eta - base_eta) / max(1e-9, base_eta),
        baseline_uv_power_w=float(base_out["avg_uv_power_w"]),
        optimized_uv_power_w=float(opt_out["avg_uv_power_w"]),
        baseline_peak_fluence_j_cm2=float(base_out["peak_fluence_3w_j_cm2"]),
        optimized_peak_fluence_j_cm2=float(opt_out["peak_fluence_3w_j_cm2"]),
        opt_delta_phi_shg_mrad=float(best_params[0]),
        opt_delta_theta_thg_mrad=float(best_params[1]),
        opt_oven_shg_mean_c=tshg_opt,
        opt_oven_thg_mean_c=tm_opt,
        opt_oven_thg_slope_c=ts_opt,
        opt_oven_thg_quad_c=tq_opt,
        history_eta_thg=history,
    )
