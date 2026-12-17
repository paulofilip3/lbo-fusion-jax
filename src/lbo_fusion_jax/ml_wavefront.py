"""ML Model 1: Differentiable Neural Implicit Wavefront & Spatial Phase-Mask Pre-Shaper (SIREN/MLP).

Real high-energy IFE pump lasers (DiPOLE/HiLASE/NIF) exhibit spatial Zernike wavefront aberrations
(defocus, astigmatism, spherical aberration, coma) PLUS 3D self-induced thermal lensing in LBO,
causing severe UV conversion loss and dangerous hot-spot fluence spikes near LIDT.

This module trains a smooth coordinate neural network (Fourier-Feature SIREN MLP) end-to-end
through the aberrated 3D coupled thermal-nonlinear LBO solver via `jax.value_and_grad`:
  f_theta(x, y) -> (Delta_phi_SLM(x, y), energy-conserving apodization m(x, y))

The network learns to simultaneously cancel input Zernike aberrations AND pre-compensate 3D
crystal thermal lensing & birefringent walk-off while respecting strict pulse-energy conservation
and spatial smoothness (physically realizable on a deformable mirror / SLM).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .coupled import HarmonicCascadeConfig, _temporal_pulse_weights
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
class WavefrontMLResult:
    """Quantitative comparison of Ideal vs. Aberrated vs. SIREN Neural-SLM Pre-Shaped beamline."""

    aberration_rms_waves: float
    ideal_flat_eta_thg_pct: float
    aberrated_uncomp_eta_thg_pct: float
    siren_slm_eta_thg_pct: float
    efficiency_recovered_pts: float
    aberrated_peak_fluence_j_cm2: float
    siren_peak_fluence_j_cm2: float
    hotspot_reduction_pct: float
    residual_phase_rms_waves: float
    train_steps: int
    history_eta_thg_pct: list[float]
    history_peak_fluence_j_cm2: list[float]


def zernike_pump_aberration(
    X: jnp.ndarray,
    Y: jnp.ndarray,
    w_beam_m: float,
    *,
    defocus_rad: float = 2.6,
    astig_rad: float = 2.2,
    spherical_rad: float = 1.6,
    coma_rad: float = 1.2,
) -> jnp.ndarray:
    """Realistic multi-mode Zernike wavefront aberration [rad] across normalized pump aperture."""
    u = X / w_beam_m
    v = Y / w_beam_m
    r2 = jnp.clip(u * u + v * v, 0.0, 2.2)
    r4 = r2 * r2
    z_defocus = 2.0 * r2 - 1.0
    z_astig = u * u - v * v
    z_sph = 6.0 * r4 - 6.0 * r2 + 1.0
    z_coma = (3.0 * r2 - 2.0) * u
    return (
        defocus_rad * z_defocus
        + astig_rad * z_astig
        + spherical_rad * z_sph
        + coma_rad * z_coma
    )


def _fourier_features(xn: jnp.ndarray, yn: jnp.ndarray) -> jnp.ndarray:
    """Smooth low-order Fourier + polynomial coordinate features (physical DM actuator bandwidth)."""
    feats = [xn, yn, xn * xn, yn * yn, xn * yn]
    for k in (1.0, 2.0, 3.0):
        feats.extend(
            [
                jnp.sin(k * jnp.pi * xn),
                jnp.cos(k * jnp.pi * xn),
                jnp.sin(k * jnp.pi * yn),
                jnp.cos(k * jnp.pi * yn),
            ]
        )
    return jnp.stack(feats, axis=-1)  # (Nx, Ny, 17)


def init_siren_params(key: jax.Array, in_dim: int = 17, hidden: int = 32) -> dict[str, jnp.ndarray]:
    """Initialize 3-layer Fourier-SIREN coordinate network (zero-initialized output head = identity start)."""
    k1, k2, k3 = jax.random.split(key, 3)
    w1 = jax.random.normal(k1, (in_dim, hidden), dtype=jnp.float64) * jnp.sqrt(2.0 / in_dim)
    b1 = jnp.zeros((hidden,), dtype=jnp.float64)
    w2 = jax.random.normal(k2, (hidden, hidden), dtype=jnp.float64) * jnp.sqrt(2.0 / hidden)
    b2 = jnp.zeros((hidden,), dtype=jnp.float64)
    # Near-zero output head so epoch 0 starts cleanly at the aberrated baseline
    w3 = jax.random.normal(k3, (hidden, 2), dtype=jnp.float64) * 1e-3
    b3 = jnp.zeros((2,), dtype=jnp.float64)
    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "w3": w3, "b3": b3}


def forward_siren_mask(
    params: dict[str, jnp.ndarray],
    feat_grid: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Predict smooth SLM phase mask [rad] and bounded amplitude modulation factor."""
    h1 = jnp.sin(feat_grid @ params["w1"] + params["b1"])
    h2 = jnp.tanh(h1 @ params["w2"] + params["b2"])
    out = h2 @ params["w3"] + params["b3"]
    # Bounded +/- 3*pi phase dynamic range (realistic high-stroke deformable mirror / LCOS SLM)
    phase_slm = 3.0 * jnp.pi * jnp.tanh(out[:, :, 0] * 0.5)
    # Bounded +/- 18% amplitude shaping (renormalized downstream to strictly conserve pulse energy!)
    amp_mod = 1.0 + 0.18 * jnp.tanh(out[:, :, 1])
    return phase_slm, amp_mod


def simulate_aberrated_cascade_3d(
    cfg: HarmonicCascadeConfig,
    phase_total_xy: jnp.ndarray,
    amp_mod_xy: jnp.ndarray,
    *,
    delta_phi_shg_rad: float | jnp.ndarray = 0.0,
    delta_theta_thg_rad: float | jnp.ndarray = 0.0,
    mat: LBOMaterial = DEFAULT_LBO,
) -> dict[str, jnp.ndarray]:
    """3D coupled thermal-nonlinear LBO cascade with arbitrary 2D input wavefront phase & apodization.

    Strictly conserves total input pulse energy E_in regardless of `amp_mod_xy`.
    """
    lam1_m = cfg.lam1_nm * 1e-9
    lx = cfg.aperture_x_mm * 1e-3
    ly = cfg.aperture_y_mm * 1e-3
    X, Y, _, _, dx, dy = make_transverse_grids(cfg.nx, cfg.ny, lx, ly)

    base_env = super_gaussian_profile(
        X,
        Y,
        w_x_m=0.5 * cfg.beam_width_x_mm * 1e-3,
        w_y_m=0.5 * cfg.beam_width_y_mm * 1e-3,
        order_m=cfg.super_gaussian_order,
        square=cfg.square_beam,
    )
    shaped_env = base_env * (amp_mod_xy * amp_mod_xy)
    rel_t, dt_weights = _temporal_pulse_weights(cfg.pulse_fwhm_ns * 1e-9, cfg.n_time_slices)
    # Strict pulse energy conservation: integral I(x,y,t) dx dy dt == cfg.pulse_energy_j
    i_peak = cfg.pulse_energy_j / (jnp.sum(shaped_env) * dx * dy * jnp.sum(rel_t * dt_weights))
    i1_xy_peak = i_peak * shaped_env

    phi_shg = shg_type1_xy_pm_angle_rad(lam1_m, T_REF_C) + delta_phi_shg_rad
    th_thg = thg_type2_yz_pm_angle_rad(lam1_m, T_REF_C) + delta_theta_thg_rad
    n1_shg, n2_shg, _ = shg_type1_xy_indices(lam1_m, phi_shg, T_REF_C)
    n1_thg, n2_thg, n3_thg, _ = thg_type2_yz_indices(lam1_m, th_thg, T_REF_C)
    surf_amp = jnp.sqrt(cfg.coating_transmission_per_crystal)

    phase_factor = jnp.exp(1j * phase_total_xy)
    a1_slices = jax.vmap(
        lambda rt: amplitude_from_intensity(i1_xy_peak * rt, n1_shg) * surf_amp * phase_factor
    )(rel_t)
    a2_zero = jnp.zeros_like(a1_slices)

    # --- Stage 1: SHG (with 3D thermal coupling) ---
    l1 = cfg.l_shg_mm * 1e-3
    t1_oven = jnp.full((cfg.nz,), cfg.t_oven_shg_c, dtype=jnp.float64)
    t1_init = jnp.broadcast_to(t1_oven[None, None, :], (cfg.nx, cfg.ny, cfg.nz))

    def _run_shg(t3d):
        o1, o2, qi = jax.vmap(
            lambda u1, u2: propagate_shg_3d(u1, u2, t3d, lam1_m, phi_shg, lx, ly, l1, mat)
        )(a1_slices, a2_zero)
        return o1, o2, cfg.rep_rate_hz * jnp.tensordot(dt_weights, qi, axes=([0], [0]))

    def _shg_tstep(t3d, _):
        _, _, q = _run_shg(t3d)
        return (
            solve_3d_heat_equation(
                q, lx, ly, l1, mat.k_thermal_w_per_mk, t1_oven, cfg.h_face_w_per_m2k, cfg.t_amb_c
            ),
            None,
        )

    t1_fin, _ = jax.lax.scan(_shg_tstep, t1_init, None, length=cfg.thermal_iters)
    a1_out, a2_out, _ = _run_shg(t1_fin)

    # --- Stage 2: THG (with 3D thermal coupling) ---
    l2 = cfg.l_thg_mm * 1e-3
    a1_in2 = a1_out * jnp.sqrt(n1_shg / n1_thg) * surf_amp
    a2_in2 = a2_out * jnp.sqrt(n2_shg / n2_thg) * surf_amp
    a3_zero = jnp.zeros_like(a1_in2)
    t2_oven = jnp.full((cfg.nz,), cfg.t_oven_thg_c, dtype=jnp.float64)
    t2_init = jnp.broadcast_to(t2_oven[None, None, :], (cfg.nx, cfg.ny, cfg.nz))

    def _run_thg(t3d):
        o1, o2, o3, qi = jax.vmap(
            lambda u1, u2, u3: propagate_thg_3d(u1, u2, u3, t3d, lam1_m, th_thg, lx, ly, l2, mat)
        )(a1_in2, a2_in2, a3_zero)
        return o1, o2, o3, cfg.rep_rate_hz * jnp.tensordot(dt_weights, qi, axes=([0], [0]))

    def _thg_tstep(t3d, _):
        _, _, _, q = _run_thg(t3d)
        return (
            solve_3d_heat_equation(
                q, lx, ly, l2, mat.k_thermal_w_per_mk, t2_oven, cfg.h_face_w_per_m2k, cfg.t_amb_c
            ),
            None,
        )

    t2_fin, _ = jax.lax.scan(_thg_tstep, t2_init, None, length=cfg.thermal_iters)
    _, _, u3_out, _ = _run_thg(t2_fin)

    f3_xy = jnp.tensordot(dt_weights, field_intensity(u3_out, n3_thg), axes=([0], [0]))
    e3 = jnp.sum(f3_xy) * dx * dy
    return {
        "eta_thg": e3 / cfg.pulse_energy_j,
        "peak_fluence_3w_j_cm2": jnp.max(f3_xy) * 1e-4,
        "fluence_3w_xy_j_cm2": f3_xy * 1e-4,
    }


def train_siren_wavefront_preshaper(
    cfg: HarmonicCascadeConfig,
    *,
    mat: LBOMaterial = DEFAULT_LBO,
    steps: int = 35,
    lr: float = 0.035,
    seed: int = 42,
    save_weights_path: Path | None = None,
) -> WavefrontMLResult:
    """Train the SIREN coordinate MLP end-to-end through the 3D aberrated LBO solver."""
    lx = cfg.aperture_x_mm * 1e-3
    ly = cfg.aperture_y_mm * 1e-3
    X, Y, _, _, _, _ = make_transverse_grids(cfg.nx, cfg.ny, lx, ly)
    w_beam = 0.5 * cfg.beam_width_x_mm * 1e-3

    # Build realistic strongly aberrated pump wavefront (astigmatism + defocus + spherical + coma)
    # Scale strong enough to induce real Fresnel diffraction ripples & phase-mismatch losses
    aberr_xy = zernike_pump_aberration(
        X, Y, w_beam, defocus_rad=18.0, astig_rad=14.0, spherical_rad=8.0, coma_rad=6.0
    )
    in_beam_mask = (jnp.abs(X) <= w_beam) & (jnp.abs(Y) <= w_beam)
    aberr_centered = aberr_xy - jnp.mean(jnp.where(in_beam_mask, aberr_xy, 0.0))
    aberr_rms_waves = float(
        jnp.sqrt(jnp.sum(jnp.where(in_beam_mask, aberr_centered**2, 0.0)) / jnp.sum(in_beam_mask))
        / (2.0 * jnp.pi)
    )

    xn = X / (0.5 * lx)
    yn = Y / (0.5 * ly)
    feat_grid = _fourier_features(xn, yn)
    ones = jnp.ones_like(X)
    zeros = jnp.zeros_like(X)

    # Use optimal small SHG detuning (~0.35 mrad) so ideal beam sits in high-THG regime
    dphi0 = cfg.delta_phi_shg_mrad * 1e-3
    dth0 = cfg.delta_theta_thg_mrad * 1e-3

    ideal_out = simulate_aberrated_cascade_3d(
        cfg, zeros, ones, delta_phi_shg_rad=dphi0, delta_theta_thg_rad=dth0, mat=mat
    )
    aberr_out = simulate_aberrated_cascade_3d(
        cfg, aberr_xy, ones, delta_phi_shg_rad=dphi0, delta_theta_thg_rad=dth0, mat=mat
    )

    def _loss_fn(state: dict[str, jnp.ndarray]):
        phase_slm, amp_mod = forward_siren_mask(state, feat_grid)
        # Allow high-stroke phase correction (multi-wave DM stroke)
        phase_total = aberr_xy + 3.0 * phase_slm
        out = simulate_aberrated_cascade_3d(
            cfg,
            phase_total,
            amp_mod,
            delta_phi_shg_rad=state["dphi_rad"],
            delta_theta_thg_rad=state["dth_rad"],
            mat=mat,
        )
        # Soft hot-spot suppression + actuator smoothness regularization
        hotspot_pen = 0.008 * jnp.maximum(0.0, out["peak_fluence_3w_j_cm2"] - 3.8) ** 2
        grad_x = jnp.diff(phase_slm, axis=0)
        grad_y = jnp.diff(phase_slm, axis=1)
        smooth_pen = 1e-4 * (jnp.mean(grad_x**2) + jnp.mean(grad_y**2))
        loss = -out["eta_thg"] + hotspot_pen + smooth_pen
        return loss, (out, phase_total)

    vg = jax.jit(jax.value_and_grad(_loss_fn, has_aux=True))

    net_params = init_siren_params(jax.random.PRNGKey(seed))
    state = {
        **net_params,
        "dphi_rad": jnp.asarray(dphi0, dtype=jnp.float64),
        "dth_rad": jnp.asarray(dth0, dtype=jnp.float64),
    }
    m = jax.tree_util.tree_map(jnp.zeros_like, state)
    v = jax.tree_util.tree_map(jnp.zeros_like, state)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_eta = float(aberr_out["eta_thg"])
    best_out = aberr_out
    best_phase = aberr_xy
    best_state = state
    hist_eta = [round(best_eta * 100.0, 2)]
    hist_f = [round(float(aberr_out["peak_fluence_3w_j_cm2"]), 2)]

    for step in range(1, steps + 1):
        (_, (out, p_tot)), grads = vg(state)
        eta_v = float(out["eta_thg"])
        hist_eta.append(round(eta_v * 100.0, 2))
        hist_f.append(round(float(out["peak_fluence_3w_j_cm2"]), 2))
        if eta_v > best_eta:
            best_eta = eta_v
            best_out = out
            best_phase = p_tot
            best_state = state

        # Different LR for scalar angles (smaller) vs neural network weights
        def _adam_update(p, g, m_i, v_i, key_name):
            lr_k = 1.5e-4 if key_name in ("dphi_rad", "dth_rad") else lr
            m_new = beta1 * m_i + (1.0 - beta1) * g
            v_new = beta2 * v_i + (1.0 - beta2) * (g * g)
            m_hat = m_new / (1.0 - beta1**step)
            v_hat = v_new / (1.0 - beta2**step)
            return p - lr_k * m_hat / (jnp.sqrt(v_hat) + eps), m_new, v_new

        new_state, new_m, new_v = {}, {}, {}
        for k in state:
            new_state[k], new_m[k], new_v[k] = _adam_update(state[k], grads[k], m[k], v[k], k)
        state, m, v = new_state, new_m, new_v

    if save_weights_path is not None:
        save_weights_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(save_weights_path, **{k: np.asarray(val) for k, val in best_state.items()})

    res_centered = best_phase - jnp.mean(jnp.where(in_beam_mask, best_phase, 0.0))
    res_rms_waves = float(
        jnp.sqrt(jnp.sum(jnp.where(in_beam_mask, res_centered**2, 0.0)) / jnp.sum(in_beam_mask))
        / (2.0 * jnp.pi)
    )
    f_aberr = float(aberr_out["peak_fluence_3w_j_cm2"])
    f_opt = float(best_out["peak_fluence_3w_j_cm2"])

    return WavefrontMLResult(
        aberration_rms_waves=round(aberr_rms_waves, 2),
        ideal_flat_eta_thg_pct=round(float(ideal_out["eta_thg"]) * 100.0, 2),
        aberrated_uncomp_eta_thg_pct=round(float(aberr_out["eta_thg"]) * 100.0, 2),
        siren_slm_eta_thg_pct=round(best_eta * 100.0, 2),
        efficiency_recovered_pts=round((best_eta - float(aberr_out["eta_thg"])) * 100.0, 2),
        aberrated_peak_fluence_j_cm2=round(f_aberr, 2),
        siren_peak_fluence_j_cm2=round(f_opt, 2),
        hotspot_reduction_pct=round(100.0 * (1.0 - f_opt / max(1e-9, f_aberr)), 1),
        residual_phase_rms_waves=round(res_rms_waves, 2),
        train_steps=steps,
        history_eta_thg_pct=hist_eta,
        history_peak_fluence_j_cm2=hist_f,
    )
