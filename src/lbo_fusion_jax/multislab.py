"""Multi-slab Helium-gas-cooled thin LBO harmonic converter & JAX autodiff optimizer.

Breaks through the monolithic-crystal transverse thermal ceiling at 100-200 Hz (5-10 kW/beamline)
by splitting total THG LBO thickness L_total into M thin slabs (e.g., 2x8 mm, 3x5.3 mm, 4x4 mm)
separated by He-gas-jet cooling channels (h_He ~ 350-600 W/(m^2*K), DiPOLE/Mercury architecture).

Models all real physical tradeoffs:
  - 2*M gas-cooled optical faces -> dramatic drop in peak radial/axial Delta T
  - Realistic AR coating loss per slab interface (0.3% per face = 0.6% per slab)
  - Inter-slab gas-gap dispersive phase slip psi_m (destructive if uncompensated; locked via autodiff)
  - Per-slab independent angle detuning Delta_theta_m matching each slab's local UV heat load
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from functools import lru_cache

import jax
import jax.numpy as jnp

from .coupled import HarmonicCascadeConfig, build_input_beam, simulate_shg_stage
from .materials import (
    DEFAULT_LBO,
    LBOMaterial,
    T_REF_C,
    shg_type1_xy_indices,
    shg_type1_xy_pm_angle_rad,
    thg_type2_yz_indices,
    thg_type2_yz_pm_angle_rad,
)
from .propagator import field_intensity, propagate_thg_3d
from .thermal import solve_3d_heat_equation

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class MultiSlabResult:
    """Comparison metrics for an M-slab gas-cooled LBO THG converter."""

    num_slabs: int
    slab_thickness_mm: float
    total_thickness_mm: float
    rep_rate_hz: float
    h_he_w_per_m2k: float
    coating_transmission_per_slab: float
    eta_shg_pct: float
    eta_thg_pct: float
    uv_power_kw: float
    peak_uv_fluence_j_cm2: float
    max_slab_delta_t_k: float
    per_slab_delta_t_k: list[float]
    opt_slab_detunings_mrad: list[float]
    opt_inter_slab_phases_rad: list[float]


def simulate_multislab_cascade_3d(
    cfg: HarmonicCascadeConfig,
    num_slabs: int,
    *,
    delta_phi_shg_rad: float | jnp.ndarray = 0.0,
    delta_theta_slabs_rad: jnp.ndarray | None = None,
    inter_slab_phases_rad: jnp.ndarray | None = None,
    t_oven_shg_c: float | jnp.ndarray | None = None,
    t_oven_thg_c: float | jnp.ndarray | None = None,
    rep_rate_hz: float | jnp.ndarray | None = None,
    h_he_w_per_m2k: float = 450.0,
    coating_transmission_per_slab: float = 0.994,
    mat: LBOMaterial = DEFAULT_LBO,
) -> dict[str, jnp.ndarray]:
    """Differentiable 3D coupled thermal-nonlinear SHG + M-slab He-cooled THG solver."""
    lam1_m = cfg.lam1_nm * 1e-9
    lx = cfg.aperture_x_mm * 1e-3
    ly = cfg.aperture_y_mm * 1e-3
    rep_hz = cfg.rep_rate_hz if rep_rate_hz is None else rep_rate_hz

    phi0 = shg_type1_xy_pm_angle_rad(lam1_m, T_REF_C)
    th0 = thg_type2_yz_pm_angle_rad(lam1_m, T_REF_C)
    phi_shg = phi0 + delta_phi_shg_rad

    dth_slabs = (
        jnp.zeros((num_slabs,), dtype=jnp.float64)
        if delta_theta_slabs_rad is None
        else delta_theta_slabs_rad
    )
    psi_gaps = (
        jnp.zeros((max(1, num_slabs - 1),), dtype=jnp.float64)
        if inter_slab_phases_rad is None
        else inter_slab_phases_rad
    )

    t_shg_val = cfg.t_oven_shg_c if t_oven_shg_c is None else t_oven_shg_c
    t_thg_val = cfg.t_oven_thg_c if t_oven_thg_c is None else t_oven_thg_c

    # When multi-slab gas cooling is enabled (num_slabs >= 2), also split SHG into 2 He-cooled slabs
    # (prevents 18 mm monolithic SHG thermal rollover from starving the multi-slab THG stage of 2w photons!)
    n_shg_slabs = 2 if num_slabs >= 2 else 1
    h_shg = h_he_w_per_m2k if num_slabs >= 2 else cfg.h_face_w_per_m2k
    cfg_shg = replace(cfg, h_face_w_per_m2k=h_shg)

    i1_xy_peak, rel_t, dt_weights, dx, dy = build_input_beam(cfg_shg, lam1_m, phi_shg)
    surf_amp = jnp.sqrt(coating_transmission_per_slab)
    n1_shg, n2_shg, _ = shg_type1_xy_indices(lam1_m, phi_shg, T_REF_C)

    if n_shg_slabs == 1:
        t_shg_z = jnp.full((cfg.nz,), t_shg_val, dtype=jnp.float64)
        shg = simulate_shg_stage(
            i1_xy_peak,
            rel_t,
            dt_weights,
            dx,
            dy,
            cfg_shg,
            phi_shg,
            t_shg_z,
            cfg.l_shg_mm * 1e-3,
            mat,
            rep_rate_hz=rep_hz,
        )
        a1_shg_out = shg["a1_out_t"]
        a2_shg_out = shg["a2_out_t"]
        eta_shg = shg["eta_shg"]
    else:
        from .propagator import amplitude_from_intensity, propagate_shg_3d

        l_shg_slab = (cfg.l_shg_mm * 1e-3) / n_shg_slabs
        nz_shg = max(8, cfg.nz // n_shg_slabs + 2)
        t_shg_slab_z = jnp.full((nz_shg,), t_shg_val, dtype=jnp.float64)
        a1_s = jax.vmap(lambda rt: amplitude_from_intensity(i1_xy_peak * rt, n1_shg))(rel_t).astype(
            jnp.complex128
        )
        a2_s = jnp.zeros_like(a1_s)
        for _ in range(n_shg_slabs):
            a1_in_s = a1_s * surf_amp
            a2_in_s = a2_s * surf_amp
            t0_s = jnp.broadcast_to(t_shg_slab_z[None, None, :], (cfg.nx, cfg.ny, nz_shg))

            def _run_s(temp_3d, u1_0=a1_in_s, u2_0=a2_in_s):
                o1, o2, qi = jax.vmap(
                    lambda x1, x2: propagate_shg_3d(
                        x1, x2, temp_3d, lam1_m, phi_shg, lx, ly, l_shg_slab, mat
                    )
                )(u1_0, u2_0)
                return o1, o2, rep_hz * jnp.tensordot(dt_weights, qi, axes=([0], [0]))

            def _tstep_s(temp_3d, _):
                _, _, q_avg = _run_s(temp_3d)
                t_n = solve_3d_heat_equation(
                    q_avg,
                    lx_m=lx,
                    ly_m=ly,
                    lz_m=l_shg_slab,
                    k_thermal=mat.k_thermal_w_per_mk,
                    t_oven_z=t_shg_slab_z,
                    h_face_w_per_m2k=h_shg,
                    t_amb_c=cfg.t_amb_c,
                )
                return t_n, None

            tf_s, _ = jax.lax.scan(_tstep_s, t0_s, None, length=cfg.thermal_iters)
            a1_s, a2_s, _ = _run_s(tf_s)

        f2_xy = jnp.tensordot(dt_weights, field_intensity(a2_s, n2_shg), axes=([0], [0]))
        a1_shg_out = a1_s
        a2_shg_out = a2_s
        eta_shg = (jnp.sum(f2_xy) * dx * dy) / cfg.pulse_energy_j

    # Transfer SHG output into Stage 2 (M-slab THG stack)
    n1_thg, n2_thg, n3_thg, _ = thg_type2_yz_indices(lam1_m, th0, T_REF_C)
    a1 = a1_shg_out * jnp.sqrt(n1_shg / n1_thg)
    a2 = a2_shg_out * jnp.sqrt(n2_shg / n2_thg)
    a3 = jnp.zeros_like(a1)

    l_slab_m = (cfg.l_thg_mm * 1e-3) / num_slabs
    nz_slab = max(6, cfg.nz // num_slabs + 2)
    t_slab_oven_z = jnp.full((nz_slab,), t_thg_val, dtype=jnp.float64)
    h_slab = h_he_w_per_m2k if num_slabs >= 2 else cfg.h_face_w_per_m2k

    slab_dts = []
    for m in range(num_slabs):
        theta_m = th0 + dth_slabs[m]
        a1_in = a1 * surf_amp
        a2_in = a2 * surf_amp
        a3_in = a3 * surf_amp

        temp_init = jnp.broadcast_to(t_slab_oven_z[None, None, :], (cfg.nx, cfg.ny, nz_slab))

        def _run_slab_opt(temp_3d, th_val=theta_m, u1_0=a1_in, u2_0=a2_in, u3_0=a3_in):
            o1, o2, o3, q_inst_t = jax.vmap(
                lambda x1, x2, x3: propagate_thg_3d(
                    x1, x2, x3, temp_3d, lam1_m, th_val, lx, ly, l_slab_m, mat
                )
            )(u1_0, u2_0, u3_0)
            q_avg = rep_hz * jnp.tensordot(dt_weights, q_inst_t, axes=([0], [0]))
            return o1, o2, o3, q_avg

        def _slab_thermal_step(temp_3d, _):
            _, _, _, q_avg = _run_slab_opt(temp_3d)
            t_next = solve_3d_heat_equation(
                q_avg,
                lx_m=lx,
                ly_m=ly,
                lz_m=l_slab_m,
                k_thermal=mat.k_thermal_w_per_mk,
                t_oven_z=t_slab_oven_z,
                h_face_w_per_m2k=h_slab,
                t_amb_c=cfg.t_amb_c,
            )
            return t_next, None

        t_final, _ = jax.lax.scan(_slab_thermal_step, temp_init, None, length=cfg.thermal_iters)
        a1, a2, a3, _ = _run_slab_opt(t_final)
        slab_dts.append(jnp.max(t_final) - t_thg_val)

        # Inter-slab dispersive gas-gap phase shift on relative phase (applied to 3w envelope)
        if m < num_slabs - 1:
            a3 = a3 * jnp.exp(1j * psi_gaps[m])

    f3_xy = jnp.tensordot(dt_weights, field_intensity(a3, n3_thg), axes=([0], [0]))
    e3_final = jnp.sum(f3_xy) * dx * dy
    eta_thg = e3_final / cfg.pulse_energy_j
    slab_dt_arr = jnp.stack(slab_dts)

    return {
        "eta_shg": eta_shg,
        "eta_thg": eta_thg,
        "e3_final_j": e3_final,
        "avg_uv_power_w": e3_final * rep_hz,
        "peak_fluence_3w_j_cm2": jnp.max(f3_xy) * 1e-4,
        "slab_delta_t_k": slab_dt_arr,
        "max_slab_delta_t_k": jnp.max(slab_dt_arr),
    }


@lru_cache(maxsize=16)
def _get_compiled_multislab_vg(
    static_cfg: HarmonicCascadeConfig,
    num_slabs: int,
    h_he_w_per_m2k: float,
    coating_transmission_per_slab: float,
    mat: LBOMaterial,
):
    """Compile the M-slab 3D optical<->thermal value_and_grad kernel ONCE per slab count."""
    n_gaps = max(0, num_slabs - 1)

    def _loss_and_aux(params: jnp.ndarray, rep_rate_hz: jnp.ndarray):
        dphi_shg_rad = params[0] * 1e-3
        dth_slabs_rad = params[1 : 1 + num_slabs] * 1e-3
        psi_gaps = params[1 + num_slabs : 1 + num_slabs + n_gaps] if n_gaps > 0 else jnp.zeros((1,))
        t_shg_c = static_cfg.t_oven_shg_c + 15.0 * jnp.tanh(params[-2] * 0.25)
        t_thg_c = static_cfg.t_oven_thg_c + 15.0 * jnp.tanh(params[-1] * 0.25)

        out = simulate_multislab_cascade_3d(
            static_cfg,
            num_slabs=num_slabs,
            delta_phi_shg_rad=dphi_shg_rad,
            delta_theta_slabs_rad=dth_slabs_rad,
            inter_slab_phases_rad=psi_gaps,
            t_oven_shg_c=t_shg_c,
            t_oven_thg_c=t_thg_c,
            rep_rate_hz=rep_rate_hz,
            h_he_w_per_m2k=h_he_w_per_m2k,
            coating_transmission_per_slab=coating_transmission_per_slab,
            mat=mat,
        )
        lidt_excess = jnp.maximum(0.0, out["peak_fluence_3w_j_cm2"] - 0.9 * mat.lidt_3w_j_per_cm2)
        return -out["eta_thg"] + 0.05 * (lidt_excess * lidt_excess), out

    return jax.jit(jax.value_and_grad(_loss_and_aux, has_aux=True))


def optimize_multislab_lbo(
    cfg: HarmonicCascadeConfig,
    num_slabs: int,
    *,
    h_he_w_per_m2k: float = 450.0,
    coating_transmission_per_slab: float = 0.994,
    mat: LBOMaterial = DEFAULT_LBO,
    steps: int = 28,
    lr: float = 0.10,
) -> MultiSlabResult:
    """Co-optimize SHG angle, per-slab THG angles, inter-slab gas phases & oven temps via JAX autodiff."""
    static_cfg = replace(cfg, name="cached_ms", rep_rate_hz=1.0, delta_phi_shg_mrad=0.0, delta_theta_thg_mrad=0.0)
    vg = _get_compiled_multislab_vg(
        static_cfg, num_slabs, float(h_he_w_per_m2k), float(coating_transmission_per_slab), mat
    )
    rep_arr = jnp.asarray(cfg.rep_rate_hz, dtype=jnp.float64)
    n_gaps = max(0, num_slabs - 1)
    n_params = 1 + num_slabs + n_gaps + 2

    # Physics-informed multi-start covering both negative/positive thermal detuning basins
    seeds = [
        jnp.zeros((n_params,), dtype=jnp.float64).at[0].set(0.35),
        jnp.zeros((n_params,), dtype=jnp.float64).at[0].set(-0.35),
        jnp.zeros((n_params,), dtype=jnp.float64).at[0].set(-1.0).at[1 : 1 + num_slabs].set(0.4),
        jnp.zeros((n_params,), dtype=jnp.float64).at[0].set(-1.8).at[1 : 1 + num_slabs].set(0.7),
    ]
    params = seeds[0]
    best_out = None
    best_eta = -1.0
    for s in seeds:
        (_, out_s), _ = vg(s, rep_arr)
        e_s = float(out_s["eta_thg"])
        if e_s > best_eta:
            best_eta = e_s
            best_out = out_s
            params = s
    assert best_out is not None
    best_params = params

    m = jnp.zeros_like(params)
    v = jnp.zeros_like(params)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for step in range(1, steps + 1):
        (_, out), grads = vg(params, rep_arr)
        eta_v = float(out["eta_thg"])
        if eta_v > best_eta:
            best_eta = eta_v
            best_out = out
            best_params = params
        m = beta1 * m + (1.0 - beta1) * grads
        v = beta2 * v + (1.0 - beta2) * (grads * grads)
        m_hat = m / (1.0 - beta1**step)
        v_hat = v / (1.0 - beta2**step)
        params = params - lr * m_hat / (jnp.sqrt(v_hat) + eps)

    return MultiSlabResult(
        num_slabs=num_slabs,
        slab_thickness_mm=round(cfg.l_thg_mm / num_slabs, 2),
        total_thickness_mm=cfg.l_thg_mm,
        rep_rate_hz=cfg.rep_rate_hz,
        h_he_w_per_m2k=h_he_w_per_m2k,
        coating_transmission_per_slab=coating_transmission_per_slab,
        eta_shg_pct=round(float(best_out["eta_shg"]) * 100.0, 2),
        eta_thg_pct=round(float(best_out["eta_thg"]) * 100.0, 2),
        uv_power_kw=round(float(best_out["avg_uv_power_w"]) / 1000.0, 3),
        peak_uv_fluence_j_cm2=round(float(best_out["peak_fluence_3w_j_cm2"]), 2),
        max_slab_delta_t_k=round(float(best_out["max_slab_delta_t_k"]), 2),
        per_slab_delta_t_k=[round(float(x), 2) for x in best_out["slab_delta_t_k"]],
        opt_slab_detunings_mrad=[round(float(x), 3) for x in best_params[1 : 1 + num_slabs]],
        opt_inter_slab_phases_rad=(
            [round(float(x), 3) for x in best_params[1 + num_slabs : 1 + num_slabs + n_gaps]]
            if n_gaps > 0
            else []
        ),
    )


def benchmark_multislab_scaling(
    cfg: HarmonicCascadeConfig,
    mat: LBOMaterial = DEFAULT_LBO,
    rep_rates: tuple[float, ...] = (100.0, 200.0),
    slab_counts: tuple[int, ...] = (1, 2, 3, 4),
) -> list[dict]:
    """Compare 1x16 mm monolith vs. 2x8, 3x5.3, 4x4 mm He-cooled LBO stacks at 100 Hz & 200 Hz."""
    rows: list[dict] = []
    for m_slabs in slab_counts:
        for rep_hz in rep_rates:
            cfg_r = replace(cfg, rep_rate_hz=rep_hz)
            res = optimize_multislab_lbo(cfg_r, num_slabs=m_slabs, mat=mat, steps=26, lr=0.10)
            rows.append(asdict(res))
    return rows
