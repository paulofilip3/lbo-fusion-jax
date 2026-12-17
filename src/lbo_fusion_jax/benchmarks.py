"""HiLASE validation benchmarks, acceptance curves, high-rep-rate thermal rollover & JAX recovery."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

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
from .ml_fno_mpc import train_and_benchmark_fno_mpc
from .ml_wavefront import train_siren_wavefront_preshaper
from .multislab import benchmark_multislab_scaling
from .optimizer import optimize_lbo_converter


def hilase_10j_config() -> HarmonicCascadeConfig:
    """HiLASE Centre arXiv:2508.02395 (10-J-class 1030 nm Yb:YAG @ 10 Hz, 8 ns, 30x30x20 mm LBO)."""
    return HarmonicCascadeConfig(
        name="hilase-10j-10hz-2508.02395",
        lam1_nm=1030.0,
        pulse_energy_j=7.2,
        pulse_fwhm_ns=8.0,
        rep_rate_hz=10.0,
        beam_width_x_mm=18.0,
        beam_width_y_mm=18.0,
        super_gaussian_order=10.0,
        square_beam=True,
        aperture_x_mm=30.0,
        aperture_y_mm=30.0,
        l_shg_mm=20.0,
        l_thg_mm=20.0,
        nx=16,
        ny=16,
        nz=16,
        n_time_slices=5,
        thermal_iters=4,
    )


def hilase_50j_config() -> HarmonicCascadeConfig:
    """HiLASE Centre / STFC arXiv:2407.11662 (Bivoj/DiPOLE 1030 nm -> 50 J @ 10 Hz 343 nm, 60x60x12 mm)."""
    return HarmonicCascadeConfig(
        name="hilase-50j-10hz-2407.11662",
        lam1_nm=1030.0,
        pulse_energy_j=94.0,
        pulse_fwhm_ns=10.0,
        rep_rate_hz=10.0,
        beam_width_x_mm=44.0,
        beam_width_y_mm=44.0,
        super_gaussian_order=10.0,
        square_beam=True,
        aperture_x_mm=60.0,
        aperture_y_mm=60.0,
        l_shg_mm=15.0,
        l_thg_mm=12.0,
        nx=16,
        ny=16,
        nz=16,
        n_time_slices=5,
        thermal_iters=4,
    )


def ife_high_rep_config() -> HarmonicCascadeConfig:
    """High-repetition-rate Inertial Fusion Energy beamline (50 J @ 100 Hz = 5 kW fundamental)."""
    return HarmonicCascadeConfig(
        name="ife-beamline-50j-100hz",
        lam1_nm=1030.0,
        pulse_energy_j=50.0,
        pulse_fwhm_ns=8.0,
        rep_rate_hz=100.0,
        beam_width_x_mm=38.0,
        beam_width_y_mm=38.0,
        super_gaussian_order=10.0,
        square_beam=True,
        aperture_x_mm=55.0,
        aperture_y_mm=55.0,
        l_shg_mm=18.0,
        l_thg_mm=16.0,
        h_face_w_per_m2k=60.0,
        nx=16,
        ny=16,
        nz=16,
        n_time_slices=5,
        thermal_iters=4,
    )


def generate_benchmark_suite(
    mat: LBOMaterial = DEFAULT_LBO,
    *,
    include_ml: bool = False,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Run HiLASE validation, acceptance curves, rep-rate rollover sweep & JAX autodiff recovery."""
    cfg10 = hilase_10j_config()
    cfg50 = hilase_50j_config()
    cfg_ife = ife_high_rep_config()

    # 1. HiLASE 10J & 50J validation runs (optimized angle matching lab tuning vs. published metrics)
    opt10 = optimize_lbo_converter(cfg10, mat=mat, steps=25, lr=0.10)
    shg10_peak = simulate_cascade_3d(cfg10, mat=mat)

    opt50 = optimize_lbo_converter(cfg50, mat=mat, steps=25, lr=0.10)

    # 2. Angular acceptance curve (THG Type-II YZ angle detuning around optimum on HiLASE 10J)
    sim10_jit = jax.jit(lambda dth: simulate_cascade_3d(
        cfg10,
        delta_phi_shg_rad=opt10.opt_delta_phi_shg_mrad * 1e-3,
        delta_theta_thg_rad=dth,
        mat=mat,
    )["eta_thg"])
    angular_curve = []
    for dth_mrad in jnp.linspace(-2.0, 2.0, 21):
        eta = float(sim10_jit(float(dth_mrad) * 1e-3))
        angular_curve.append({"delta_theta_mrad": round(float(dth_mrad), 2), "eta_thg_pct": round(eta * 100.0, 2)})

    # 3. Temperature acceptance curve (THG oven temperature sweep around 20 deg C on HiLASE 10J)
    sim10_temp_jit = jax.jit(lambda tc: simulate_cascade_3d(
        cfg10,
        delta_phi_shg_rad=opt10.opt_delta_phi_shg_mrad * 1e-3,
        delta_theta_thg_rad=opt10.opt_delta_theta_thg_mrad * 1e-3,
        t_oven_thg_z=jnp.full((cfg10.nz,), tc),
        mat=mat,
    )["eta_thg"])
    temp_curve = []
    for tc in jnp.linspace(12.0, 28.0, 17):
        eta = float(sim10_temp_jit(float(tc)))
        temp_curve.append({"temp_c": round(float(tc), 1), "eta_thg_pct": round(eta * 100.0, 2)})

    # 4. High-Rep-Rate IFE Thermal Rollover Sweep (1 Hz -> 200 Hz) comparing Uncompensated vs. JAX-Optimized
    mat_ife = replace(mat, alpha_3w_per_m=0.18, alpha_2w_per_m=0.030, alpha_1w_per_m=0.010)
    rep_sweep = []
    cfg_cold = replace(cfg_ife, rep_rate_hz=1.0)
    opt_cold = optimize_lbo_converter(cfg_cold, mat=mat_ife, steps=22, lr=0.10)

    # Single JIT-compiled uncompensated evaluator reused across all rep-rates (0 recompilations!)
    uncomp_jit = jax.jit(
        lambda rep_hz: simulate_cascade_3d(
            cfg_ife,
            delta_phi_shg_rad=opt_cold.opt_delta_phi_shg_mrad * 1e-3,
            delta_theta_thg_rad=opt_cold.opt_delta_theta_thg_mrad * 1e-3,
            rep_rate_hz=rep_hz,
            mat=mat_ife,
        )
    )

    opt_200 = None
    uncomp_200 = None
    for rep_hz in (1.0, 10.0, 25.0, 50.0, 100.0, 150.0, 200.0):
        cfg_r = replace(
            cfg_ife,
            rep_rate_hz=rep_hz,
            delta_phi_shg_mrad=opt_cold.opt_delta_phi_shg_mrad,
            delta_theta_thg_mrad=opt_cold.opt_delta_theta_thg_mrad,
        )
        uncomp = uncomp_jit(jnp.asarray(rep_hz, dtype=jnp.float64))
        opt_r = optimize_lbo_converter(cfg_r, mat=mat_ife, steps=28 if rep_hz < 200.0 else 35, lr=0.12)
        if rep_hz == 200.0:
            opt_200 = opt_r
            uncomp_200 = uncomp
        rep_sweep.append(
            {
                "rep_rate_hz": rep_hz,
                "avg_input_power_kw": round(cfg_r.pulse_energy_j * rep_hz / 1000.0, 2),
                "thg_delta_t_max_k": round(float(uncomp["thg_delta_t_max_k"]), 2),
                "uncompensated_eta_thg_pct": round(float(uncomp["eta_thg"]) * 100.0, 2),
                "jax_optimized_eta_thg_pct": round(opt_r.optimized_eta_thg * 100.0, 2),
                "uncompensated_uv_kw": round(float(uncomp["avg_uv_power_w"]) / 1000.0, 3),
                "jax_optimized_uv_kw": round(opt_r.optimized_uv_power_w / 1000.0, 3),
                "efficiency_recovered_pts": round(opt_r.efficiency_gain_abs_pct, 2),
                "opt_oven_mean_c": round(opt_r.opt_oven_thg_mean_c, 2),
                "opt_oven_slope_c": round(opt_r.opt_oven_thg_slope_c, 2),
            }
        )

    assert opt_200 is not None and uncomp_200 is not None
    cfg_200 = replace(cfg_ife, rep_rate_hz=200.0)

    # 5. Multi-Slab He-Cooled LBO Stack Benchmark (1x16 vs 2x8 vs 3x5.3 vs 4x4 mm at 100 & 200 Hz)
    multislab_bench = benchmark_multislab_scaling(
        cfg_ife, mat=mat_ife, rep_rates=(100.0, 200.0), slab_counts=(1, 2, 3, 4)
    )

    suite: dict[str, Any] = {
        "material_constants": {
            "shg_pm_angle_1064nm_deg": round(float(jnp.degrees(shg_type1_xy_pm_angle_rad(1064e-9, T_REF_C))), 2),
            "thg_pm_angle_1064nm_deg": round(float(jnp.degrees(thg_type2_yz_pm_angle_rad(1064e-9, T_REF_C))), 2),
            "shg_pm_angle_1030nm_deg": round(float(jnp.degrees(shg_type1_xy_pm_angle_rad(1030e-9, T_REF_C))), 2),
            "thg_pm_angle_1030nm_deg": round(float(jnp.degrees(thg_type2_yz_pm_angle_rad(1030e-9, T_REF_C))), 2),
        },
        "hilase_validation": {
            "hilase_10j_2508_02395": {
                "paper_shg_pct": 75.0,
                "sim_shg_pct": round(float(shg10_peak["eta_shg"]) * 100.0, 1),
                "paper_thg_pct": 56.0,
                "sim_thg_pct": round(opt10.optimized_eta_thg * 100.0, 1),
                "sim_uv_energy_j": round(opt10.optimized_uv_power_w / cfg10.rep_rate_hz, 2),
                "sim_delta_t_max_k": round(float(shg10_peak["thg_delta_t_max_k"]), 2),
            },
            "hilase_50j_2407_11662": {
                "paper_thg_pct": 53.0,
                "paper_uv_energy_j": 50.0,
                "sim_thg_pct": round(opt50.optimized_eta_thg * 100.0, 1),
                "sim_uv_energy_j": round(opt50.optimized_uv_power_w / cfg50.rep_rate_hz, 1),
                "sim_uv_power_w": round(opt50.optimized_uv_power_w, 1),
            },
        },
        "angular_acceptance_10j": angular_curve,
        "temperature_acceptance_10j": temp_curve,
        "ife_rep_rate_sweep": rep_sweep,
        "ife_200hz_optimization": {
            **asdict(opt_200),
            "axial_temp_uncompensated_c": [round(float(x), 2) for x in uncomp_200["thg_temp_center_z"]],
            "z_mm": [round(float(z), 2) for z in jnp.linspace(0.0, cfg_200.l_thg_mm, cfg_200.nz)],
        },
        "multislab_he_cooled_benchmark": multislab_bench,
    }

    if include_ml:
        siren_path = (models_dir / "siren_wavefront_v2.npz") if models_dir is not None else None
        fno_path = (models_dir / "spectral_fno_v2.npz") if models_dir is not None else None

        cfg_wf = replace(
            cfg_ife,
            rep_rate_hz=25.0,
            l_shg_mm=10.0,
            l_thg_mm=12.0,
            nx=16,
            ny=16,
            nz=12,
            n_time_slices=3,
            thermal_iters=3,
        )
        siren_res = train_siren_wavefront_preshaper(
            cfg_wf, mat=mat, steps=45, lr=0.04, seed=42, save_weights_path=siren_path
        )
        fno_res = train_and_benchmark_fno_mpc(
            cfg_ife, n_samples=960, epochs=260, seed=42, save_weights_path=fno_path
        )
        suite["ml_siren_wavefront"] = asdict(siren_res)
        suite["ml_fno_mpc"] = asdict(fno_res)

    return suite
