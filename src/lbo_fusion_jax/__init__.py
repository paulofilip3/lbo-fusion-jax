"""lbo-fusion-jax: JAX-differentiable 3D coupled thermal-nonlinear LBO harmonic converter."""

from .benchmarks import generate_benchmark_suite, hilase_10j_config, hilase_50j_config, ife_high_rep_config
from .coupled import HarmonicCascadeConfig, simulate_cascade_3d, simulate_shg_stage
from .materials import (
    DEFAULT_LBO,
    LBOMaterial,
    principal_indices,
    shg_type1_delta_k,
    shg_type1_xy_pm_angle_rad,
    thg_type2_delta_k,
    thg_type2_yz_pm_angle_rad,
)
from .ml_fno_mpc import FNOMPCBenchmarkResult, fno_forward, train_and_benchmark_fno_mpc
from .ml_wavefront import WavefrontMLResult, forward_siren_mask, train_siren_wavefront_preshaper
from .multislab import (
    MultiSlabResult,
    benchmark_multislab_scaling,
    optimize_multislab_lbo,
    simulate_multislab_cascade_3d,
)
from .optimizer import OptimizationResult, optimize_lbo_converter
from .propagator import field_intensity, propagate_shg_3d, propagate_thg_3d
from .thermal import solve_3d_heat_equation

__all__ = [
    "DEFAULT_LBO",
    "FNOMPCBenchmarkResult",
    "HarmonicCascadeConfig",
    "LBOMaterial",
    "MultiSlabResult",
    "OptimizationResult",
    "WavefrontMLResult",
    "benchmark_multislab_scaling",
    "field_intensity",
    "fno_forward",
    "generate_benchmark_suite",
    "hilase_10j_config",
    "hilase_50j_config",
    "ife_high_rep_config",
    "optimize_lbo_converter",
    "optimize_multislab_lbo",
    "principal_indices",
    "propagate_shg_3d",
    "propagate_thg_3d",
    "shg_type1_delta_k",
    "shg_type1_xy_pm_angle_rad",
    "simulate_cascade_3d",
    "simulate_multislab_cascade_3d",
    "simulate_shg_stage",
    "forward_siren_mask",
    "solve_3d_heat_equation",
    "thg_type2_delta_k",
    "thg_type2_yz_pm_angle_rad",
    "train_and_benchmark_fno_mpc",
    "train_siren_wavefront_preshaper",
]
