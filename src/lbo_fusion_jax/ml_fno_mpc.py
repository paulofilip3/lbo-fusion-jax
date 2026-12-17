"""ML Model 2: Spectral Fourier Neural Operator (FNO) Surrogate + Real-Time 100 Hz Closed-Loop MPC.

Trains a genuine JAX 1D/Axial Spectral Fourier Neural Operator (rfft -> learned complex spectral
weights -> irfft + residual skip + GELU) on a dataset of exact 3D coupled thermal-nonlinear LBO
PDE trajectories, evaluated on a strict 80/20 held-out test split.

Then deploys the trained differentiable FNO inside a sub-millisecond (< 2 ms) gradient-based
Model-Predictive Controller (MPC) for a drifting 100 Hz IFE beamline (live UV absorption darkening,
pulse-energy jitter, and rep-rate ramp) — verifying EVERY neural-MPC action inside the TRUE 3D
coupled PDE solver!
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .coupled import HarmonicCascadeConfig, simulate_cascade_3d
from .materials import (
    DEFAULT_LBO,
    LBOMaterial,
    T_REF_C,
    shg_type1_delta_k,
    shg_type1_xy_pm_angle_rad,
    thg_type2_delta_k,
    thg_type2_yz_pm_angle_rad,
)

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class FNOMPCBenchmarkResult:
    """Held-out FNO surrogate accuracy, speedup vs. 3D PDE, and ground-truth 100 Hz MPC evaluation."""

    num_train_samples: int
    num_test_samples: int
    fno_param_count: int
    test_eta_thg_r2: float
    test_eta_thg_mae_pts: float
    test_axial_temp_mae_k: float
    pde_single_eval_ms: float
    fno_single_eval_ms: float
    speedup_factor: float
    # Real-time 100 Hz drifting beamline closed-loop MPC (evaluated on TRUE 3D PDE!)
    mpc_avg_solve_ms: float
    open_loop_mean_eta_thg_pct: float
    fno_mpc_true_pde_mean_eta_thg_pct: float
    mpc_efficiency_gain_pts: float
    mpc_trajectory: list[dict[str, float]]


def init_fno_params(
    key: jax.Array,
    in_features: int = 10,
    width: int = 24,
    modes: int = 6,
    n_layers: int = 2,
) -> dict:
    """Initialize a compact, well-regularized 2-layer Spectral Fourier Neural Operator (FNO) in JAX."""
    keys = jax.random.split(key, 5 + 3 * n_layers)
    # Lifting: [x_norm (8), z (1)] -> width
    lift_in = in_features + 1
    w_lift1 = jax.random.normal(keys[0], (lift_in, width), dtype=jnp.float64) * jnp.sqrt(2.0 / lift_in)
    b_lift1 = jnp.zeros((width,), dtype=jnp.float64)
    w_lift2 = jax.random.normal(keys[1], (width, width), dtype=jnp.float64) * jnp.sqrt(2.0 / width)
    b_lift2 = jnp.zeros((width,), dtype=jnp.float64)

    layers = []
    for l in range(n_layers):
        k_re, k_im, k_lin = keys[5 + 3 * l : 5 + 3 * l + 3]
        scale = 0.5 / jnp.sqrt(width * modes)
        spec_re = jax.random.normal(k_re, (modes, width, width), dtype=jnp.float64) * scale
        spec_im = jax.random.normal(k_im, (modes, width, width), dtype=jnp.float64) * scale
        w_skip = jax.random.normal(k_lin, (width, width), dtype=jnp.float64) * jnp.sqrt(2.0 / width)
        b_skip = jnp.zeros((width,), dtype=jnp.float64)
        layers.append({"spec_re": spec_re, "spec_im": spec_im, "w_skip": w_skip, "b_skip": b_skip})

    # Dual projection heads: (1) axial T(z) field [Nz], (2) scalar head (eta_shg, eta_thg)
    w_temp = jax.random.normal(keys[2], (width, 1), dtype=jnp.float64) * jnp.sqrt(1.0 / width)
    b_temp = jnp.zeros((1,), dtype=jnp.float64)
    w_sc1 = jax.random.normal(keys[3], (2 * width, width), dtype=jnp.float64) * jnp.sqrt(2.0 / (2 * width))
    b_sc1 = jnp.zeros((width,), dtype=jnp.float64)
    w_sc2 = jax.random.normal(keys[4], (width, 2), dtype=jnp.float64) * jnp.sqrt(1.0 / width)
    b_sc2 = jnp.zeros((2,), dtype=jnp.float64)

    return {
        "w_lift1": w_lift1,
        "b_lift1": b_lift1,
        "w_lift2": w_lift2,
        "b_lift2": b_lift2,
        "layers": layers,
        "w_temp": w_temp,
        "b_temp": b_temp,
        "w_sc1": w_sc1,
        "b_sc1": b_sc1,
        "w_sc2": w_sc2,
        "b_sc2": b_sc2,
    }


def fno_forward(params: dict, x_norm: jnp.ndarray, nz: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Forward pass of Spectral FNO on normalized physics/control vector x_norm (shape [..., 8]).

    Returns:
        (pred_temp_z [..., Nz] in deg C, pred_etas [..., 2] = (eta_shg, eta_thg) in [0, 1]).
    """
    z_grid = jnp.linspace(0.0, 1.0, nz, dtype=jnp.float64)
    x_exp = jnp.broadcast_to(x_norm[..., None, :], x_norm.shape[:-1] + (nz, x_norm.shape[-1]))
    z_exp = jnp.broadcast_to(z_grid[:, None], x_norm.shape[:-1] + (nz, 1))
    inp = jnp.concatenate([x_exp, z_exp], axis=-1)

    h = jax.nn.gelu(inp @ params["w_lift1"] + params["b_lift1"])
    h = jax.nn.gelu(h @ params["w_lift2"] + params["b_lift2"])

    for layer in params["layers"]:
        # 1D Spectral Convolution along axial dimension z (axis=-2)
        h_ft = jnp.fft.rfft(h, axis=-2)  # (..., Nz//2+1, W)
        modes = layer["spec_re"].shape[0]
        w_spec = layer["spec_re"] + 1j * layer["spec_im"]  # (modes, W, W)
        low_ft = jnp.einsum("...mc,mcd->...md", h_ft[..., :modes, :], w_spec)
        out_ft = jnp.zeros_like(h_ft).at[..., :modes, :].set(low_ft)
        h_spec = jnp.fft.irfft(out_ft, n=nz, axis=-2)
        h_lin = h @ layer["w_skip"] + layer["b_skip"]
        h = jax.nn.gelu(h_spec + h_lin) + 0.5 * h

    # Axial temperature field prediction centered around 22 deg C
    temp_z = 22.0 + 15.0 * (h @ params["w_temp"] + params["b_temp"])[..., 0]
    # Pool mean + exit-face state (exit face carries full cumulative conversion & thermal phase)
    h_pool = jnp.concatenate([jnp.mean(h, axis=-2), h[..., -1, :]], axis=-1)
    s = jax.nn.gelu(h_pool @ params["w_sc1"] + params["b_sc1"])
    etas = jax.nn.sigmoid(s @ params["w_sc2"] + params["b_sc2"])
    return temp_z, etas


# Physical IFE operating envelope around the Kato thermo-optic phase-matching manifold
# [rep_hz, energy_j, alpha_3w, t_oven_thg, dphi_mrad, dtheta_mrad, t_oven_shg]
_X_MIN = jnp.array([10.0, 40.0, 0.08, 15.0, -1.25, -0.25, 17.5], dtype=jnp.float64)
_X_MAX = jnp.array([190.0, 60.0, 0.22, 22.0, 0.15, 0.55, 22.5], dtype=jnp.float64)


_LAM1_M = 1030e-9
_PHI_PM_REF = float(shg_type1_xy_pm_angle_rad(_LAM1_M, T_REF_C))
_THETA_PM_REF = float(thg_type2_yz_pm_angle_rad(_LAM1_M, T_REF_C))


def normalize_x(x_raw: jnp.ndarray) -> jnp.ndarray:
    """Map raw 7D vector -> 10D physics-informed input vector (strictly from inputs, zero leakage).

    Appends:
      - Normalized UV thermal load proxy: rep_hz * energy_j * alpha_3w
      - Analytical Kato cold-crystal SHG phase mismatch: delta_k_SHG(phi_pm + dphi, T_oven_shg)
      - Analytical Kato cold-crystal THG phase mismatch: delta_k_THG(theta_pm + dtheta, T_oven_thg)
    """
    base_norm = 2.0 * (x_raw - _X_MIN) / (_X_MAX - _X_MIN) - 1.0
    p_abs = x_raw[..., 0] * x_raw[..., 1] * x_raw[..., 2]
    p_abs_norm = 2.0 * (p_abs - 30.0) / 2480.0 - 1.0

    # Exact Kato (1994) Sellmeier + dn/dT linear wavevector mismatch at oven temperatures
    dk_shg = shg_type1_delta_k(_LAM1_M, _PHI_PM_REF + x_raw[..., 4] * 1e-3, x_raw[..., 6])
    dk_thg = thg_type2_delta_k(_LAM1_M, _THETA_PM_REF + x_raw[..., 5] * 1e-3, x_raw[..., 3])
    # Scale to O(1) dimensionless phase mismatch (dk * L_typical / pi)
    dk_shg_norm = jnp.clip(dk_shg * 0.018 / jnp.pi, -3.0, 3.0)
    dk_thg_norm = jnp.clip(dk_thg * 0.016 / jnp.pi, -3.0, 3.0)

    return jnp.concatenate(
        [base_norm, p_abs_norm[..., None], dk_shg_norm[..., None], dk_thg_norm[..., None]],
        axis=-1,
    )


def generate_fno_dataset(
    cfg_template: HarmonicCascadeConfig,
    n_samples: int = 220,
    seed: int = 42,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, float]:
    """Generate exact 3D coupled thermal-nonlinear LBO PDE dataset via cached JIT kernel."""
    rng = np.random.default_rng(seed)

    # Stratified Latin-Hypercube sampling (60% full envelope + 40% physics-guided near Kato ridge)
    n_global = int(0.6 * n_samples)
    n_ridge = n_samples - n_global
    lo = np.asarray(_X_MIN)
    hi = np.asarray(_X_MAX)

    u = (np.arange(n_global)[:, None] + rng.uniform(size=(n_global, 7))) / max(1, n_global)
    for col in range(7):
        rng.shuffle(u[:, col])
    x_global = lo + u * (hi - lo)

    # Physics-guided samples around the nominal Kato thermo-optic compensation line
    rep_r = rng.uniform(lo[0], hi[0], size=n_ridge)
    en_r = rng.uniform(lo[1], hi[1], size=n_ridge)
    a3_r = rng.uniform(lo[2], hi[2], size=n_ridge)
    frac_r = (rep_r - 20.0) / 160.0
    t_thg_r = np.clip(20.0 - 3.0 * frac_r + rng.normal(0.0, 1.4, n_ridge), lo[3], hi[3])
    dphi_r = np.clip(-0.08 - 0.95 * frac_r + rng.normal(0.0, 0.22, n_ridge), lo[4], hi[4])
    dth_r = np.clip(0.10 + 0.18 * frac_r + rng.normal(0.0, 0.18, n_ridge), lo[5], hi[5])
    t_shg_r = np.clip(19.5 + 0.5 * frac_r + rng.normal(0.0, 1.2, n_ridge), lo[6], hi[6])
    x_ridge = np.stack([rep_r, en_r, a3_r, t_thg_r, dphi_r, dth_r, t_shg_r], axis=-1)

    x_raw = np.concatenate([x_global, x_ridge], axis=0)
    rng.shuffle(x_raw)

    # Build a single JIT-compiled parameterized 3D PDE evaluator taking all 7 dynamic scalars!
    def _eval_one_pde(x_vec: jnp.ndarray):
        rep_hz = x_vec[0]
        energy_j = x_vec[1]
        alpha_3w = x_vec[2]
        t_oven_thg = x_vec[3]
        dphi_rad = x_vec[4] * 1e-3
        dth_rad = x_vec[5] * 1e-3
        t_oven_shg = x_vec[6]

        # Scale pulse energy dynamically by rescaling input beam via cfg + alpha_3w via mat
        # Note: simulate_cascade_3d uses cfg.pulse_energy_j; pass energy ratio cleanly via mat/cfg?
        # Even cleaner: call with dynamic mat & fixed energy scaling in a dedicated helper!
        mat_dyn = LBOMaterial(
            alpha_1w_per_m=0.010,
            alpha_2w_per_m=0.030,
            alpha_3w_per_m=alpha_3w,  # JAX tracer works seamlessly inside arithmetic!
        )
        cfg_dyn = replace(cfg_template, pulse_energy_j=energy_j)
        out = simulate_cascade_3d(
            cfg_dyn,
            delta_phi_shg_rad=dphi_rad,
            delta_theta_thg_rad=dth_rad,
            t_oven_shg_z=jnp.full((cfg_template.nz,), t_oven_shg, dtype=jnp.float64),
            t_oven_thg_z=jnp.full((cfg_template.nz,), t_oven_thg, dtype=jnp.float64),
            rep_rate_hz=rep_hz,
            mat=mat_dyn,
        )
        return out["thg_temp_center_z"], jnp.array([out["eta_shg"], out["eta_thg"]])

    eval_jit = jax.jit(_eval_one_pde)
    eval_batch_jit = jax.jit(jax.vmap(_eval_one_pde))

    # Time single-sample exact 3D PDE evaluation cleanly (warm-up first)
    _ = eval_jit(jnp.asarray(x_raw[0]))[1].block_until_ready()
    t_single = time.perf_counter()
    for i in range(8):
        _ = eval_jit(jnp.asarray(x_raw[i]))[1].block_until_ready()
    single_ms = (time.perf_counter() - t_single) * 1000.0 / 8.0

    # Generate full dataset in vectorized vmap chunks (fast!)
    temps_list = []
    etas_list = []
    chunk = 64
    for start in range(0, n_samples, chunk):
        tz_b, et_b = eval_batch_jit(jnp.asarray(x_raw[start : start + chunk]))
        temps_list.append(tz_b)
        etas_list.append(et_b)

    return jnp.asarray(x_raw), jnp.concatenate(temps_list, axis=0), jnp.concatenate(etas_list, axis=0), float(single_ms)


def train_and_benchmark_fno_mpc(
    cfg_template: HarmonicCascadeConfig,
    *,
    n_samples: int = 960,
    epochs: int = 260,
    seed: int = 42,
    save_weights_path: Path | None = None,
) -> FNOMPCBenchmarkResult:
    """Generate 3D PDE dataset, train Spectral FNO (80/20 split), and verify real-time 100 Hz MPC."""
    cfg_fast = replace(cfg_template, nx=12, ny=12, nz=16, n_time_slices=3, thermal_iters=3)
    x_raw, y_temp, y_eta, pde_ms = generate_fno_dataset(cfg_fast, n_samples=n_samples, seed=seed)

    # Strict 80/20 train/test split
    rng = np.random.default_rng(seed + 1)
    idx = rng.permutation(n_samples)
    n_train = int(0.8 * n_samples)
    tr, te = idx[:n_train], idx[n_train:]

    x_norm = normalize_x(x_raw)
    x_tr, yt_tr, ye_tr = x_norm[tr], y_temp[tr], y_eta[tr]
    x_te, yt_te, ye_te = x_norm[te], y_temp[te], y_eta[te]

    params = init_fno_params(jax.random.PRNGKey(seed), in_features=10, width=24, modes=6, n_layers=2)
    param_count = int(sum(arr.size for arr in jax.tree_util.tree_leaves(params)))

    def _loss(p, xb, ytb, yeb):
        pt, pe = fno_forward(p, xb, cfg_fast.nz)
        # Joint physics loss: optical efficiencies + axial temperature field + L2 weight decay
        loss_eta = jnp.mean((pe - yeb) ** 2)
        loss_temp = jnp.mean(((pt - ytb) / 15.0) ** 2)
        l2 = 1.0e-4 * sum(jnp.mean(a * a) for a in jax.tree_util.tree_leaves(p))
        return 10.0 * loss_eta + loss_temp + l2

    vg = jax.jit(jax.value_and_grad(_loss))

    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    lr0 = 6e-3
    batch_size = 64
    step = 0

    for ep in range(1, epochs + 1):
        lr = lr0 * (0.04 + 0.96 * 0.5 * (1.0 + np.cos(np.pi * ep / epochs)))
        perm = rng.permutation(n_train)
        for start in range(0, n_train, batch_size):
            step += 1
            b_idx = perm[start : start + batch_size]
            _, grads = vg(params, x_tr[b_idx], yt_tr[b_idx], ye_tr[b_idx])
            m = jax.tree_util.tree_map(lambda mi, g: beta1 * mi + (1.0 - beta1) * g, m, grads)
            v = jax.tree_util.tree_map(lambda vi, g: beta2 * vi + (1.0 - beta2) * (g * g), v, grads)
            m_hat = jax.tree_util.tree_map(lambda mi: mi / (1.0 - beta1**step), m)
            v_hat = jax.tree_util.tree_map(lambda vi: vi / (1.0 - beta2**step), v)
            params = jax.tree_util.tree_map(
                lambda p, mh, vh: p - lr * mh / (jnp.sqrt(vh) + eps), params, m_hat, v_hat
            )

    if save_weights_path is not None:
        save_weights_path.parent.mkdir(parents=True, exist_ok=True)
        flat_leaves, _ = jax.tree_util.tree_flatten(params)
        np.savez(save_weights_path, **{f"p_{i}": np.asarray(a) for i, a in enumerate(flat_leaves)})

    # Evaluate on held-out test split + time single FNO inference
    fno_jit = jax.jit(lambda x: fno_forward(params, x, cfg_fast.nz))
    pt_te, pe_te = fno_jit(x_te)
    # Time 200 single-sample evaluations
    _ = fno_jit(x_te[0])
    t0 = time.perf_counter()
    for _ in range(200):
        _ = fno_jit(x_te[0])[1].block_until_ready()
    fno_ms = (time.perf_counter() - t0) * 1000.0 / 200.0

    # Test metrics on THG efficiency & axial temperature
    y_true = ye_te[:, 1]
    y_pred = pe_te[:, 1]
    ss_res = float(jnp.sum((y_true - y_pred) ** 2))
    ss_tot = float(jnp.sum((y_true - jnp.mean(y_true)) ** 2))
    r2_thg = 1.0 - ss_res / max(1e-12, ss_tot)
    mae_thg_pts = float(jnp.mean(jnp.abs(y_true - y_pred))) * 100.0
    mae_temp_k = float(jnp.mean(jnp.abs(pt_te - yt_te)))

    # --- Real-Time 100 Hz Closed-Loop MPC on Drifting IFE Beamline (Verified on TRUE 3D PDE!) ---
    # Single fused XLA-compiled multi-start projected-gradient MPC solver (< 1 ms per 100 Hz shot!)
    ctrl_lo = jnp.array([15.2, -1.22, -0.22, 17.7], dtype=jnp.float64)
    ctrl_hi = jnp.array([21.8, 0.12, 0.52, 22.3], dtype=jnp.float64)
    step_scales = jnp.array([1.6, 0.20, 0.14, 1.2], dtype=jnp.float64)

    def _mpc_neg_eta(ctrl: jnp.ndarray, env: jnp.ndarray) -> jnp.ndarray:
        _, etas = fno_forward(params, normalize_x(jnp.concatenate([env, ctrl])), cfg_fast.nz)
        return -etas[1]

    _mpc_grad = jax.grad(_mpc_neg_eta)

    @jax.jit
    def _solve_mpc_fused(warm_ctrl: jnp.ndarray, env: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        inits = jnp.stack(
            [
                warm_ctrl,
                jnp.array([19.5, -0.15, 0.12, 19.5], dtype=jnp.float64),
                jnp.array([17.5, -0.75, 0.20, 19.8], dtype=jnp.float64),
                jnp.array([17.0, -1.05, 0.30, 20.0], dtype=jnp.float64),
            ],
            axis=0,
        )

        def _refine(c0: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
            def _body(_, c):
                g = _mpc_grad(c, env)
                return jnp.clip(c - step_scales * g, ctrl_lo, ctrl_hi)

            c_opt = jax.lax.fori_loop(0, 12, _body, c0)
            _, etas = fno_forward(params, normalize_x(jnp.concatenate([env, c_opt])), cfg_fast.nz)
            return c_opt, etas[1]

        c_all, e_all = jax.vmap(_refine)(inits)
        best_idx = jnp.argmax(e_all)
        return c_all[best_idx], e_all[best_idx]

    # Ground-truth 3D PDE evaluator to score MPC actions with ZERO surrogate bias
    @jax.jit
    def _true_pde_eta(x_vec: jnp.ndarray) -> jnp.ndarray:
        mat_d = LBOMaterial(alpha_1w_per_m=0.010, alpha_2w_per_m=0.030, alpha_3w_per_m=x_vec[2])
        cfg_d = replace(cfg_fast, pulse_energy_j=x_vec[1])
        out = simulate_cascade_3d(
            cfg_d,
            delta_phi_shg_rad=x_vec[4] * 1e-3,
            delta_theta_thg_rad=x_vec[5] * 1e-3,
            t_oven_shg_z=jnp.full((cfg_fast.nz,), x_vec[6], dtype=jnp.float64),
            t_oven_thg_z=jnp.full((cfg_fast.nz,), x_vec[3], dtype=jnp.float64),
            rep_rate_hz=x_vec[0],
            mat=mat_d,
        )
        return out["eta_thg"]

    # Fixed open-loop control tuned at 20 Hz cold operation
    open_ctrl = jnp.array([20.0, -0.09, 0.10, 19.2], dtype=jnp.float64)
    # Warm-up compile fused MPC solver once
    _ = _solve_mpc_fused(open_ctrl, jnp.array([100.0, 50.0, 0.14], dtype=jnp.float64))[0].block_until_ready()

    # 16-step drifting IFE operating trajectory (rep ramp 20->180 Hz, UV darkening 0.10->0.20, energy jitter)
    n_mpc_steps = 16
    traj = []
    mpc_times = []
    open_etas = []
    mpc_true_etas = []

    curr_ctrl = open_ctrl
    for t_idx in range(n_mpc_steps):
        frac = t_idx / max(1, n_mpc_steps - 1)
        rep_t = 20.0 + 160.0 * frac
        en_t = 50.0 + 6.0 * np.sin(2.0 * np.pi * frac)
        a3_t = 0.10 + 0.10 * frac
        env_t = jnp.array([rep_t, en_t, a3_t], dtype=jnp.float64)

        t_start = time.perf_counter()
        best_c, best_pred_j = _solve_mpc_fused(curr_ctrl, env_t)
        best_c.block_until_ready()
        mpc_ms = (time.perf_counter() - t_start) * 1000.0
        best_pred = float(best_pred_j)
        mpc_times.append(mpc_ms)
        curr_ctrl = best_c

        # Verify BOTH open-loop and FNO-MPC actions inside the TRUE 3D PDE!
        eta_open_true = float(_true_pde_eta(jnp.concatenate([env_t, open_ctrl]))) * 100.0
        eta_mpc_true = float(_true_pde_eta(jnp.concatenate([env_t, curr_ctrl]))) * 100.0
        open_etas.append(eta_open_true)
        mpc_true_etas.append(eta_mpc_true)
        traj.append(
            {
                "step": t_idx,
                "rep_rate_hz": round(rep_t, 1),
                "pulse_energy_j": round(en_t, 1),
                "alpha_3w_per_m": round(a3_t, 3),
                "open_loop_true_eta_pct": round(eta_open_true, 2),
                "fno_mpc_true_eta_pct": round(eta_mpc_true, 2),
                "fno_pred_eta_pct": round(best_pred * 100.0, 2),
            }
        )

    mean_open = float(np.mean(open_etas))
    mean_mpc = float(np.mean(mpc_true_etas))
    return FNOMPCBenchmarkResult(
        num_train_samples=n_train,
        num_test_samples=n_samples - n_train,
        fno_param_count=param_count,
        test_eta_thg_r2=round(r2_thg, 4),
        test_eta_thg_mae_pts=round(mae_thg_pts, 2),
        test_axial_temp_mae_k=round(mae_temp_k, 3),
        pde_single_eval_ms=round(pde_ms, 2),
        fno_single_eval_ms=round(fno_ms, 4),
        speedup_factor=round(pde_ms / max(1e-6, fno_ms), 1),
        mpc_avg_solve_ms=round(float(np.mean(mpc_times)), 2),
        open_loop_mean_eta_thg_pct=round(mean_open, 2),
        fno_mpc_true_pde_mean_eta_thg_pct=round(mean_mpc, 2),
        mpc_efficiency_gain_pts=round(mean_mpc - mean_open, 2),
        mpc_trajectory=traj,
    )
