# `lbo-fusion-jax` — JAX-Differentiable 3D Thermal–Nonlinear LBO Harmonic Converter for Inertial Fusion Energy

[![CI](https://github.com/paulofilip3/lbo-fusion-jax/actions/workflows/ci.yml/badge.svg)](https://github.com/paulofilip3/lbo-fusion-jax/actions/workflows/ci.yml)
[![Pages](https://github.com/paulofilip3/lbo-fusion-jax/actions/workflows/pages.yml/badge.svg)](https://paulofilip3.github.io/lbo-fusion-jax/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

**First open-source, JAX-differentiable 3D coupled thermal–nonlinear LBO ($\text{LiB}_3\text{O}_5$) harmonic converter ($1\omega \to 2\omega \to 3\omega$) with multi-slab Helium-gas-cooled stack optimization for high-repetition-rate Inertial Fusion Energy (IFE) laser drivers.**

👉 **Try the Live Interactive LBO Explorer & Benchmark Showcase:** [https://paulofilip3.github.io/lbo-fusion-jax/](https://paulofilip3.github.io/lbo-fusion-jax/)

---

## Key Novel Findings (TL;DR)

1. **Breaking the 200 Hz (10 kW) Transverse Thermal Ceiling with Multi-Slab He-Cooled LBO Stacks:**
   - A monolithic 16 mm LBO crystal hits a hard transverse $\Delta T(x,y)$ ceiling at 200 Hz (**32.1% THG, 3.21 kW UV, +18.0 K**). Splitting the same 16 mm into **3×5.33 mm or 4×4 mm He-cooled slabs** ($h_{\text{He}} = 450\,\text{W/m}^2\text{K}$, 0.3%/face AR loss) with JAX-optimized per-slab angles and inter-slab gas-gap phase locking jumps conversion to **79.75% THG (7.97 kW UV — 2.5× UV output)** while slashing thermal rise per kW UV by **7.3×** (`0.77` vs. `5.62 K/kW` for 4×4 mm).
   - **Optimal Slab Count Emerges Automatically from Physics:** At 100 Hz (5 kW), **2×8 mm** is optimal (`77.8%` THG); at 200 Hz (10 kW), **3×5.33 mm** maximizes efficiency (`79.75%`) while **4×4 mm** minimizes crystal stress (`6.09 K`) before extra AR coating losses dominate.
2. **Escaping Non-Convex $\operatorname{sinc}^2$ Side-Lobe Traps via Kato Thermal Feedforward + Cached JAX Autodiff:**
   - Above 50 Hz, naive gradient descent gets trapped in 3–4% $\operatorname{sinc}^2$ side-lobes. Combining Kato thermo-optic feedforward warm-starts with reverse-mode autodiff through the 3D optical↔thermal fixed-point loop recovers **+31.5 to +35.7 pts** UV efficiency at 50–100 Hz (**3×–8× UV power**) and automatically learns a **negative-slope, negative-curvature axial oven profile**.
3. **Machine-Precision Differentiable 3D Thermo-Optics (`< 10^-11` PDE Residual):**
   - Exact $O(N\log N)$ 2D Type-I DST + batched JAX tridiagonal heat solver coupled to 3D split-step Fourier + RK4 propagation (verified against Boyd's analytical $\tanh^2(\Gamma L)$ to `< 10^-5` and Manley-Rowe energy conservation to `< 10^-6`).
4. **v2.0 ML Breakthrough — End-to-End SIREN Neural-SLM Wavefront Pre-Shaper (`ml_wavefront.py`):**
   - A 3-layer Fourier-Feature SIREN coordinate MLP (`models/siren_wavefront_v2.npz`) differentiated directly through the 3D aberrated coupled thermal–nonlinear LBO solver boosts UV conversion from **52.4% (aberrated) / 52.5% (flat ideal)** to **76.6% (+24.2 pts)** by co-optimizing 2D wavefront phase + energy-conserving spatial apodization while staying **3.4× below LBO's 12.0 J/cm² LIDT** (`3.52 J/cm²` peak UV fluence).
5. **v2.0 ML Breakthrough — Physics-Informed Spectral FNO Surrogate + Real-Time 100 Hz Closed-Loop MPC (`ml_fno_mpc.py`):**
   - A 2-layer JAX Spectral Fourier Neural Operator (`17,163` params, `models/spectral_fno_v2.npz`) trained on 960 exact 3D coupled PDE runs (strict 80/20 split, zero leakage) achieves **`R² = 0.9334`** (`1.48 pts` THG MAE, **`0.342 K`** axial $T(z)$ MAE) at **`152.1×` speedup** (`0.093 ms` vs. `14.1 ms`).
   - Deployed in a fused XLA-compiled **`1.33 ms/shot`** closed-loop MPC (7.5× faster than the 10 ms 100 Hz shot interval) over a drifting `20 → 180 Hz` beamline with live UV darkening (`0.10 → 0.20 /m`), lifting **TRUE 3D PDE** mean THG efficiency from `12.16%` (open-loop) to **`23.19%` (+11.02 pts)**.

---

## v2.0 Production JAX ML Benchmarks

| v2.0 ML Model | Architecture & Weights | Held-Out / Ground-Truth Metric | Speed / Margin |
|---|---|---|---|
| **SIREN Neural-SLM Pre-Shaper** (`ml_wavefront.py`) | 3-Layer Fourier-SIREN MLP (`models/siren_wavefront_v2.npz`) | **76.6% THG** vs. 52.4% aberrated (**+24.2 pts**) | `3.52 J/cm²` (**3.4×** below 12 J/cm² LIDT) |
| **Spectral FNO + 100 Hz MPC** (`ml_fno_mpc.py`) | 2-Layer Spectral FNO, `17,163` params (`models/spectral_fno_v2.npz`) | Held-out **`R² = 0.9334`**, `T(z)` MAE **`0.34 K`**, True-PDE MPC **`+11.02 pts`** | **`152.1×` speedup** (`0.093 ms`), **`1.33 ms`** MPC |

---

## Multi-Slab He-Cooled LBO Stack Benchmark (`50 J / 8 ns, 1030 → 343 nm, 0.3%/face AR loss`)

| LBO Stack Geometry | Rep Rate (Input) | Peak Slab $\Delta T$ | THG $\eta_{3\omega}$ | Delivered 343 nm UV | Thermal Rise / kW UV |
|---|---:|---:|---:|---:|---:|
| **1×16.0 mm** (Monolith) | 100 Hz (5 kW) | +13.24 K | 42.7% | 2.13 kW | 6.22 K/kW |
| **2×8.0 mm** (He-Cooled — *100 Hz peak*) | 100 Hz (5 kW) | **+3.16 K** | **77.8%** | **3.89 kW** | **0.81 K/kW** |
| **3×5.33 mm** (He-Cooled) | 100 Hz (5 kW) | +1.79 K | 77.2% | 3.86 kW | 0.46 K/kW |
| **1×16.0 mm** (Monolith) | 200 Hz (10 kW) | +18.04 K | 32.1% | 3.21 kW | 5.62 K/kW |
| **3×5.33 mm** (He-Cooled — *200 Hz peak*) | 200 Hz (10 kW) | +8.91 K | **79.8%** | **7.97 kW** | 1.12 K/kW |
| **4×4.0 mm** (He-Cooled — *lowest stress*) | 200 Hz (10 kW) | **+6.09 K** | **79.3%** | **7.93 kW** | **0.77 K/kW** |

---

## HiLASE Experimental Validation (1030 nm → 515 nm → 343 nm @ 10 Hz)

| Benchmark | Published Lab Result | `lbo-fusion-jax` (Ideal Beam Limit) | Notes |
|---|---|---|---|
| **HiLASE 10-J Class** (`arXiv:2508.02395`, 30×30×20 mm LBO) | SHG **75%** / THG **56%** | SHG **84.6%** / THG **62.4%** | ~6–9% delta reflects ideal flat-phase super-Gaussian vs. lab $M^2$ wavefront aberrations |
| **HiLASE 50-J / DiPOLE** (`arXiv:2407.11662`, 60×60×12 mm LBO) | THG **53%** (50 J, 530 W) | THG **70.0%** (65.8 J, 658 W) | Ideal coherence upper bound; real cryogenic multi-slab amplifier adds phase distortion |

---

## Quickstart & Reproducibility

```bash
git clone https://github.com/paulofilip3/lbo-fusion-jax.git
cd lbo-fusion-jax
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -v
lbo-sim --config configs/hilase_10j.json
lbo-sim --config configs/ife_high_rep.json --optimize --steps 35
lbo-sim --export-benchmarks docs/data/benchmarks.json
```

See [`METHODOLOGY.md`](./METHODOLOGY.md) for complete equations and [`CITATION.cff`](./CITATION.cff) for BibTeX citation.

## License

MIT License — see [`LICENSE`](./LICENSE).
