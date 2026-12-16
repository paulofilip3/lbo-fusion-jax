# `lbo-fusion-jax`

[![CI](https://github.com/paulofilip3/lbo-fusion-jax/actions/workflows/ci.yml/badge.svg)](https://github.com/paulofilip3/lbo-fusion-jax/actions/workflows/ci.yml)
[![Pages](https://github.com/paulofilip3/lbo-fusion-jax/actions/workflows/pages.yml/badge.svg)](https://paulofilip3.github.io/lbo-fusion-jax/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

**An open-source, JAX-differentiable 3D coupled thermal–nonlinear LBO ($\text{LiB}_3\text{O}_5$) harmonic converter ($1\omega \to 2\omega \to 3\omega$) for high-repetition-rate Inertial Fusion Energy (IFE) laser drivers.**

👉 **Interactive Web Showcase & Benchmark Explorer:** [https://paulofilip3.github.io/lbo-fusion-jax/](https://paulofilip3.github.io/lbo-fusion-jax/)

---

## Why This Exists

Scaling Inertial Fusion Energy (IFE) laser drivers from single-shot research facilities (NIF) to **10–200 Hz commercial power plants** requires kilowatt-to-megawatt average-power UV (343–355 nm) harmonic conversion in large-aperture **Lithium Triborate (LBO)** crystals. At high average power, residual UV bulk absorption induces 3D temperature gradients that shift local refractive indices ($dn/dT$), causing **thermal dephasing rollover** and **thermal lensing**.

Existing tools are either export-controlled national-lab forward codes (`Prop92`, `MIRO`), legacy non-differentiable solvers (`SNLO`), or manual COMSOL/ANSYS sweeps. `lbo-fusion-jax` is the first open-source, pure-JAX **end-to-end differentiable 3D thermo-optical solver** for LBO SHG+THG cascades:

1. **Exact Kato (1994) LBO Physics (`materials.py`):** Full Sellmeier dispersion, $dn/dT$ thermo-optic tensor, Type-I XY SHG & Type-II YZ THG phase matching, birefringent walk-off, and $d_{\text{eff}}$.
2. **3D Split-Step Fourier + RK4 Propagator (`propagator.py`):** Exact SI-unit coupled-wave equations with Fresnel diffraction, walk-off, 3D thermal lensing, 3D thermal phase mismatch, and UV two-photon absorption—verified against Boyd's analytical $\tanh^2(\Gamma L)$ law ($< 10^{-5}$) and Manley-Rowe energy conservation ($< 10^{-6}$).
3. **Exact $O(N\log N)$ 3D Heat Diffusion Solver (`thermal.py`):** 2D Type-I DST + batched JAX tridiagonal solver with Dirichlet multi-zone axial oven boundaries and convective face cooling—verified to $< 10^{-11}$ PDE residual.
4. **End-to-End JAX Autodiff Inverse Optimizer (`optimizer.py`):** Differentiates directly through the coupled 3D optical $\leftrightarrow$ thermal fixed-point loop to co-optimize crystal detuning angles and multi-zone axial oven profiles under a peak UV LIDT fluence constraint.

---

## Key Verified Results

### 1. HiLASE Experimental Validation (1030 nm &rarr; 515 nm &rarr; 343 nm @ 10 Hz)

| Benchmark | Published Lab Result | `lbo-fusion-jax` (Ideal Beam Limit) | Notes |
|---|---|---|---|
| **HiLASE 10-J Class** (`arXiv:2508.02395`, 30&times;30&times;20 mm LBO) | SHG **75%** / THG **56%** | SHG **84.6%** / THG **62.4%** | ~6–9% delta reflects ideal flat-phase super-Gaussian vs. real lab $M^2$ wavefront aberrations |
| **HiLASE 50-J / DiPOLE** (`arXiv:2407.11662`, 60&times;60&times;12 mm LBO) | THG **53%** (50 J, 530 W) | THG **70.0%** (65.8 J, 658 W) | Ideal coherence upper bound; real cryogenic multi-slab amplifier adds phase distortion |

### 2. High-Rep-Rate IFE Thermal Rollover & JAX Autodiff Recovery (50 J / 8 ns, 55&times;55 mm LBO)

| Rep Rate | Input Power | Uncompensated &eta;<sub>3&omega;</sub> | JAX Autodiff &eta;<sub>3&omega;</sub> | Efficiency Recovered | Delivered 343 nm UV Power |
|---:|---:|---:|---:|---:|---:|
| **10 Hz** | 0.50 kW | 52.0% | **66.9%** | +14.9 pts | 0.34 kW |
| **50 Hz** | 2.50 kW | 15.7% | **47.2%** | **+31.5 pts (3.0&times;)** | **1.18 kW** |
| **100 Hz** | 5.00 kW | 5.1% | **40.8%** | **+35.7 pts (8.0&times;)** | **2.04 kW** |
| **200 Hz** | 10.00 kW | 3.7% | **26.9%** | **+23.2 pts (7.3&times;)** | **2.69 kW** |

---

## Quickstart & Reproducibility

```bash
git clone https://github.com/paulofilip3/lbo-fusion-jax.git
cd lbo-fusion-jax
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Verify all 9 physics, PDE, Manley-Rowe, HiLASE & autodiff tests
pytest -v

# Simulate HiLASE 10J @ 10Hz benchmark (arXiv:2508.02395)
lbo-sim --config configs/hilase_10j.json

# Optimize a high-rep-rate IFE beamline via JAX autodiff
lbo-sim --config configs/ife_high_rep.json --optimize --steps 35

# Regenerate all HiLASE & IFE benchmarks for the interactive web showcase
lbo-sim --export-benchmarks docs/data/benchmarks.json
```

See [`METHODOLOGY.md`](./METHODOLOGY.md) for complete equations, literature citations, and validation details.

## License

MIT License — see [`LICENSE`](./LICENSE).
