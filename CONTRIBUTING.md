# Contributing to `lbo-fusion-jax`

Contributions from nonlinear optics physicists, inertial fusion energy (IFE) laser engineers, and JAX/scientific-ML researchers are welcome!

## High-Value Contributions
- Additional fusion-grade crystal models (DKDP, CLBO, BBO, YCOB) with published Sellmeier & $dn/dT$ tensors.
- Anisotropic thermal conductivity tensor ($k_x, k_y, k_z$) and stress-induced birefringence (photoelastic) coupling.
- Multi-crystal segmented LBO cascades (e.g., dual-crystal alternating walk-off & thermal pre-compensation).
- Additional published experimental validation datasets (NIF, LLNL HAPLS, HiLASE DiPOLE, LLE OMEGA).

## Development Workflow
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
lbo-sim --export-benchmarks docs/data/benchmarks.json
```
