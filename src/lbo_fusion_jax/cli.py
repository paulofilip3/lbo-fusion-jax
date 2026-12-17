"""CLI entrypoint (`lbo-sim`) for LBO 3D thermal-nonlinear simulation, JAX optimization & benchmarks."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .benchmarks import generate_benchmark_suite, hilase_10j_config
from .coupled import HarmonicCascadeConfig, simulate_cascade_3d
from .optimizer import optimize_lbo_converter


def load_config(path: Path) -> HarmonicCascadeConfig:
    data = json.loads(path.read_text(encoding="utf-8"))
    return HarmonicCascadeConfig(**data)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="JAX-differentiable 3D coupled thermal-nonlinear LBO harmonic converter."
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to beamline config JSON.")
    parser.add_argument("--optimize", action="store_true", help="Run JAX autodiff inverse optimization.")
    parser.add_argument("--steps", type=int, default=30, help="Adam optimization iterations.")
    parser.add_argument(
        "--export-benchmarks",
        type=Path,
        default=None,
        help="Run full HiLASE validation & IFE rollover suite and export JSON + JS.",
    )
    args = parser.parse_args(argv)

    if args.export_benchmarks is not None:
        models_dir = args.export_benchmarks.resolve().parents[1] / "models"
        if args.export_benchmarks.parent.name == "data":
            models_dir = args.export_benchmarks.resolve().parents[2] / "models"
        suite = generate_benchmark_suite(include_ml=True, models_dir=models_dir)
        args.export_benchmarks.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(suite, indent=2)
        args.export_benchmarks.write_text(payload, encoding="utf-8")
        js_path = args.export_benchmarks.with_suffix(".js")
        js_path.write_text(f"window.LBO_BENCHMARKS = {payload};\n", encoding="utf-8")
        print(f"Exported LBO fusion benchmark suite (incl. v2.0 ML models) to {args.export_benchmarks} and {js_path}")
        return 0

    cfg = hilase_10j_config() if args.config is None else load_config(args.config)
    if args.optimize:
        res = optimize_lbo_converter(cfg, steps=args.steps)
        print(json.dumps(asdict(res), indent=2))
    else:
        out = simulate_cascade_3d(cfg)
        summary = {
            "name": cfg.name,
            "eta_shg_pct": round(float(out["eta_shg"]) * 100.0, 2),
            "eta_thg_pct": round(float(out["eta_thg"]) * 100.0, 2),
            "uv_energy_j": round(float(out["e3_final_j"]), 2),
            "avg_uv_power_w": round(float(out["avg_uv_power_w"]), 1),
            "peak_fluence_3w_j_cm2": round(float(out["peak_fluence_3w_j_cm2"]), 2),
            "shg_delta_t_max_k": round(float(out["shg_delta_t_max_k"]), 2),
            "thg_delta_t_max_k": round(float(out["thg_delta_t_max_k"]), 2),
        }
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
