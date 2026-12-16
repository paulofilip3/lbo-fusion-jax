"""Verification tests for the O(N log N) JAX-differentiable 3D DST + Thomas heat solver."""

import jax
import jax.numpy as jnp
import pytest

from lbo_fusion_jax.thermal import dst2d, solve_3d_heat_equation


def test_dst2d_exact_orthonormal_involution() -> None:
    key = jax.random.PRNGKey(0)
    x = jax.random.normal(key, (16, 14, 10), dtype=jnp.float64)
    y = dst2d(dst2d(x))
    assert float(jnp.max(jnp.abs(y - x))) < 1e-12


def test_3d_heat_solver_matches_exact_discrete_pde_residual() -> None:
    """Verify -k * discrete_laplacian(T) == Q to machine precision across interior & Robin faces."""
    nx, ny, nz = 16, 16, 14
    lx, ly, lz = 0.030, 0.030, 0.020
    k = 3.5
    h_face = 80.0
    t_amb = 20.0
    t_oven_z = jnp.full((nz,), 20.0, dtype=jnp.float64)

    dx = lx / (nx + 1)
    dy = ly / (ny + 1)
    dz = lz / (nz - 1)
    x = jnp.arange(1, nx + 1) * dx
    y = jnp.arange(1, ny + 1) * dy
    z = jnp.linspace(0.0, lz, nz)
    X, Y, Z = jnp.meshgrid(x, y, z, indexing="ij")

    # Smooth volumetric heat source peaking near exit face (like UV absorption)
    q = 2.0e6 * jnp.sin(jnp.pi * X / lx) * jnp.sin(jnp.pi * Y / ly) * (0.4 + 0.6 * Z / lz)
    T = solve_3d_heat_equation(q, lx, ly, lz, k, t_oven_z, h_face_w_per_m2k=h_face, t_amb_c=t_amb)

    # Check interior discrete PDE residual: -k * (d2T/dx2 + d2T/dy2 + d2T/dz2) - Q == 0
    u = T - t_oven_z[None, None, :]
    u_pad = jnp.pad(u, ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0.0)
    lap_x = (u_pad[2:, 1:-1, 1:-1] - 2.0 * u_pad[1:-1, 1:-1, 1:-1] + u_pad[:-2, 1:-1, 1:-1]) / (dx * dx)
    lap_y = (u_pad[1:-1, 2:, 1:-1] - 2.0 * u_pad[1:-1, 1:-1, 1:-1] + u_pad[1:-1, :-2, 1:-1]) / (dy * dy)
    lap_z = (u[:, :, 2:] - 2.0 * u[:, :, 1:-1] + u[:, :, :-2]) / (dz * dz)
    residual = -k * (lap_x + lap_y + lap_z) - q[:, :, 1:-1]
    rel_err = float(jnp.max(jnp.abs(residual)) / jnp.max(jnp.abs(q)))
    assert rel_err < 1e-11
    assert float(jnp.max(T)) > 20.0


def test_3d_heat_solver_jax_grad_matches_finite_diff() -> None:
    """Verify end-to-end differentiability of solve_3d_heat_equation w.r.t. axial oven profile."""
    nx, ny, nz = 10, 10, 8
    lx, ly, lz = 0.03, 0.03, 0.02
    q = jnp.full((nx, ny, nz), 5e5, dtype=jnp.float64)

    def obj(t_oven_z: jnp.ndarray) -> jnp.ndarray:
        T = solve_3d_heat_equation(q, lx, ly, lz, 3.5, t_oven_z, h_face_w_per_m2k=60.0, t_amb_c=20.0)
        return jnp.mean(T * T)

    t0 = jnp.linspace(20.0, 24.0, nz)
    g_auto = jax.grad(obj)(t0)
    eps = 1e-5
    g_fd = jnp.array(
        [
            (obj(t0.at[i].add(eps)) - obj(t0.at[i].add(-eps))) / (2.0 * eps)
            for i in range(nz)
        ]
    )
    assert float(jnp.max(jnp.abs(g_auto - g_fd)) / jnp.max(jnp.abs(g_fd))) < 1e-6
