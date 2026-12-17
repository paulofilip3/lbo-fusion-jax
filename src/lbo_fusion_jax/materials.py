"""LBO (LiB3O5) material data. Every number carries its source; see docs/SOURCES.md.

Optical frame: principal axes X, Y, Z with n_x < n_y < n_z (crystal a, c, b). SI units unless noted.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

C0 = 299_792_458.0
EPS0 = 8.8541878128e-12
T_REF_C = 20.0


@dataclass(frozen=True)
class LBO:
    """Constants used by the solver.

    d31, d32: magnitudes of the Roberts (1992) tensor. d32 couples (Y,Z,Z) and drives Type-I SHG in
    the XY plane; d31 couples (Y,X,X) and drives Type-II THG in the YZ plane.
    k_xyz: thermal conductivity along X, Y, Z [W/m/K] (Riedel et al. 2014, Table 2 and refs).
    alpha_*: linear absorption [1/m]. These vary from crystal to crystal by more than 10x at 3w, so
    they are inputs to sweep, not constants.
    """

    d31: float = 0.67e-12
    d32: float = 0.85e-12
    k_xyz: tuple[float, float, float] = (2.7, 3.1, 4.5)
    alpha_1w: float = 0.0009  # 9 ppm/cm
    alpha_2w: float = 0.0011  # 11 ppm/cm
    alpha_3w: float = 0.0030  # 30 ppm/cm


DEFAULT = LBO()


def indices(lam, temp_c=T_REF_C):
    """Principal indices (n_x, n_y, n_z) at vacuum wavelength lam [m] and temperature [deg C] (Kato 1994)."""
    u = lam * 1e6
    u2 = u * u
    nx = jnp.sqrt(2.4542 + 0.01125 / (u2 - 0.01135) - 0.01388 * u2)
    ny = jnp.sqrt(
        2.5390 + 0.01277 / (u2 - 0.01189) - 0.01849 * u2 + 4.3025e-5 * u2**2 - 2.9131e-5 * u2**3
    )
    nz = jnp.sqrt(
        2.5865 + 0.01310 / (u2 - 0.01223) - 0.01862 * u2 + 4.5778e-5 * u2**2 - 3.2526e-5 * u2**3
    )
    dt = temp_c - T_REF_C
    nx = nx + (-3.76 * u + 2.30) * 1e-6 * (dt + 29.13e-3 * dt**2)
    ny = ny + (6.01 * u - 19.40) * 1e-6 * (dt - 32.89e-4 * dt**2)
    nz = nz + (1.50 * u - 9.70) * 1e-6 * (dt - 74.49e-4 * dt**2)
    return nx, ny, nz
