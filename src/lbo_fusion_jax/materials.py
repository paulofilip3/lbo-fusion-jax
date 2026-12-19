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
    beta_3w: float = 0.0  # intensity-dependent 3w absorption: alpha + beta*I + gamma*I^2 [m/W]
    gamma_3w: float = 0.0  # [m^3/W^2]; both zero unless a study sets them


DEFAULT = LBO()

# Elastic stiffness in the optical frame [Pa], order c11 c22 c33 c44 c55 c66 c12 c13 c23. Two
# measurements that disagree strongly; both as tabulated by Mann (2003), Table 9.4.
STIFFNESS_GUO = tuple(v * 1e10 for v in (12.71, 6.55, 23.77, 10.93, 1.78, 8.67, 5.20, 12.66, 5.76))
STIFFNESS_WANG = tuple(v * 1e10 for v in (10.92, 10.32, 16.22, 7.10, 3.60, 8.66, 1.04, 7.48, 0.89))
# Thermal expansion along X, Y, Z [1/K]: dilatometry (Guo et al. 1995, via Mann Table 9.5; Arapov et
# al. 2014 agree) and X-ray diffraction (Lin Wei et al. 1990), which is about 1.6x larger.
EXPANSION_GUO = (66.4e-6, -52.8e-6, 27.3e-6)
EXPANSION_XRAY = (108.2e-6, -88.0e-6, 33.6e-6)
# Stress tuning of the doubler, d(dk)/d(stress) [1/m/Pa] for tension along X, Y, Z. Mann (2003),
# Table 5.2 and Figs 5.4-5.5, measured at 1064 nm for a beam along X (Type I, 145 C): compression
# along Y acts like heating, 0.90-1.53e-2 cm/N; compression along Z like cooling, 0.35-0.45e-2 cm/N.
# Scaled by 1064/1030. Stress along X was not measured (set to zero here; bracket it in studies).
# Nothing comparable has been published for the tripler's geometry.
TUNING_SHG = (0.0, -1.2e-4 * 1064 / 1030, 0.40e-4 * 1064 / 1030)
TUNING_SHG_RANGE = ((-0.90e-4, -1.53e-4), (0.35e-4, 0.45e-4))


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


# Two other published thermo-optic models, used only to bracket results that rest on Kato's. Both are
# independent of wavelength and share the 20 C dispersion above. Coefficients as printed by Chen et al.,
# Opt. Express 33, 40868 (2025), eqs 4-6 and 10-12; T in deg C.
_TANG = (  # Tang, Cui and Dunn, J. Opt. Soc. Am. B 12, 638 (1995): dn/dT as polynomials in T
    (2.0342e-7, -1.9697e-8, -1.4415e-11),
    (-1.0748e-5, -7.1034e-8, -5.7387e-11),
    (-8.5998e-7, -1.5476e-7, 9.4675e-10, -2.2375e-12),
)


def indices_tang(lam, temp_c=T_REF_C):
    """Kato dispersion at 20 C plus Tang's measured dn/dT, integrated from 20 C."""
    integral = lambda c: sum(ck / (k + 1) * (temp_c ** (k + 1) - T_REF_C ** (k + 1)) for k, ck in enumerate(c))
    return tuple(n + integral(c) for n, c in zip(indices(lam, T_REF_C), _TANG))


def indices_chen(lam, temp_c=T_REF_C):
    """Kato dispersion at 20 C plus Chen's coefficients, applied as n0 + c(T) (T - 20) as in that paper."""
    nx, ny, nz = indices(lam, T_REF_C)
    dt = temp_c - T_REF_C
    cz = -49.8e-7 - 5.92e-8 * temp_c * (1 - 0.88 * jnp.exp(-3.4e-8 * temp_c**4))
    return nx + (2.034e-7 - 2.2e-8 * temp_c) * dt, ny + (-1.075e-5 - 8.1e-8 * temp_c) * dt, nz + cz * dt


INDEX_MODELS = {"kato": indices, "tang": indices_tang, "chen": indices_chen}
