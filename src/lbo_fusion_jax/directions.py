"""Phase matching in LBO along directions outside the principal planes.

Angles are polar: theta from optical Z, phi from X in the XY plane, so theta = 90 deg is the XY plane
that `phasematch` works in. The two waves of each colour are "slow" (larger index) and "fast".

Kinds: "thg1" slow 1w + slow 2w -> fast 3w, "shg1" slow + slow -> fast 2w, "shg2" slow + fast -> fast 2w.

The temperature slope of the mismatch changes along each locus and crosses zero on some of them. For
tripling that direction was calculated and demonstrated at 1064 nm by Grechin, Dmitriev, D'yakov and
Pryalkin, Quantum Electron. 34, 565 (2004), who call it temperature-noncritical. Only the refractive
indices enter here: the rotation of the lattice by anisotropic expansion in a clamped crystal
(Arapov et al., Laser Phys. Lett. 11, 125402 (2014)) is as large and depends on the mount.
"""

import numpy as np
from scipy.optimize import brentq

from .materials import DEFAULT, INDEX_MODELS

KINDS = ("thg1", "shg1", "shg2")


def unit(theta, phi):
    return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])


def modes(n, s):
    """Indices (slow, fast) and unit D vectors of the two waves along unit vector s; n = (nx, ny, nz)."""
    a = 1 / np.asarray(n, float) ** 2
    u = np.cross(s, [0, 0, 1.0]) if abs(s[2]) < 0.9 else np.cross(s, [1.0, 0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(s, u)
    w, e = np.linalg.eigh(np.array([[u @ (a * u), u @ (a * v)], [v @ (a * u), v @ (a * v)]]))
    return 1 / np.sqrt(w), [e[0, i] * u + e[1, i] * v for i in (0, 1)]


def _waves(kind, lam1, theta, phi, temp, model):
    """[(index, unit E)] for the three waves of the interaction (two inputs, then the output)."""
    s = unit(theta, phi)
    order, pick = ((1, 2, 3), (0, 0, 1)) if kind == "thg1" else ((1, 1, 2), (0, 0 if kind == "shg1" else 1, 1))
    out = []
    for m, i in zip(order, pick):
        n = np.array([float(x) for x in INDEX_MODELS[model](lam1 / m, temp)])
        nn, d = modes(n, s)
        e = d[i] / n**2  # E is along D / n_i^2 in the principal frame
        out.append((nn[i], e / np.linalg.norm(e), m))
    return out


def mismatch(kind, lam1, theta, phi, temp, model="kato"):
    """k of the inputs minus k of the output [1/m]."""
    (n1, _, m1), (n2, _, m2), (n3, _, m3) = _waves(kind, lam1, theta, phi, temp, model)
    return 2 * np.pi / lam1 * (m1 * n1 + m2 * n2 - m3 * n3)


D_YYY = 0.04e-12  # the small third coefficient [m/V], same source as the two in `materials`


def d_eff(kind, lam1, theta, phi, temp, model="kato", mat=DEFAULT):
    """|d_eff| [m/V] with Kleinman symmetry. LBO's polar axis is optical Y (X = a, Y = c, Z = b).

    Outside the principal planes the two large coefficients interfere, so their relative sign counts:
    d(Y;X,X) = -0.67, d(Y;Z,Z) = +0.85, d(Y;Y,Y) = +0.04 pm/V. `materials` keeps magnitudes, which is
    all the in-plane solver needs.
    """
    (_, e1, _), (_, e2, _), (_, e3, _) = _waves(kind, lam1, theta, phi, temp, model)
    a, b = -mat.d31, mat.d32
    p = np.array([a * (e1[0] * e2[1] + e1[1] * e2[0]),
                  a * e1[0] * e2[0] + b * e1[2] * e2[2] + D_YYY * e1[1] * e2[1],
                  b * (e1[2] * e2[1] + e1[1] * e2[2])])
    return abs(e3 @ p)


def locus_phi(kind, lam1, theta, temp, model="kato", span=(1e-4, np.pi / 2 - 1e-4), n=91):
    """Azimuths [rad] at which the interaction is phase matched for this polar angle."""
    f = lambda p: mismatch(kind, lam1, theta, p, temp, model)
    g = np.linspace(*span, n)
    v = [f(p) for p in g]
    return [brentq(f, a, b) for a, b, x, y in zip(g[:-1], g[1:], v[:-1], v[1:]) if x * y < 0]


def slope(kind, lam1, theta, phi, temp, model="kato", h=0.5):
    """d(mismatch)/dT [1/m/K] for a fixed direction."""
    return (mismatch(kind, lam1, theta, phi, temp + h, model) - mismatch(kind, lam1, theta, phi, temp - h, model)) / (2 * h)


def angular_gradient(kind, lam1, theta, phi, temp, model="kato", e=1e-4):
    """Largest d(mismatch)/d(angle) inside the crystal [1/m/rad]."""
    f = lambda t, p: mismatch(kind, lam1, t, p, temp, model)
    g_t = (f(theta + e, phi) - f(theta - e, phi)) / (2 * e)
    g_p = (f(theta, phi + e) - f(theta, phi - e)) / (2 * e) / np.sin(theta)
    return float(np.hypot(g_t, g_p))


def _cut(lam1, theta, temp, model):
    """The Type-I tripling direction at this polar angle (the branch that ends at phi ~ 40 deg in XY)."""
    return brentq(lambda p: mismatch("thg1", lam1, theta, p, temp, model), 0.5, 1.0)


def noncritical_direction(lam1, temp, model="kato", span=(np.radians(55), np.radians(89.9))):
    """(theta, phi) [rad] of the Type-I tripling direction whose temperature slope is zero at `temp`."""
    f = lambda t: slope("thg1", lam1, t, _cut(lam1, t, temp, model), temp, model)
    theta = brentq(f, *span)
    return theta, _cut(lam1, theta, temp, model)


def turnover_temperature(lam1, theta, model="kato", span=(-60.0, 150.0)):
    """Temperature [degC] at which a Type-I tripler cut at polar angle theta has zero temperature slope.

    The cut is the phase-matched direction at that same temperature. theta = pi / 2 is the usual XY cut.
    """
    f = lambda t: slope("thg1", lam1, theta, _cut(lam1, theta, t, model), t, model)
    return brentq(f, *span)


def zero_slope_doubling(lam1, temp, model="kato", span=(np.radians(45), np.radians(75))):
    """(theta, phi) [rad] on the Type-I doubling locus where the temperature slope is zero at `temp`."""
    cut = lambda t: locus_phi("shg1", lam1, t, temp, model)[0]
    theta = brentq(lambda t: slope("shg1", lam1, t, cut(t), temp, model), *span)
    return theta, cut(theta)


def width_k_cm(s):
    """Low-gain full width at half maximum [K cm] for a temperature slope s [1/m/K] (local-slope value)."""
    return 2 * 2.7831 / abs(s) * 100 if s else np.inf


def temperature_fwhm(kind, lam1, theta, phi, temp, length, model="kato", reach=150.0, n=6001):
    """Full width at half maximum [K] of the low-gain sinc^2 curve around `temp`, from the whole
    mismatch curve rather than its local slope. The two differ wherever the slope is small or changes."""
    t = np.linspace(temp - reach, temp + reach, n)
    dk = np.array([mismatch(kind, lam1, theta, phi, x, model) for x in t])
    e = np.sinc(dk * length / 2 / np.pi) ** 2
    lo = hi = int(np.argmin(abs(t - temp)))
    if e[lo] < 0.5:
        raise ValueError("the direction is not phase matched at this temperature")
    while lo > 0 and e[lo] >= 0.5:
        lo -= 1
    while hi < n - 1 and e[hi] >= 0.5:
        hi += 1
    if e[lo] >= 0.5 or e[hi] >= 0.5:
        raise ValueError("the curve is still above half maximum at the end of the scan: raise `reach`")
    return float(t[hi] - t[lo])
