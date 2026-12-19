"""Thermoelastic deformation of a rectangular crystal (trilinear hexahedral finite elements).

Lab frame as in `thermal`: x non-critical, y critical, z along the beam; arrays are ordered (z, y, x).
Displacement components are ordered (x, y, z). Voigt order: xx, yy, zz, yz, xz, xy, with engineering
shear strains. The crystal is free (no mount forces); six nodal constraints remove rigid motion.

Three things follow from the displacement field u and matter for phase matching:
  stress           -> fracture risk, and index changes through the piezo-optic effect
  lattice rotation -> the crystal axes turn relative to the beam (Arapov et al. 2014 for uniform heating)
  face slope       -> the entrance face tilts locally and refracts the beam
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def voigt_to_tensor(c):
    t = np.zeros((3, 3, 3, 3))
    for a, (i, j) in enumerate(VOIGT):
        for b, (k, l) in enumerate(VOIGT):
            t[i, j, k, l] = t[j, i, k, l] = t[i, j, l, k] = t[j, i, l, k] = c[a, b]
    return t


def tensor_to_voigt(t):
    return np.array([[t[i, j, k, l] for (k, l) in VOIGT] for (i, j) in VOIGT])


def rotate_stiffness(c, axes):
    """Stiffness (6x6) in the lab frame. axes[i] = lab axis i written in the crystal frame."""
    r = np.asarray(axes, float)
    return tensor_to_voigt(np.einsum("ia,jb,kc,ld,abcd->ijkl", r, r, r, r, voigt_to_tensor(np.asarray(c, float))))


def rotate_rank2(diag, axes):
    r = np.asarray(axes, float)
    return r @ np.diag(diag) @ r.T


def strain_voigt(e):
    """3x3 strain tensor -> Voigt vector with engineering shears."""
    return np.array([e[0, 0], e[1, 1], e[2, 2], 2 * e[1, 2], 2 * e[0, 2], 2 * e[0, 1]])


def orthorhombic(c11, c22, c33, c44, c55, c66, c12, c13, c23):
    c = np.zeros((6, 6))
    c[0, 0], c[1, 1], c[2, 2], c[3, 3], c[4, 4], c[5, 5] = c11, c22, c33, c44, c55, c66
    c[0, 1] = c[1, 0] = c12
    c[0, 2] = c[2, 0] = c13
    c[1, 2] = c[2, 1] = c23
    return c


def isotropic(young, poisson):
    lam = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    mu = young / (2 * (1 + poisson))
    return orthorhombic(lam + 2 * mu, lam + 2 * mu, lam + 2 * mu, mu, mu, mu, lam, lam, lam)


_CORNERS = np.array([[sx, sy, sz] for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)], float)


def _grad_shape(xi, d):
    """Gradients of the 8 shape functions w.r.t. (x, y, z) at local point xi. Shape (8, 3)."""
    g = np.empty((8, 3))
    for a, s in enumerate(_CORNERS):
        f = 1 + s * xi
        g[a] = [s[0] * f[1] * f[2], s[1] * f[0] * f[2], s[2] * f[0] * f[1]]
    return g / 8 * (2 / np.asarray(d))


def _b_matrix(g):
    b = np.zeros((6, 24))
    for a in range(8):
        gx, gy, gz = g[a]
        b[:, 3 * a : 3 * a + 3] = [[gx, 0, 0], [0, gy, 0], [0, 0, gz], [0, gz, gy], [gz, 0, gx], [gy, gx, 0]]
    return b


class Mesh:
    """Regular grid of nz x ny x nx elements with a cached factorisation."""

    def __init__(self, shape, size, c_lab):
        self.shape = nz, ny, nx = tuple(int(v) for v in shape)
        self.size = tuple(float(v) for v in size)
        self.d = d = (self.size[2] / nx, self.size[1] / ny, self.size[0] / nz)  # dx, dy, dz
        self.c = c = np.asarray(c_lab, float)
        gp = 1 / np.sqrt(3)
        vol = d[0] * d[1] * d[2]
        self.bs = [_b_matrix(_grad_shape(s * gp, d)) for s in _CORNERS]
        ke = sum(b.T @ c @ b for b in self.bs) * vol / 8
        self.fe = sum(b.T @ c for b in self.bs) * vol / 8  # (24, 6): load per unit thermal strain
        node = lambda k, j, i: (k * (ny + 1) + j) * (nx + 1) + i
        kk, jj, ii = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
        en = np.stack([node(kk + (s[2] > 0), jj + (s[1] > 0), ii + (s[0] > 0)) for s in _CORNERS], -1).reshape(-1, 8)
        self.edof = edof = (3 * en[:, :, None] + np.arange(3)).reshape(-1, 24)
        ndof = 3 * (nz + 1) * (ny + 1) * (nx + 1)
        rows, cols = np.repeat(edof, 24, 1).ravel(), np.tile(edof, (1, 24)).ravel()
        k = sp.coo_matrix((np.tile(ke.ravel(), len(edof)), (rows, cols)), shape=(ndof, ndof)).tocsc()
        fixed = [3 * node(0, 0, 0) + q for q in range(3)]
        fixed += [3 * node(0, 0, nx) + 1, 3 * node(0, 0, nx) + 2, 3 * node(0, ny, 0) + 2]
        self.free = np.setdiff1d(np.arange(ndof), fixed)
        self.lu = splu(k[self.free][:, self.free].tocsc())
        self.ndof = ndof
        self.h0 = _grad_shape(np.zeros(3), d)  # shape-function gradients at the element centre

    def solve(self, dt, alpha_lab):
        """Displacements for a temperature rise dt (nz, ny, nx) [K]. Returns nodal u (nz+1, ny+1, nx+1, 3)."""
        eth = strain_voigt(np.asarray(alpha_lab, float))
        f = np.zeros(self.ndof)
        np.add.at(f, self.edof, (self.fe @ eth)[None, :] * np.asarray(dt, float).reshape(-1, 1))
        u = np.zeros(self.ndof)
        u[self.free] = self.lu.solve(f[self.free])
        nz, ny, nx = self.shape
        return u.reshape(nz + 1, ny + 1, nx + 1, 3)

    def gradient(self, u):
        """Displacement gradient du_i/dx_j at element centres, shape (nz, ny, nx, 3, 3)."""
        ue = u.reshape(-1)[self.edof].reshape(-1, 8, 3)
        return np.einsum("eai,aj->eij", ue, self.h0).reshape(*self.shape, 3, 3)

    def stress(self, u, dt, alpha_lab):
        """Stress (Voigt) at element centres, shape (nz, ny, nx, 6) [Pa].

        The temperature is constant within an element, so the centre is the consistent sampling point.
        """
        ue = u.reshape(-1)[self.edof]
        eth = strain_voigt(np.asarray(alpha_lab, float))
        b0 = _b_matrix(self.h0)
        out = (ue @ b0.T - np.asarray(dt, float).reshape(-1, 1) * eth) @ self.c.T
        return out.reshape(*self.shape, 6)


def to_tensor(s):
    """Voigt stresses s[..., 6] -> symmetric tensors [..., 3, 3]."""
    m = np.empty(s.shape[:-1] + (3, 3))
    for a, (i, j) in enumerate(VOIGT):
        m[..., i, j] = m[..., j, i] = s[..., a]
    return m


def principal_max(s):
    """Largest principal stress for Voigt stresses s[..., 6]."""
    return np.linalg.eigvalsh(to_tensor(s))[..., -1]


def crystal_normal_stress(s, axes):
    """Normal stresses along the crystal axes X, Y, Z, shape [..., 3], from lab-frame Voigt stresses."""
    r = np.asarray(axes, float)
    return np.einsum("ia,...ij,ja->...a", r, to_tensor(s), r)


@lru_cache(maxsize=8)
def _mesh(shape, size, c_key):
    return Mesh(shape, size, np.array(c_key).reshape(6, 6))


def mesh(shape, size, c_lab):
    return _mesh(tuple(shape), tuple(float(v) for v in size), tuple(np.asarray(c_lab, float).ravel()))


def optics_terms(m: Mesh, u):
    """Lattice rotation and entrance-face slope in the critical (y-z) plane.

    Returns (rot, slope): rot (nz, ny, nx) is the angle by which the beam direction, seen from the
    crystal lattice, moves towards +y; slope (ny, nx) is nu = -du_z/dy on the entrance face, the tilt
    of the face normal towards +y. A ray then sees cut + rot + nu and external tilt - nu.
    """
    g = m.gradient(u)
    rot = 0.5 * (g[..., 2, 1] - g[..., 1, 2])
    uz = u[0, :, :, 2]
    duz = (uz[1:, :] - uz[:-1, :]) / m.d[1]
    slope = -0.5 * (duz[:, 1:] + duz[:, :-1])
    return rot, slope


def rotate_piezooptic(pi, axes):
    """Piezo-optic matrix (dB_a = pi_ab sigma_b, Voigt, no factors on stress) in the lab frame."""
    half = np.array([1, 1, 1, 0.5, 0.5, 0.5])
    r = np.asarray(axes, float)
    t = np.einsum("ia,jb,kc,ld,abcd->ijkl", r, r, r, r, voigt_to_tensor(np.asarray(pi, float) * half))
    return tensor_to_voigt(t) / half
