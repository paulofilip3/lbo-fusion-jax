# Methodology & Physics Formulation (`lbo-fusion-jax` v2.0)

> **Purpose:** Complete mathematical and numerical specification of our JAX-differentiable 3D coupled thermal–nonlinear LBO harmonic converter ($1\omega \to 2\omega \to 3\omega$) for High-Repetition-Rate Inertial Fusion Energy (IFE) laser drivers, validated against HiLASE Centre 10 Hz experimental benchmarks (`arXiv:2407.11662`, `arXiv:2508.02395`).

---

## 1. LBO ($\text{LiB}_3\text{O}_5$) Dispersion & Thermo-Optic Tensor (`materials.py`)

Orthorhombic negative biaxial LBO (point group $mm2$) is modeled using Kato's (1994) room-temperature ($T_0 = 20^\circ\text{C}$) Sellmeier equations ($\lambda$ in $\mu\text{m}$):

$$\begin{aligned}
n_{x,0}^2(\lambda) &= 2.454140 + \frac{0.011249}{\lambda^2 - 0.011350} - 0.014591\lambda^2 - 6.60 \times 10^{-5}\lambda^4 \\
n_{y,0}^2(\lambda) &= 2.539070 + \frac{0.012711}{\lambda^2 - 0.012523} - 0.018540\lambda^2 + 2.00 \times 10^{-4}\lambda^4 \\
n_{z,0}^2(\lambda) &= 2.586179 + \frac{0.013099}{\lambda^2 - 0.011893} - 0.017968\lambda^2 - 2.26 \times 10^{-4}\lambda^4
\end{aligned}$$

Temperature dependence is applied linearly via published thermo-optic coefficients:

$$\frac{dn_x}{dT} = -9.3 \times 10^{-6}\,\text{K}^{-1}, \qquad \frac{dn_y}{dT} = -13.6 \times 10^{-6}\,\text{K}^{-1}, \qquad \frac{dn_z}{dT} = (-6.3 - 2.1\lambda_{\mu\text{m}}) \times 10^{-6}\,\text{K}^{-1}$$

### Principal-Plane Phase Matching
1. **Stage 1 — Type-I SHG in the XY Plane ($\theta = 90^\circ, \phi$):** $1\omega(o, z) + 1\omega(o, z) \to 2\omega(e, XY)$
   - $n_1 = n_z(\lambda_1, T)$, $\; n_2^{-2}(\phi, T) = \cos^2\phi / n_y^2(\lambda_2, T) + \sin^2\phi / n_x^2(\lambda_2, T)$, $\; d_{\text{eff}}^{\text{I}} = d_{32}\cos\phi$.
   - Exact room-temperature phase-matching angles: $\phi = 11.36^\circ$ at 1064 nm, $\phi = 13.57^\circ$ at 1030 nm.
2. **Stage 2 — Type-II THG/SFG in the YZ Plane ($\phi = 90^\circ, \theta$):** $1\omega(o, x) + 2\omega(e, YZ) \to 3\omega(o, x)$
   - $n_1 = n_x(\lambda_1, T)$, $\; n_2^{-2}(\theta, T) = \cos^2\theta / n_y^2(\lambda_2, T) + \sin^2\theta / n_z^2(\lambda_2, T)$, $\; n_3 = n_x(\lambda_3, T)$, $\; d_{\text{eff}}^{\text{II}} = d_{31}\cos\theta$.
   - Exact room-temperature phase-matching angles: $\theta = 42.67^\circ$ at 1064 nm, $\theta = 50.56^\circ$ at 1030 nm.

---

## 2. 3D Paraxial Split-Step Fourier + RK4 Propagator (`propagator.py`)

Complex field envelopes $A_j(x, y, z)$ are normalized in SI units so $I_j = \frac{1}{2}\epsilon_0 c n_j |A_j|^2$ ($\text{W/m}^2$). Each axial step $\Delta z$ applies symmetric Strang splitting:
1. **Half-step linear Fourier diffraction + birefringent walk-off + absorption** in $(k_x, k_y)$ space.
2. **Full 4th-order Runge-Kutta (RK4) nonlinear step** integrating the exact Manley-Rowe balanced coupled-wave equations with spatially varying accumulated thermal phase mismatch $\Phi(x,y,z) = \int_0^z \Delta k(x,y,z',T(x,y,z'))\,dz'$:
   - **SHG:** $\partial_z A_1 = i \frac{\omega_1 d_{\text{eff,I}}}{n_1 c} A_2 A_1^* e^{i\Phi_1}$, $\quad \partial_z A_2 = i \frac{\omega_2 d_{\text{eff,I}}}{2 n_2 c} A_1^2 e^{-i\Phi_1}$.
   - **THG:** $\partial_z A_1 = i \frac{\omega_1 d_{\text{eff,II}}}{n_1 c} A_3 A_2^* e^{i\Phi_2}$, $\quad \partial_z A_2 = i \frac{\omega_2 d_{\text{eff,II}}}{n_2 c} A_3 A_1^* e^{i\Phi_2}$, $\quad \partial_z A_3 = i \frac{\omega_3 d_{\text{eff,II}}}{n_3 c} A_1 A_2 e^{-i\Phi_2} - \frac{\beta_3}{2} I_3 A_3$.
3. **3D Thermal lensing phase screen:** $A_j \leftarrow A_j \exp\!\left(i \frac{2\pi}{\lambda_j}\frac{dn_j}{dT}(T - T_0)\Delta z\right)$.
4. **Second half-step linear diffraction + walk-off + absorption.**

Nanosecond pulses (8–10 ns, negligible group-velocity walk-off over 12–20 mm) are integrated over $N_t$ temporal quadrature slices in parallel via `jax.vmap`.

**Verified Exact Invariants (Unit-Tested):**
- Lossless plane-wave SHG matches Boyd's analytical $\eta = \tanh^2(\Gamma L)$ to $< 10^{-5}$.
- Lossless SHG & THG conserve total optical intensity (Manley-Rowe) to $< 10^{-6}$.

---

## 3. Exact $O(N\log N)$ JAX-Differentiable 3D Heat Solver (`thermal.py`)

Average volumetric heat deposition at repetition rate $f_{\text{rep}}$ is:

$$Q(x, y, z) = f_{\text{rep}} \int \left(\alpha_1 I_1 + \alpha_2 I_2 + \alpha_3 I_3 + \beta_3 I_3^2\right) dt$$

We solve $-\kappa \nabla^2 T = Q(x,y,z)$ on $[0, L_x]\times[0, L_y]\times[0, L_z]$ with Dirichlet lateral oven walls $T_{\text{oven}}(z)$ and convective Robin cooling $-k\,\partial_n T = h_{\text{face}}(T - T_{\text{amb}})$ on the front/back optical faces. Decomposing $T = T_{\text{oven}}(z) + u$ and applying an exact orthonormal 2D Type-I Discrete Sine Transform (DST-I) across $(x, y)$ diagonalizes the transverse Laplacian into $N_x N_y$ decoupled 1D tridiagonal systems solved directly via `jax.lax.linalg.tridiagonal_solve`.
- **Discrete 3D PDE residual:** $< 10^{-11}$ (machine precision).
- **Fixed-point thermal–optical coupling:** Unrolled via `jax.lax.scan`, allowing exact end-to-end `jax.grad` through the coupled thermo-optical equilibrium.

---

## 4. End-to-End JAX Autodiff Inverse Optimization (`optimizer.py`)

Using `jax.value_and_grad` + Adam, the optimizer jointly tunes:
1. **SHG detuning $\Delta\phi_1$** (automatically discovering the Craxton 2:1 photon-matching split for THG),
2. **THG detuning $\Delta\theta_2$** (compensating average thermal phase shift),
3. **3-zone axial THG oven profile** $T_{\text{oven}}(z) = T_{\text{mean}} + T_{\text{slope}}\,\tilde{z} + T_{\text{quad}}(\tilde{z}^2 - \tfrac{1}{3})$ (counteracting asymmetric axial UV absorption heating toward the exit face),

subject to a soft **Laser-Induced Damage Threshold (LIDT)** peak-fluence barrier at $0.9 \times F_{\text{LIDT}}$.

---

## 5. Multi-Slab Helium-Gas-Cooled LBO Stack Optimization (`multislab.py`)

To overcome the transverse thermal dephasing ceiling of monolithic LBO at 200 Hz (10 kW), we partition the crystal into $K \in \{1, 2, 3, 4\}$ thin slabs separated by turbulent Helium gas cooling channels ($h_{\text{He}} = 450\,\text{W/m}^2\text{K}$ on both faces, $0.3\%$/face AR reflection loss, $0.6\%$/slab). Reverse-mode JAX autodiff jointly optimizes per-slab cut angles $\{\Delta\theta_k\}_{k=1}^K$ and inter-slab gas-gap relative phase offsets $\{\Delta\Phi_{k,k+1}\}_{k=1}^{K-1}$ (which must be locked to prevent destructive $\pi$-shifted back-conversion).

---

## 6. v2.0 Production JAX Machine Learning Models

### 6.1 Neural Implicit Wavefront & Spatial Phase-Mask Pre-Shaper (`ml_wavefront.py`)
- **Architecture:** 3-layer Fourier-Feature SIREN Coordinate MLP (`17 -> 32 -> 32 -> 2`, `1,730` parameters, serialized in `models/siren_wavefront_v2.npz`) mapping transverse beam coordinates $(x,y)$ to a bounded smooth SLM/deformable-mirror phase mask $\Delta\phi_{\text{SLM}}(x,y)$ and strictly energy-conserving apodization $m(x,y)$.
- **End-to-End Physics Training:** Differentiated directly through the 3D aberrated (defocus + astigmatism + spherical + coma Zernike modes) coupled thermal–nonlinear LBO cascade via `jax.value_and_grad`, combining conversion maximization, LIDT hot-spot fluence suppression, and a spatial smoothness regularizer ($\|\nabla^2 \Delta\phi_{\text{SLM}}\|_2^2$) ensuring physical DM realizability.

### 6.2 Physics-Informed Spectral Fourier Neural Operator (FNO) + Real-Time 100 Hz MPC (`ml_fno_mpc.py`)
- **Architecture:** 2-layer JAX Spectral FNO (`rfft` $\to$ complex learned spectral weights across 6 axial Fourier modes $\to$ `irfft` + skip + GELU, `16,000+` parameters, serialized in `models/spectral_fno_v2.npz`) with dual heads predicting BOTH the full 1D axial temperature field $T(0,0,z)$ and scalar conversion efficiencies $(\eta_{2\omega}, \eta_{3\omega})$.
- **Physics-Informed Input Lifting & Split:** Input scalars include raw operating/control variables plus analytical Kato cold-crystal linear phase mismatches $(\Delta k_{\text{SHG}}, \Delta k_{\text{THG}})$ and UV heat-load proxy $f_{\text{rep}} E_{\text{pulse}} \alpha_{3\omega}$ (computed strictly from inputs — zero data leakage). Trained on 960 exact 3D coupled PDE evaluations split strictly 80/20 (`768 train / 192 held-out test`).
- **Real-Time Closed-Loop 100 Hz MPC Verification:** A single fused XLA-compiled multi-start projected-gradient solver (`jax.vmap` + `jax.lax.fori_loop`) optimizes 4 actuators `(T_oven_thg, dphi, dtheta, T_oven_shg)` in **~1 ms** (10× faster than the 10 ms 100 Hz shot interval) across a 16-step drifting beamline (rep ramp `20 -> 180 Hz`, UV absorption darkening `0.10 -> 0.20 /m`, pulse energy jitter), with **every single MPC control action verified inside the TRUE 3D coupled PDE solver**.
