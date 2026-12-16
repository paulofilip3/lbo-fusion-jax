# Methodology & Physics Formulation (`lbo-fusion-jax` v1.0)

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
