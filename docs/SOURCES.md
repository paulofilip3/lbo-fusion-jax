# Sources

Every constant in `materials.py`, `thermal.py` and `study.py`, and where it comes from.

| Quantity | Value | Source |
|---|---|---|
| Refractive indices and their temperature dependence | equations in `materials.py` | K. Kato, IEEE J. Quantum Electron. 30, 2950 (1994), as printed in a [Szeged PhD thesis](https://doktori.bibl.u-szeged.hu/id/eprint/10948/1/PhD_thesis.pdf), eqs. 2.139 and 2.140 |
| Nonlinear coefficients | 0.67 pm/V (Y,X,X), 0.85 pm/V (Y,Z,Z) | Roberts (1992) tensor, same thesis, eq. 2.141 |
| Thermal conductivity | 2.7, 3.1, 4.5 W/m/K along x, y, z | [Riedel et al., Opt. Express 22, 17607 (2014)](https://bib-pubdb1.desy.de/record/207192/files/oe-22-15-17607.pdf), Table 2. They measured 3.08 ± 0.03 in a phase-matching direction |
| Density, specific heat | 2.47 g/cm³, 1.06 J/g/K | vendor data ([example](https://photonicsolutions.eu/nonlinear-crystals/lbo-crystal/)); used only for warm-up time |
| Absorption at 1030 and 515 nm | 9 and 11 ppm/cm | [Fraunhofer ILT](https://publica-rest.fraunhofer.de/server/api/core/bitstreams/f6ca80f8-ac1a-4651-a0b2-e66f40042785/content), photothermal measurement. Riedel et al. inferred 86 ± 69 ppm/cm at 515 nm by another method |
| Absorption at 343 nm | 30 and 300 ppm/cm, studied as two cases | [Mühlig and Bublitz](https://www.researchgate.net/publication/336781986_Absolute_Absorption_Measurements_in_Nonlinear_Optical_Crystals): 10 to 30 ppm/cm at best at 355 nm, varying by more than a factor of ten |
| 10 J benchmark | settings and bandwidths | [Aliasger et al., arXiv:2508.02395](https://arxiv.org/abs/2508.02395) |
| Crystal pair used in the study | 86.5 J, 10 ns, 49 mm beam, 60 mm crystals, 13 mm doubler, 12 mm tripler, 30 °C | [Pilař et al., High Power Laser Sci. Eng. 12, e96 (2024)](https://doi.org/10.1017/hpl.2024.80) for the tripling run; the doubler is described in [Divoký et al., 11, e65 (2023)](https://doi.org/10.1017/hpl.2023.60) |
| Phase-matching temperature, 1064 nm | 148 °C | [supplier datasheet](https://www.lasercomponents.com/fileadmin/user_upload/home/Datasheets/diverse-laser-optics/laser-rods-crystals/lbo.pdf), not a primary measurement |

## Type-I tripler and thermo-optic data

The Type-I tripler (XY plane, both inputs polarised along Z) uses the same dispersion equations and the 0.85 pm/V coefficient above.

| Quantity | Value | Source |
|---|---|---|
| Type-I tripling in LBO with a quartz rotator | 40% conversion to 355 nm, 1.6 times the Type-II efficiency under similar conditions | [Gapontsev et al., Opt. Express 21, 3715 (2013)](https://doi.org/10.1364/OE.21.003715) |
| Measured temperature range, Type-I tripler | 19.2 °C·cm, 8 mm crystal, 1064 nm, near 110 °C, low conversion | [Zhong et al., Opt. Express 22, 4267 (2014)](https://doi.org/10.1364/OE.22.004267), section 2. Their Table 1 lists −0.308 /cm/°C for Type I and 1.8 /cm/°C for Type II |
| Measured temperature range, Type-II tripler | 1.35 K for 20 mm at 1030 nm, 35 °C (2.70 K·cm), at high conversion | [arXiv:2508.02395](https://arxiv.org/abs/2508.02395), Fig. 14 |
| Cut angles used as a check | Type I φ = 36.1°, Type II θ = 49.7° at 1064 nm, 150 °C | SNLO values in [Qu, Osaka University dissertation (2017)](https://doi.org/10.18910/67066), Table 5.1 |
| Second thermo-optic model | dn/dT as polynomials in temperature, no wavelength dependence | Tang, Cui and Dunn, J. Opt. Soc. Am. B 12, 638 (1995), as printed in [Chen et al. (2025)](https://doi.org/10.1364/OE.575890), eqs. 4 to 6. We could not open the original |
| Third thermo-optic model | their eqs. 10 to 12, applied as n₀ + c(T)(T − 20 °C) | [Chen et al., Opt. Express 33, 40868 (2025)](https://doi.org/10.1364/OE.575890) |
| Rotator-free Type-I chain | crossed crystal axes and a split infrared polarisation; 100 W at 343 nm | [Schmittner et al., Opt. Continuum 4, 1792 (2025)](https://doi.org/10.1364/OPTCON.560352) |

Tang's polynomials are read as true derivatives and integrated from 20 °C. Read the other way they put the 1064 nm
non-critical temperature at 127 °C, far from the measured 148 °C. Both extra models are used only to bracket the
Type-I tripler's temperature shift. Kato's stays the default because it alone reproduces the Type-II range measured at 1030 nm.
For the Type-I tripler it comes closest to two experiments without reproducing them: the range of an in-plane cut at 1047 nm cooled
from 60 to 0 °C (Deki et al., CLEO 2000, paper CTuA16, 12 to 67 K·cm as quoted by Grechin et al., crystal length and mount not
reported; we have not read the original), and the range of at least 73 K in a 14.1 mm crystal cut at θ = 75°, φ = 39° for 1064.2 nm
([Grechin et al., Quantum Electron. 34, 565 (2004)](https://doi.org/10.1070/QE2004v034n06ABEH002774)). Room-temperature oven scans
of the in-plane cut at 1064 nm: 32.3 K·cm with a side face fixed and 3.05 times less with the entrance face fixed (Arapov et al.
2014, 5.33 mm crystal), who also quote 19.0 (Kato), 19 (Sasaki) and 13 K·cm (Webb and Velsko).

[Sun et al., J. Opt. Soc. Am. B 43, 2106 (2026)](https://doi.org/10.1364/JOSAB.606288) model high-power Type-II tripling
with Tang's data, for which they quote 5.1 °C·cm. The measured value at 1030 nm is 2.70 K·cm.

Not available: a measured temperature range for Type-I tripling at 1030 nm near room temperature, stress tuning for
either tripler cut, and a polarisation rotator demonstrated at this beam size.

## Heat load inferred from experiments

| Quantity | Value | Source |
|---|---|---|
| Doubling run | 121 J on the crystal at 10 Hz; efficiency 79% at the start, 76% once warm, angle re-tuned | Divoký et al. (2023), section 2 and Fig. 4 |
| Tripling run | 86.5 J on the doubler at 10 Hz; ultraviolet 55 J at the start, about 50 J after 90 minutes | Pilař et al. (2024), section 3 and Fig. 7 |
| Coating absorption used for comparison | 56 ± 17 ppm per surface at 515 nm, 11 ± 9 ppm at 1030 nm | [Gronloh et al., Fraunhofer ILT](https://publica-rest.fraunhofer.de/server/api/core/bitstreams/f6ca80f8-ac1a-4651-a0b2-e66f40042785/content). With 1210 W infrared in and 950 W green out this is about 0.07 W; bulk absorption adds 0.02 W |
| Deformable mirror on the same laser | bimorph mirror with Shack-Hartmann sensor | [Paliesek et al., High Power Laser Sci. Eng. 13, e102 (2025)](https://arxiv.org/abs/2508.02259) |

The heat load itself is not a measurement. It is the absorption at which this model loses what the experiment lost.

## Elastic and stress-optic data

Axes are the optical ones used throughout the code: X ∥ a, Y ∥ c, Z ∥ b (n_x < n_y < n_z).

| Quantity | Value | Source |
|---|---|---|
| Elastic stiffness, set 1 | c11 … c23 = 127.1, 65.5, 237.7, 109.3, 17.8, 86.7, 52.0, 126.6, 57.6 GPa (order 11, 22, 33, 44, 55, 66, 12, 13, 23) | Guo et al., J. Appl. Phys. 78, 7234 (1995), as transformed to optical axes in [Mann, TU Berlin thesis (2003)](https://doi.org/10.14279/depositonce-697), Table 9.4. We could not open the original |
| Elastic stiffness, set 2 | 109.2, 103.2, 162.2, 71.0, 36.0, 86.6, 10.4, 74.8, 8.9 GPa | Wang et al., Appl. Phys. Lett. 67, 2462 (1995), same table. The two sets disagree strongly, so both are used |
| Thermal expansion, dilatometry | 66.4, −52.8, 27.3 ×10⁻⁶ /K | Guo et al. (1995) via Mann, Table 9.5. [Arapov et al., Laser Phys. Lett. 11, 125402 (2014)](https://doi.org/10.1088/1612-2011/11/12/125402) measured similar values |
| Thermal expansion, X-ray | 108.2, −88.0, 33.6 ×10⁻⁶ /K | [Lin Wei et al., J. Phys. D 23, 1073 (1990)](https://doi.org/10.1088/0022-3727/23/8/012), abstract |
| Stress tuning of the doubler | compression along Y acts like heating: (Δσ·l) = 510 ± 110 N/cm full width; along Z like cooling: 1420 ± 180 N/cm | Mann (2003), Table 5.2 and section 5.4. Measured at 1064 nm, 145 °C, beam along X. Those widths correspond to 1.09 and 0.39 ×10⁻² cm/N. The model uses the middle of the individual measurements, 1.2 and 0.40 ×10⁻² cm/N, scaled by 1064/1030 and assumed unchanged at 30 °C and at our 13.5° cut. The rod check uses the averaged values, as Mann did |
| Rod calculation used as a check | free 3 × 3 × 15 mm rod, 0.75 mm beam radius; values read from the figure | Mann (2003), section 5.5.2 and Fig. 5.7 |

Not available: stress tuning for stress along X, any stress tuning for the tripler's geometry, and a measured
strength for LBO. Mann kept his tests below about 6 MPa because LBO broke much more easily than KTP when clamped unevenly.

Not sourced, and therefore assumptions: the mount heat-transfer coefficient (5000 W/m²/K), still air (10 W/m²/K) and
strong gas cooling of the faces (400 W/m²/K).

The off-plane module `directions.py` needs the relative signs of the nonlinear coefficients: d(Y;X,X) = −0.67, d(Y;Z,Z) = +0.85 and
d(Y;Y,Y) = +0.04 pm/V in the optical frame, tabulated with opposite signs for the first two (∓0.67, ±0.85, ±0.04) in the handbooks that quote Roberts (1992), and so in eq. 2.141
of the Szeged thesis cited for the indices. The in-plane solver uses the magnitudes only.
