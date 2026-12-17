# Sources

Every constant in `materials.py` and `thermal.py`, and where it comes from.

| Quantity | Value | Source |
|---|---|---|
| Refractive indices and their temperature dependence | equations in `materials.py` | K. Kato, IEEE J. Quantum Electron. 30, 2950 (1994), as printed in a [Szeged PhD thesis](https://doktori.bibl.u-szeged.hu/id/eprint/10948/1/PhD_thesis.pdf), eqs. 2.139 and 2.140 |
| Nonlinear coefficients | 0.67 pm/V (Y,X,X), 0.85 pm/V (Y,Z,Z) | Roberts (1992) tensor, same thesis, eq. 2.141 |
| Thermal conductivity | 2.7, 3.1, 4.5 W/m/K along x, y, z | [Riedel et al., Opt. Express 22, 17607 (2014)](https://bib-pubdb1.desy.de/record/207192/files/oe-22-15-17607.pdf), Table 2. They measured 3.08 ± 0.03 in a phase-matching direction |
| Density, specific heat | 2.47 g/cm³, 1.06 J/g/K | vendor data ([example](https://photonicsolutions.eu/nonlinear-crystals/lbo-crystal/)); used only for warm-up time |
| Absorption at 1030 and 515 nm | 9 and 11 ppm/cm | [Fraunhofer ILT](https://publica-rest.fraunhofer.de/server/api/core/bitstreams/f6ca80f8-ac1a-4651-a0b2-e66f40042785/content), photothermal measurement. Riedel et al. inferred 86 ± 69 ppm/cm at 515 nm by another method |
| Absorption at 343 nm | 30 and 300 ppm/cm, studied as two cases | [Mühlig and Bublitz](https://www.researchgate.net/publication/336781986_Absolute_Absorption_Measurements_in_Nonlinear_Optical_Crystals): 10 to 30 ppm/cm at best at 355 nm, varying by more than a factor of ten |
| 10 J benchmark | settings and bandwidths | [Aliasger et al., arXiv:2508.02395](https://arxiv.org/abs/2508.02395) |
| Crystal pair used in the study | 86.5 J, 10 ns, 49 mm beam, 60 mm crystals, 12 mm tripler, 30 °C | [Half-kilowatt third-harmonic experiment, arXiv:2407.11662](https://arxiv.org/abs/2407.11662). That paper does not give the doubler length; 13 mm is our assumption |
| Phase-matching temperature, 1064 nm | 148 °C | [supplier datasheet](https://www.lasercomponents.com/fileadmin/user_upload/home/Datasheets/diverse-laser-optics/laser-rods-crystals/lbo.pdf), not a primary measurement |

Not sourced, and therefore assumptions: the mount heat-transfer coefficient (5000 W/m²/K), still air (10 W/m²/K) and
the two gas-cooling levels (100 and 400 W/m²/K).
