# lbo-fusion-jax

**Simulates how heat limits ultraviolet conversion in LBO crystals, and tests whether shaped phase plates could fix it.**

[Read the study](https://paulofilip3.github.io/lbo-fusion-jax/) · [Sources for every constant](docs/SOURCES.md)

High-power lasers for fusion are converted from infrared to ultraviolet in lithium triborate (LBO). The crystals warm
unevenly, so different parts of the beam need different crystal angles. A phase plate can tilt each ray to the angle
its own spot needs.

## Result

Simulated infrared-to-ultraviolet efficiency at 80 kW average power through one 60 mm crystal pair, with 30 ppm/cm
ultraviolet absorption. Each option uses its own best crystal lengths (doubler + tripler, in brackets). Figures are the
worst case when the power drifts by ±10% and the plates stay as they are.

| Cooling | Re-tuned angles only | One plate | Two plates |
|---|---|---|---|
| Still air | 45% (10 + 12 mm) | 73% (10 + 18 mm) | 85% (13 + 21 mm) |
| Strong gas cooling | 69% (10 + 15 mm) | 82% (10 + 24 mm) | 91% (16 + 27 mm) |

- Gas cooling is the real competitor. Plates could replace it or add to it.
- Plates gain nothing at today's power of about 1 kW per crystal pair.
- Much of the gain comes from being able to use longer crystals. With the lengths fixed at 13 + 12 mm in still air, the
  figures at 80 kW are 45%, 56% and 62%.
- These are perfect-beam values. Real beams will do worse, and long crystals are the least forgiving.

This is a simulation. We know of no laboratory test.

## How far to trust it

Nothing is fitted. Inputs are published settings and constants.

| Check | Reference | Model |
|---|---|---|
| Phase-matching temperature, 1064 nm | 148 °C, supplier datasheet | 148.9 °C |
| Doubler bandwidth | 2.61 K, 1.33 mrad measured | 2.38 K, 1.39 mrad |
| Tripler bandwidth | 1.35 K, 1.19 mrad measured | 1.42 K, 1.36 mrad |
| Doubling efficiency, 7.1 J | 75% measured | 75.0% |
| Tripling efficiency, 6.1 J | 56% measured | 62.2% (the model assumes a perfect beam) |
| Plate effect at 80 kW | independent full-wave solver | agrees within about 1 point |

## Use it

```bash
pip install -e .
lbo-sim angles --wavelength-nm 1030 --temp 30      # cut angles and bandwidths
lbo-sim validate                                   # the table above, about a minute
lbo-sim tile --power-kw 80 --uv-absorption 30      # one crystal pair under load
python -m lbo_fusion_jax.study                     # regenerates docs/data/results.json
python -m lbo_fusion_jax.study lengths             # regenerates docs/data/lengths.json
```

## Method

1. `phasematch.py`: phase mismatch for any temperature and ray angle. `exact.py` checks it with full biaxial optics.
2. `conversion.py`: coupled-wave equations with depletion and absorption, for every ray and time slice.
3. `thermal.py`: steady 3D heat flow with direction-dependent conductivity.
4. `tile.py`: steps 1 to 3 iterated until heat and conversion agree, then the angles and plates are optimised.
5. `wavecheck.py`: a separate split-step solver with diffraction and walk-off, and the plate as a real phase screen.

The plate rule is `tilt = −(∂Δk/∂T ÷ ∂Δk/∂θ) × ΔT`, which is 1.55 mrad/K for the tripler and −0.92 mrad/K for the
doubler at 1030 nm. Turning the doubler by 180° makes the signs agree, so one plate can help both. The plate phase is
that tilt integrated along the crystal's sensitive direction.

## Not included

- Stress from uneven heating, which changes the refractive index and can crack the crystal.
- Intensity-dependent ultraviolet absorption, and absorption in coatings.
- Gas warming along the crystal, and damage limits.
- Real beam aberrations and depolarisation.

## Related work

- Beam shaping against a *uniform* thermal mismatch: [Shoulga et al., Phys. Rev. A 106, L031502 (2022)](https://doi.org/10.1103/PhysRevA.106.L031502).
- Crystals that cancel each other's thermal drift: [Cui et al., Opt. Express 25, 30479 (2017)](https://doi.org/10.1364/OE.25.030479); [Liu et al., Appl. Opt. 57, 1134 (2018)](https://doi.org/10.1364/AO.57.001134).
- A phase plate between two conversion crystals, for focal-spot smoothing: [NIF user guide](https://nifuserguide.llnl.gov/home/4-laser-system/46-focal-spot-conditioning/461-continuous-phase-plates).
- A static plate correcting thermal aberration in a high-repetition laser: [Menapace et al. (2016)](https://www.osti.gov/servlets/purl/1297660).

We found no earlier study of plates that cancel an uneven temperature profile across a large converter beam. The search
covered papers and patents in December 2026 and may have missed some. Please open an issue if you know of one.

MIT licence.
