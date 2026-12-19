# lbo-fusion-jax

**Simulates how heat limits ultraviolet conversion in LBO crystals, and tests ways to recover the loss: a different tripler cut, a shaped wavefront, crossed crystals and a holder that cools through the faces only.**

[Read the study](https://paulofilip3.github.io/lbo-fusion-jax/) · [Sources for every constant](docs/SOURCES.md)

Large lasers for fusion research are converted from infrared to ultraviolet in lithium triborate (LBO). The crystals
warm unevenly, so different parts of the beam need different crystal angles. This project models that loss, checks the
model against published experiments, and tests remedies. Results 6 to 8 are new in version 3.3.

## Results

**1. Two kilowatt experiments imply far more heat than LBO's absorption explains.** A 60 mm doubler at 1.2 kW lost
4% of its output as it warmed, and the same doubler with a tripler lost 9% of its ultraviolet
([Divoký et al., 2023](https://doi.org/10.1017/hpl.2023.60); [Pilař et al., 2024](https://doi.org/10.1017/hpl.2024.80)).
The model reproduces the first only if 0.8 to 1.4 W of heat reaches the doubler. That is about 0.1% of the beam and roughly 55 to 90
times what published bulk absorption gives. The same heat load then predicts a 6% to 13% ultraviolet loss in
the second experiment, which lost 9%. Bulk absorption plus good coatings would give about 0.1 W. The source of the rest
is unknown.

The picture of the converted beam can tell the sources apart. In the model, absorption inside the crystals dims the
centre and the rim, and a holder that is warm on one side dims a band next to that side. The picture published after
warm-up is dimmer towards one side and has no dip in the centre. Dividing the warm camera image by the cold one would
settle it.

**2. A Type-I tripler loses far less to the same heat.** Today's tripler is cut for Type-II phase matching. LBO's
Type-I cut shifts by +22 /m/K with temperature at 1030 nm in Kato's thermo-optic data, against −175 /m/K for Type II.
Two other data sets give +52 and +53 against −94 and −101, so the advantage is between 1.8 and 8 times. Two experiments
at nearby wavelengths are closer to Kato's data than to the others for this cut, without validating them (result 6). Its nonlinear coefficient is also 1.5 times larger. Model efficiency with re-tuned angles only, in
still air and without wavefront optics:

| Tripler | Doubler + tripler | Cold | 0.865 kW | 2 kW | 80 kW, bulk absorption only |
|---|---|---|---|---|---|
| Type II, as today | 13 + 12 mm | 61.9% | 53.8% | 35.9% | 45.7% |
| Type II, lengthened to match Type I when cold | 10 + 18 mm | 81.0% | 53.0% | 26.8% | 36.7% |
| Type I | 10 + 12 mm | 81.0% | 80.8% | 77.4% | 79.8% |
| Type I, least favourable temperature data | 10 + 12 mm | 81.0% | 79.2% | 70.0% | 76.0% |
| Type I without a rotator | 16 + 15 mm | 77.5% | 75.6% | 67.7% | 73.0% |

The 0.865 and 2 kW columns use the heat load the experiments imply. With that load and still air, the Type-I layout
loses 5% of its output at 2.1 kW, where today's layout does at 0.5 kW.

The cut itself is known. It has been used for its efficiency
([Gapontsev et al., 2013](https://doi.org/10.1364/OE.21.003715)) and for its thermal stability in a small industrial
laser at 1047 nm ([Deki et al., 2000](https://opg.optica.org/abstract.cfm?uri=CLEO-2000-CTuA16)). Its temperature range
has been measured at 1064 nm ([Zhong et al., 2014](https://doi.org/10.1364/OE.22.004267);
[Arapov et al., 2014](https://doi.org/10.1088/1612-2011/11/12/125402)). We have not found it sized for the heat in
large joule-class triplers. It has three costs:

- It needs a polarisation rotator between the crystals, which is not modelled. The alternative is to split the infrared
  polarisation and use a longer doubler, as in the last row.
- Its angular tolerance is three times tighter: 1.4 mrad for 12 mm against 4.1 mrad at low conversion, and 1.0 against
  3.7 mrad at full conversion.
- Its temperature shift has not been measured at 1030 nm. Oven scans of this cut at 1064 nm gave 10.6 to 32.3 K·cm
  depending on how the crystal was held: LBO expands unevenly, so a clamped crystal's lattice turns against its faces
  (Arapov et al.). Kato's index data alone give 17 K·cm. The "least favourable" row forces the shift to ±60 /m/K.

With this cut and Kato's data the doubler becomes the limit, and the wavefront optics below still help. At 4 kW the Type-I layout gives
68% re-tuned, 77% with one optic and 81% with two.

**3. A shaped wavefront recovers the loss in simulation.** Each ray is tilted to the angle its own spot needs. A
temperature slope across the beam needs a quadratic wavefront (focus and astigmatism), and a bowl-shaped profile needs a
cubic one. Model efficiency for the tripling experiment, with the heat scaled to the measured loss:

| Where the heat is | Needed to match the loss | Re-tuned only | One optic, quadratic | One optic, cubic | Two optics, cubic | Two optics, free-form |
|---|---|---|---|---|---|---|
| Infrared and green absorption, both crystals | 76× published absorption | 56.5% | 56.5% | 61.7% | 61.8% | 62.0% |
| Absorption at all three wavelengths | 47× published absorption | 56.5% | 56.5% | 60.3% | 61.8% | 62.0% |
| Ultraviolet absorption alone | 99× published absorption | 56.5% | 56.5% | 57.8% | 61.8% | 62.0% |
| Holder warmer on one side, along the sensitive direction | 2.6 K warmer | 56.5% | 59.8% | 60.5% | 61.9% | 62.1% |
| Holder warmer on one side, across it | 2.2 K warmer | 56.5% | 60.1% | 60.6% | 62.0% | 62.1% |

One optic sits before the doubler. With two, the second sits between the crystals. Without heat the model gives 62.1%.
The quadratic shapes are 5 to 27 wavelengths deep within the beam and the cubic ones 6 to 38.

**4. Stress matters in large crystals.** With measured stress-tuning coefficients for the doubler
([Mann, 2003](https://doi.org/10.14279/depositonce-697)), heat-induced stress shifts the phase matching of a 60 mm
crystal by 0.5 to 1.6 times as much as the temperature does, and partly opposes it. The spread comes from conflicting
published elastic data. Mann found the effect small in a 3 mm rod, and the solver here reproduces his rod result. No
such coefficients have been published for the tripler. The calculated tension at the tripler's rim is 1.6 to 3.3 MPa for each
kelvin between its centre and edge, and LBO's strength is not well established.

**5. Scaling up depends on finding the heat.** Power at which 5% of the output is lost, with 13 + 12 mm crystals:

| Heat load and cooling | Re-tuned angles only | One optic | Two optics |
|---|---|---|---|
| As the experiments imply, still air | 0.5 kW | 1.0 kW | not reached |
| As the experiments imply, strong gas cooling | 2.1 kW | 4.7 kW | not reached |
| Bulk absorption only, still air | 29 kW | 56 kW | not reached |
| Bulk absorption only, strong gas cooling | 120 kW | not reached | not reached |

"Not reached" means below 5% up to the highest power run, 8 kW for the first two rows and 160 kW for the others.

If each option may choose its own crystal lengths, the worst-case efficiencies with ±10% drift are:

| Heat load, power and cooling | Re-tuned angles only | One optic | Two optics |
|---|---|---|---|
| As the experiments imply, 2 kW, still air | 36% (10 + 12 mm) | 65% (10 + 15 mm) | 76% (13 + 21 mm) |
| As the experiments imply, 2 kW, strong gas cooling | 65% (10 + 15 mm) | 79% (10 + 21 mm) | 87% (16 + 24 mm) |
| Bulk absorption only, 80 kW, still air | 46% (10 + 12 mm) | 73% (10 + 18 mm) | 82% (13 + 24 mm) |
| Bulk absorption only, 80 kW, strong gas cooling | 69% (13 + 18 mm) | 77% (16 + 18 mm) | 91% (16 + 27 mm) |

Lengths are doubler + tripler.

Gas cooling of the faces is the established remedy, and at today's power it does most of the job.

Four limits of the wavefront remedy show up in the model:

- A fixed optic suits one heat load. Two optics made for 2 kW give 62% at that power and 34% on a cold
  start, where no optic gives 62%. An adjustable mirror avoids this.
- The ultraviolet beam leaves with three times the optic's shape and needs a matching optic before focusing. With it,
  the focal peak on the checked line is 38% to 86% of ideal. The heated beam without any optic reaches 18% to 23%. Both
  figures include thermal lensing in the crystals.
- The optics must line up with the heat pattern. With two optics, an offset of 1, 2 and 4 mm costs 0.1, 0.5 and 2.0 points
  at 0.865 kW, and 0.7, 2.7 and 9.4 at 2 kW.
- Optics designed from temperature alone, ignoring stress in the doubler, lose up to 4 points.

These are simulations with a perfect beam. Neither remedy has been tried on a large heated crystal, as far as we know.

**6. The tripler can be made insensitive to temperature. For the doubler it costs most of the conversion strength.**
A quartz oscillator is cut so that its frequency stops changing with temperature at one point. LBO's Type-I tripler
has such a point, and both ways of reaching it are published. Deki et al. cooled a Type-I tripler at 1047 nm from 60 to
0 °C and its temperature range grew from 12 to 67 K·cm (figures as quoted by Grechin et al.; we have not read the
original). [Grechin et al. (2004)](https://doi.org/10.1070/QE2004v034n06ABEH002774) tilted the cut out of the principal
plane instead and measured a range of at least 73 K in a 14.1 mm crystal at 1064 nm.

The three published index data sets can be compared with both experiments. Kato's come closest. None reproduces them,
and the comparison does not validate any of them:

| | Published | Kato (1994) | Tang (1995) | Chen (2025) |
|---|---|---|---|---|
| Direction of zero temperature slope, 1064 nm (θ, φ) | 74.8°, 39.3°, calculated by Grechin et al. | 74.3°, 39.4° | 66.1°, 41.5° | 68.1°, 40.9° |
| Range of a 14.1 mm crystal cut at θ = 75° | at least 73 K, measured | 50 K | 10 K | 15 K |
| Range at 1047 nm, 60 °C, in-plane cut, if 10 mm long | 12 K·cm, measured | 11 | 13 | 40 |
| The same at 0 °C | 67 K·cm, measured | 63 | 6 | 36 |

Grechin's crystal still converted fully 50 K above room temperature, where Kato's data predict under 1% of the peak.
The authors attribute part of their range to the mount. We could not establish which index data they used for the
direction, so the agreement there may not be independent. Deki's crystal length was not reported, and near a zero of
the slope the range no longer scales with length: Kato's data give 42, 63 and 97 K·cm at 0 °C for 5, 10 and 20 mm.

At 1030 nm the two routes join into one design curve, which we have not found published. With Kato's data the usual
in-plane cut has zero slope at −0.4 °C, and tilting the cut raises that temperature at a cost in conversion strength:

| Cut tilted out of the plane by | 0° | 6° | 10° | 12° | 14° | 18° |
|---|---|---|---|---|---|---|
| Temperature of zero slope | −0.4 °C | 7 °C | 19 °C | 28 °C | 38 °C | 62 °C |
| Nonlinear coefficient | 100% | 96% | 90% | 86% | 82% | 71% |

In the solver, holding the in-plane tripler at −5 °C instead of 30 °C raises the re-tuned efficiency from 77.4% to
79.0% at 2 kW and from 68.4% to 74.7% at 4 kW, with the heat load the experiments imply and still air. With
thermo-elastic terms the 2 kW gain is 2.5 to 2.7 points. With strong gas cooling at 8 kW it is 78.3% to 80.1%.
Anywhere from +5 to −15 °C does about as well.

Three limits. The doubler remains. It has a zero-slope direction too, at θ = 59.2°, φ = 27.6°, but with 27% of its
usual nonlinear coefficient, and conversion there is not modelled. One optic for both crystals is not helped. In the
parallel layout the cooled tripler needs almost no correction but stays sensitive to angle, so a shared optic adds
little over re-tuning: 74.7% at 4 kW, against 76.6% with the tripler at 30 °C and 81.3% with two optics. And the
zero-slope temperature is an extrapolation of index data referenced to 20 °C. A clamped crystal's lattice rotation
would move it by tens of kelvin in an oven scan.

**7. Crossed crystals let one optic serve both, but stress takes most of the gain.** With a Type-I tripler the two
crystals' sensitive directions can be parallel (a half-wave plate turns the green) or crossed (it turns the infrared).
When they are crossed, one wavefront W(x, y) before the doubler gives the doubler its slope along y and the tripler its
slope along x. If each crystal is also cooled only through the two sides facing its sensitive direction, its error
varies mostly along that direction (97% of its variance in the model) and one optic can correct both approximately.
Efficiency with one optic at 4 kW, the heat load the experiments imply, still air:

| Layout | Heat only | With stress and lattice rotation, Guo's stiffness and dilatometer expansion | The same, Wang's stiffness and X-ray expansion |
|---|---|---|---|
| Parallel, cooled on four sides | 76.6% | 78.4% | 70.5% |
| Crossed, cooled on four sides | 77.8% | 79.0% | 72.2% |
| Crossed, cooled on two sides | 80.7% | 74.3% | 71.1% |
| Two optics, for comparison | 81.1% to 81.3% | 80.8% to 81.2% | 80.1% to 80.8% |

With heat alone, crossed crystals cooled on two sides do with one optic nearly what otherwise takes two. With stress
and lattice rotation switched on, two-sided cooling loses that advantage under either set of elastic data. We have not
separated the two effects. On an ordinary four-sided holder, crossing gained 0.1 to 1.7 points in all six comparisons,
and the smallest of those gains are within the model's numerical accuracy. The exact condition for one optic is
∂p_s/∂x = ∂p_t/∂y, where p_s and p_t are the tilt maps the two crystals need.

A full-wave calculation over the whole aperture, without stress or lattice rotation, gives 76.0%, 77.1% and 79.3% for the three one-optic layouts in the heat-only column. It keeps their order and stays within 1.4 points of the fast model.

**8. A holder that takes no heat through the sides helps today's layout most.** Today's holders grip the crystal's
sides and hold them at a set temperature, which pulls the heat sideways across the beam. If the sides are insulated,
the heat leaves through the two faces, along the beam, and the temperature across a flat-topped beam is nearly even.
The idea is not new. [Phillips et al. (2016)](https://doi.org/10.1364/OE.24.019682) modelled insulating edge supports
with air-cooled faces for 100 J, 10 Hz doubling in LBO, and heat flow along the beam is the principle behind gas-cooled
plates ([Eimerl, 1985](https://www.osti.gov/biblio/5131773)). Here it is applied to both crystals in still air, under
the heat load the experiments imply. Efficiency with re-tuned angles only:

| Layout | Cold | 2 kW, conductive holder | 2 kW, insulated, room air | 2 kW, insulated, chilled air | 4 kW, conductive | 4 kW, insulated, room air | 4 kW, insulated, chilled air |
|---|---|---|---|---|---|---|---|
| Type II, 13 + 12 mm | 61.9% | 35.9% | 52.4% | 54.1% | 19.8% | 37.9% | 39.9% |
| Type I, 10 + 12 mm | 81.0% | 77.8% | 79.9% | 80.8% | 70.5% | 69.8% | 78.9% |

"Room air" keeps the air at 30 °C. The crystals then run at 46 to 67 °C at 2 kW and 62 to 101 °C at 4 kW, and each is
cut for the temperature it reaches. "Chilled air" keeps each crystal at 30 °C instead, which takes dry air at 14 to
−7 °C at 2 kW and down to −43 °C at 4 kW. The Type-I tripler gains nothing in room air at 4 kW, because its
temperature slope grows as it warms (result 6).

The gain survives the thermo-elastic terms, unlike the crossed layout's. With stress and lattice rotation included,
the room-air figures at 2 kW are 52% to 53% for Type II and 79% to 80% for Type I, and the peak tension in the crystals
falls by about half, because they are no longer hot in the middle and held cold at the rim.

The limits are these:

- The slowest thermal time constant is 22 to 29 minutes instead of about 2, so settling takes over an hour.
- A crystal cut for one power is off at another, and the angle or the air temperature has to follow the load.
- If the air film on the faces is 15% stronger at one edge than at the centre, the chilled-air figures at 2 kW fall
  to 49% to 51% for Type II and to 80% for Type I. The real profile of free convection is not modelled, and radiation
  is only included inside the assumed film coefficient of 10 W/m²/K.
- The heat load was itself inferred assuming a conductive holder. If the holders in those experiments conducted
  poorly, the same losses imply more heat, not less.
- With strong gas cooling on the faces, the established remedy, insulating the sides adds 0.3 to 4 points at 4 kW.

## How far to trust it

Nothing in this table is fitted. Inputs are published settings and constants.

| Check | Reference | Model |
|---|---|---|
| Phase-matching temperature, 1064 nm | 148 °C, supplier datasheet | 148.9 °C |
| Doubler bandwidth | 2.61 K, 1.33 mrad measured | 2.38 K, 1.39 mrad |
| Tripler bandwidth | 1.35 K, 1.19 mrad measured | 1.42 K, 1.36 mrad |
| Doubling efficiency, 7.1 J | 75% measured | 75.0% |
| Tripling efficiency, 6.1 J | 56% measured | 62.2% (the model assumes a perfect beam) |
| Effect of the optics | separate full-wave solver, beam centre line | agrees within 0.4 points |
| Type-I tripler at 2 kW | same full-wave solver | 78.6% against 78.8% on that line |
| One optic before crossed crystals, 4 kW | full-wave solver over the whole aperture | 77.1% and 79.3% against 77.8% and 80.7% |
| Type-I and Type-II cut angles, 1064 nm, 150 °C | 36.1° and 49.7°, SNLO as published | 36.1° and 49.7° |
| Type-I tripler temperature range, 1064 nm, room temperature | 10.6 to 32.3 K·cm measured, depending on the mount | 17.3 K·cm |
| The same near 110 °C | 19.2 K·cm measured | 6.1 K·cm (9.0 and 55 with the other data sets) |
| Type-I tripler at 1047 nm, cooled from 60 to 0 °C | 12 to 67 K·cm measured, length not reported | 11 to 63 K·cm for 10 mm |
| Off-plane Type-I tripler, 1064 nm, 14.1 mm | at least 73 K measured | 50 K |
| Stress-induced mismatch in a 3 mm rod | Mann (2003), Fig. 5.7 | same pattern, magnitudes within about 25% |

Two other AI models reviewed version 3.0 independently. One rebuilt the solver from scratch and matched its nominal
figures within one point. It also found a heat-sampling error, which is fixed. A third model was asked to solve the
problem without seeing this approach, and proposed the Type-I tripler. Its own solver gave 79% at 80 kW where this one
gives 80%. Another model reviewed the crossed-crystal work in version 3.3. Its own calculation confirmed the cut, the
sensitivities and the handling of the two frames. It also found that the thermo-elastic rows reverse the two-sided
result, which is reported above, and several errors that are now fixed. A second review corrected a sign in the
off-plane nonlinear tensor, found earlier work on insulated crystal edges, and showed that the two tripler experiments
do not validate the index data.

Efficiencies are converged to about 0.3 points in the time sampling. Differences between options are more reliable
than the last digit.

## Use it

```bash
pip install -e .
lbo-sim angles --wavelength-nm 1030 --temp 30      # cut angles and bandwidths
lbo-sim angles --thermo chen                       # the same with other thermo-optic data
lbo-sim validate                                   # the table above, about a minute
lbo-sim tile --power-kw 80 --uv-absorption 30      # one crystal pair under load
lbo-sim tile --power-kw 80 --tripler type1 --l-shg-mm 10   # the same with a Type-I tripler
lbo-sim prescribe map.csv --crystal doubler        # wavefront that cancels a temperature map
python -m lbo_fusion_jax.study                     # regenerates docs/data/results.json
python -m lbo_fusion_jax.study lengths measured 2 59   # length contest, measured heat load, 2 kW
python -m lbo_fusion_jax.study lengths bulk 80         # length contest, bulk absorption, 80 kW
python -m lbo_fusion_jax.study registration            # cost of optics sitting off-centre
python -m lbo_fusion_jax.study patterns                # beam picture predicted for each heat source
python -m lbo_fusion_jax.study type1                   # Type-I tripler against Type II, about half an hour
python -m lbo_fusion_jax.study turnover                # tripler held where its temperature slope is zero
python -m lbo_fusion_jax.study crossed                 # crossed crystals with one optic
python -m lbo_fusion_jax.study insulated               # holder with insulated sides
```

## Method

1. `phasematch.py`: phase mismatch for any temperature and ray angle, for the doubler and both tripler cuts. `exact.py` checks it with full biaxial optics.
2. `conversion.py`: coupled-wave equations with depletion and absorption, for every ray and time slice.
3. `thermal.py`: steady 3D heat flow with direction-dependent conductivity, and holders or air at other temperatures.
4. `stress.py`: thermoelastic finite elements for a free crystal, with lattice rotation, face slope and stress tuning.
5. `tile.py`: steps 1 to 4 iterated until heat and conversion agree, then the angles and optics are optimised.
6. `prescribe.py`: the wavefront for a given temperature map, as quadratic, cubic or free-form.
7. `wavecheck.py`: a separate split-step solver with diffraction and walk-off, and the optic as a real phase screen.
8. `directions.py`: phase matching, temperature slope and nonlinear coefficient along directions outside the principal planes.

The rule is `tilt = −(∂Δk/∂T ÷ ∂Δk/∂θ) × ΔT`, which is 1.55 mrad/K for the tripler and −0.92 mrad/K for the
doubler at 1030 nm. Turning the doubler by 180° makes the signs agree, so one optic can help both. The wavefront is
that tilt integrated along the crystal's sensitive direction.

## Not included

- Stress tuning in the tripler, and stress from the crystal holder.
- How the holder grips the crystal. A clamped crystal's lattice turns as it expands, which changes what an oven scan measures.
- Air at a temperature other than the tripler holder's, when the two crystals are held at different temperatures.
- The polarisation rotator a Type-I tripler needs, and what a real beam loses to its tighter angular tolerance.
- Intensity-dependent ultraviolet absorption.
- Gas warming along the crystal, and damage limits.
- Real beam aberrations and depolarisation.
- Near-field intensity changes caused by the shaped wavefront between the optics.

## Related work

- Deformable mirrors that match the wavefront to a KDP crystal sagging under gravity, the same principle with a
  different cause: [CN111367070A (2020)](https://patents.google.com/patent/CN111367070A/en).
- Applied stress and one-directional cooling against thermal mismatch, and the stress-tuning measurements used here:
  [Mann, TU Berlin thesis (2003)](https://doi.org/10.14279/depositonce-697).
- Thin gas-cooled plates, the standard design for high average power: [Eimerl (1985)](https://www.osti.gov/biblio/5131773).
- Beam shaping against a *uniform* thermal mismatch: [Shoulga et al., Phys. Rev. A 106, L031502 (2022)](https://doi.org/10.1103/PhysRevA.106.L031502).
- Crystals that cancel each other's thermal drift: [Cui et al., Opt. Express 25, 30479 (2017)](https://doi.org/10.1364/OE.25.030479); [Liu et al., Appl. Opt. 57, 1134 (2018)](https://doi.org/10.1364/AO.57.001134).
- A static plate correcting thermal aberration in a high-repetition laser: [Menapace et al. (2016)](https://www.osti.gov/servlets/purl/1297660).
- Type-I tripling in LBO with a quartz rotator: [Gapontsev et al., Opt. Express 21, 3715 (2013)](https://doi.org/10.1364/OE.21.003715). Its measured temperature range, and a second crystal to widen it: [Zhong et al., Opt. Express 22, 4267 (2014)](https://doi.org/10.1364/OE.22.004267). Type-I stages throughout at 1030 nm: [Schmittner et al., Opt. Continuum 4, 1792 (2025)](https://doi.org/10.1364/OPTCON.560352).
- A Type-I tripler chosen for thermal stability, and cooled to widen its temperature range: [Deki et al., CLEO 2000, paper CTuA16](https://opg.optica.org/abstract.cfm?uri=CLEO-2000-CTuA16). The off-plane direction with zero temperature slope: [Grechin et al., Quantum Electron. 34, 565 (2004)](https://doi.org/10.1070/QE2004v034n06ABEH002774). Lattice rotation in a clamped crystal: [Arapov et al., Laser Phys. Lett. 11, 125402 (2014)](https://doi.org/10.1088/1612-2011/11/12/125402).
- Insulating edge supports with air-cooled faces, modelled for 100 J, 10 Hz doubling in LBO: [Phillips et al., Opt. Express 24, 19682 (2016)](https://doi.org/10.1364/OE.24.019682).
- A coupled heat and conversion model of high-power Type-II tripling in LBO, with a segmented tripler: [Sun et al., J. Opt. Soc. Am. B 43, 2106 (2026)](https://doi.org/10.1364/JOSAB.606288).

The principle of matching the wavefront to the crystal, the Type-I cut, the temperature-insensitive tripler and insulated crystal edges are therefore not new. What this
project adds is their sizing for heat in LBO at kilowatt power, the heat load implied by two experiments, a way to tell heat sources apart from the
beam picture, a stress estimate for large crystals, the zero-slope curve at 1030 nm, a comparison of three index data sets with two experiments, the
crossed layout with its limits, insulated edges applied to both crystals in still air, and open code. Nothing here has been tested in a laboratory. The search covered papers and patents in December 2026 and may have missed work. Please open an issue if you know
of some.

MIT licence.
