# Held-out Gaia trajectory recovery for J1932

20 random realizations per case, seed 1932. All separations below refer to B minus A. Position angles increase east of north. The primary comparison uses the trajectory fitted to the separations actually deposited in the images.

## What the test says about the quoted uncertainties

At the target flux ratio (M), the RMS errors in speed, direction, closest epoch and signed miss are **0.69 mas/yr, 13.25°, 0.59 yr and 24.03 mas**. The quoted scales are 0.5 mas/yr, 4°, 0.3 yr and 7 mas. The static pair exceeds 3 mas/yr in 1/20 realizations.

The absolute-error 68th percentile measures the central error scale. RMS also includes bias and large failures. The fraction within each quoted scale is empirical single-parameter coverage on this field sequence.

| Case | Quantity | Quoted | 68th pct. absolute error | RMS error | Within quoted |
| --- | --- | --- | --- | --- | --- |
| M | speed (mas/yr) | 0.5 | 0.53 | 0.69 | 12/20 |
| M | PA (deg) | 4 | 7.17 | 13.25 | 10/20 |
| M | date (yr) | 0.3 | 0.30 | 0.59 | 13/20 |
| M | miss (mas) | 7 | 11.33 | 24.03 | 11/20 |
| Mq44 | speed (mas/yr) | 0.5 | 0.72 | 0.78 | 10/20 |
| Mq44 | PA (deg) | 4 | 4.88 | 11.06 | 13/20 |
| Mq44 | date (yr) | 0.3 | 0.51 | 0.65 | 6/20 |
| Mq44 | miss (mas) | 7 | 8.67 | 19.88 | 13/20 |
| Mq54 | speed (mas/yr) | 0.5 | 0.71 | 0.63 | 11/20 |
| Mq54 | PA (deg) | 4 | 6.69 | 12.34 | 9/20 |
| Mq54 | date (yr) | 0.3 | 0.35 | 0.44 | 13/20 |
| Mq54 | miss (mas) | 7 | 11.97 | 22.57 | 9/20 |

![Errors in recovered moving trajectories](out/inject_motion_errors_1932.png)

Each line joins the three flux ratios for one split realization. Shading spans the quoted ±1σ scale around zero recovery error in each panel.

The test weakens the quoted precision most clearly for **direction and signed miss**. Their central absolute errors are 1.79 and 1.62 times the quoted uncertainties.

The static controls reached at most 4.95 mas/yr, compared with 14.67 mas/yr in the real fit. At the target q, the central speed and closest-epoch error scales are 0.53 mas/yr and 0.30 yr against the quoted 0.5 mas/yr and 0.3 yr. The mean epoch error is -0.30 yr. The tails and flux-ratio dependence matter for interpreting these as total uncertainties.

In the 13 M trials with reduced χ² ≤ 2, RMS errors are 0.49 mas/yr, 4.73°, 0.25 yr and 8.34 mas. The real target has reduced χ² = 0.75. The conditional result supports using fit quality when interpreting the uncertainty of this particular target. These controls alone cannot establish replacement confidence intervals.

Relative to M at q = 0.49, changing only the injected flux ratio shifts the recovered closest epoch by a median of -0.23 yr at q = 0.44 and +0.13 yr at q = 0.54. With 20 draws, a fraction near 0.68 has a binomial standard error of 0.10, conditional on these field data. Realizations reuse the same scans and stars, which limits inference about other fields and about the exact coverage of the published intervals for J1932.

## Injection and blind recovery

For every target transit we matched field stars with the original same-FoV, 30 s rule and applied the existing clean-window criteria to AF2–AF9. We shuffled source IDs having usable windows, assigned the first half (rounded down) to the template, and held out the rest as donors across all strips of that transit. Both groups had their own five-iteration all-row empirical LSF. On the donor side we refitted each single window with the final donor-only LSF to estimate its centroid, flux and constant background. This yields positions in the pixel coordinates actually shifted, with a common centroid origin that cancels in the difference. No donor pixels enter the recovery template.

Constructing both LSFs for 1,640 transit/realization combinations required 1 additional partition draw (1 template, 0 donor construction failures). A group with fewer than 25 clean windows or a builder ValueError triggers a new random split before synthesis. Failed source lists, builder side and exception are in the split_retry table. Accuracy is conditional on being able to construct both profiles.

At each listed epoch and scan angle we projected the sky offset on (sin ψ, cos ψ) and divided by the target strip’s recorded sample size. For every ordered pair of distinct donors in that strip we tried the nearest integer to the desired shift after subtracting their centroid difference. We took the closest reachable separation, rejecting a discrepancy above 0.2 sample. The injected separation in mas is (secondary centroid + integer shift − primary centroid) × target sample size. The primary kept its original pixels and background. We subtracted the secondary’s fitted background, scaled its signal by q × primary flux / secondary flux, shifted it with zero padding and added it to the primary. The flux ratio refers to component amplitudes before window truncation. Seven real windows from the 2015.304 transit have 12 samples, so we centrally cropped their summed 18-sample donor windows to 12.

Cases share the splits within a realization. M, Mq44 and Mq54 also share donor pairs, integer shifts and injected truth, giving paired comparisons of q = 0.49, 0.44 and 0.54. S uses q = 0.49. At 2017.5 the requested (E,N) offset is (-90.961, -87.840) mas. The moving cases use (+10.63, +10.11) mas/yr, giving 14.670 mas/yr toward 46.436°, closest epoch 2026.119, signed miss +0.963 mas. Only the summed pixel array and the independently built template reach the recovery fitter. The original fit_double_free function fixes q at 0.5, searches the default signed grid (−3.6 to +3.6 in 0.15-sample steps) and refines the best solution with Nelder–Mead.

We applied the relmotion.py estimator independently to the recovered and the injected series. Within a transit we kept strips within max(3 × scaled MAD, 3 mas) of the median, using 1.4826 × MAD for the scaled MAD. The transit estimate is the arithmetic mean, its SEM the sample SD divided by √N (99 mas for a single strip). We added 1.5 mas in quadrature, required year > 2014.75 and absolute transit mean > 40 mas, and fitted the four linear coefficients by weighted least squares. The two pre-cut transits were injected and fitted at window level. Truth has its own clipping, weights and selection. Trajectory differences therefore include changes in which transits are selected. Nonlinear outputs use point estimates. Closest epoch is 2017.5 − (d·μ)/|μ|² and signed miss is (dE μN − dN μE)/|μ|. PA differences are wrapped to [−180°, 180°).

## Replay, achieved trajectories and phases

Rebuilding the LSF from every eligible reference and refitting all 650 real windows in 83 transits gives a maximum absolute difference of 0 across all 17 single, fixed-q, free-q and LSF diagnostic columns. The raw target windows and astrometry independently reproduced the strip list and the other ten CSV fields. The real point fit selects 41 transits and gives χ² = 27.706 for 37 degrees of freedom. The point estimates are (10.6225, 10.1152) mas/yr, 14.6682 mas/yr toward 46.401°, closest epoch 2026.1201, signed miss +0.868 mas. relmotion.py quotes medians from Gaussian sampling around the fitted coefficients, accounting for the small difference from these point estimates.

The table compares achieved and requested projections before fitting any motion. The no-pair column counts strips with fewer than two usable distinct donor stars. All accepted windows passed an independent recomputation of the projection, source membership, recorded centroid separation, and 0.2-sample bound.

| Case | Tried | Accepted | No pair | Beyond 0.2 | Rejected | Mean Δ (mas) | RMS Δ (mas) | Max abs. Δ (mas) | Max abs. Δ (samples) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S | 12840 | 12768 | 15 | 57 | 0.56% | -0.047 | 1.206 | 11.520 | 0.1955 |
| M | 12840 | 12754 | 15 | 71 | 0.67% | -0.012 | 1.297 | 11.693 | 0.1984 |
| Mq44 | 12840 | 12754 | 15 | 71 | 0.67% | -0.012 | 1.297 | 11.693 | 0.1984 |
| Mq54 | 12840 | 12754 | 15 | 71 | 0.67% | -0.012 | 1.297 | 11.693 | 0.1984 |

Motion fitted to the deposited separations gives the following truth distributions (mean ± sample SD [min, max]). The moving cases have identical truth by construction.

| Quantity | S truth | M / Mq truth |
| --- | --- | --- |
| dE (mas) | -91.19 ± 0.22 [-91.56, -90.46] | -90.56 ± 0.27 [-91.29, -90.10] |
| dN (mas) | -87.71 ± 0.13 [-88.09, -87.54] | -88.04 ± 0.14 [-88.26, -87.65] |
| muE (mas/yr) | 0.15 ± 0.10 [-0.13, 0.34] | 10.45 ± 0.20 [10.03, 10.83] |
| muN (mas/yr) | -0.06 ± 0.06 [-0.17, 0.13] | 10.19 ± 0.07 [10.00, 10.31] |
| speed (mas/yr) | 0.19 ± 0.08 [0.04, 0.38] | 14.60 ± 0.12 [14.34, 14.77] |
| PA (deg) | 123.65 ± 46.80 [69.28, 313.79] | 45.71 ± 0.71 [44.39, 47.28] |
| date (yr) | 2304.90 ± 267.75 [1994.24, 3303.36] | 2026.15 ± 0.07 [2026.04, 2026.31] |
| miss (mas) | 101.83 ± 56.10 [-126.20, 125.91] | -0.21 ± 1.35 [-2.95, 2.46] |

As a selection check, refitting the deposited M separations on exactly the recovered strips and transits with the recovery weights changes the truth trajectory by at most 0.18 mas/yr in speed, 1.59° in direction, 0.11 yr in closest epoch and 2.86 mas in miss across realizations. The matched columns in the trajectory CSV give this secondary comparison.

As an independent diagnostic after pair selection, we also measured both single donors with the recovery template. The median, 95th percentile and maximum absolute change in the M pair separation are 0.77, 9.73 and 74.23 mas. This checks the stability of the assigned positions against changing the LSF. Both measurements use the same noisy donor pixels. Extreme disagreements limit the accuracy of the assigned truth for individual windows. Refitting the alternate centroid separations changes the *truth trajectory* by the following amounts.

| M truth, alternate minus donor-only | Mean ± SD [min, max] |
| --- | --- |
| speed (mas/yr) | 0.28 ± 0.68 [-0.52, 2.28] |
| PA (deg) | 0.30 ± 6.30 [-9.92, 15.68] |
| date (yr) | -0.18 ± 0.36 [-1.17, 0.26] |
| miss (mas) | 1.01 ± 10.26 [-14.06, 26.46] |

The donor-only convention gives a reproducible injected baseline, independent of the profile used to recover it. The typical centroid discrepancy is small on the scale of one sample (58.933 mas). The shifts in the table quantify a separate limitation on assigning astrophysical truth at the much finer quoted trajectory precision. An alternate centroid fit includes noise and model error of its own.

Whole-sample shifts preserve both observed donor phases. The closest-pair criterion reproduces the differential phase for the requested projection up to the discrepancy above. Absolute primary phases follow the selected field windows. Relative to the real target’s fitted primary phase on the same strip, the median and 90th percentile wrapped absolute phase differences are 0.240 and 0.453 sample in M. Exact replay of the target’s absolute primary phase or CCD row would require additional constraints on donor choice.

## Recovered minus deposited trajectory

Each cell is the mean ± sample SD [minimum, maximum] over realizations. The first two rows are the offset errors at the reference epoch. All four campaigns include every completed realization, including poor fits.

| Difference | S | M | Mq44 | Mq54 |
| --- | --- | --- | --- | --- |
| dE (mas) | -0.24 ± 2.57 [-6.37, 6.24] | -0.68 ± 5.27 [-15.75, 8.28] | -0.68 ± 3.44 [-10.09, 7.95] | -0.37 ± 4.29 [-12.81, 7.54] |
| dN (mas) | 0.21 ± 1.44 [-2.92, 4.01] | 0.60 ± 3.21 [-5.05, 10.66] | 1.78 ± 2.02 [-3.75, 6.76] | -0.35 ± 2.37 [-5.48, 6.22] |
| muE (mas/yr) | -0.34 ± 1.18 [-4.73, 1.32] | -0.56 ± 3.07 [-9.11, 3.19] | 0.33 ± 2.65 [-9.23, 3.61] | -0.66 ± 2.79 [-8.62, 3.21] |
| muN (mas/yr) | 0.07 ± 0.62 [-0.86, 2.15] | 0.41 ± 1.53 [-2.11, 4.58] | 0.12 ± 1.37 [-2.15, 4.68] | 0.26 ± 1.46 [-2.85, 4.08] |
| speed (mas/yr) | 0.59 ± 1.04 [-0.10, 4.70] | 0.26 ± 0.66 [-0.68, 2.19] | 0.59 ± 0.53 [-0.34, 1.61] | 0.03 ± 0.65 [-0.89, 1.25] |
| PA (deg) | 2.45 ± 127.61 [-179.72, 162.60] | -3.15 ± 13.20 [-40.43, 12.55] | 0.17 ± 11.34 [-40.94, 14.42] | -3.04 ± 12.27 [-38.32, 15.91] |
| date (yr) | -951.69 ± 2776.89 [-12663.60, 391.62] | -0.30 ± 0.52 [-1.83, 0.22] | -0.49 ± 0.44 [-2.01, 0.15] | -0.11 ± 0.44 [-1.41, 0.39] |
| miss (mas) | -107.02 ± 137.33 [-250.52, 225.61] | -7.17 ± 23.53 [-73.24, 19.53] | -0.93 ± 20.37 [-74.59, 20.54] | -6.21 ± 22.26 [-70.18, 23.05] |

For a physically static pair the direction of motion, unique closest epoch and signed miss are undefined. Their S entries above compare the two tiny, finite fitted motions that arise from donor matching and recovery. These formal differences are ill-conditioned. The S velocity components and absolute recovered speed test spurious motion directly.

**Static recovered speed** is 0.78 ± 1.05 [0.01, 4.95] mas/yr. Counts strictly above 3, 5 and 10 mas/yr are 1/20, 0/20, 0/20, respectively. Each realization uses the same observing sequence.

## Transit selection and fit quality

| Quantity | S | M | Mq44 | Mq54 |
| --- | --- | --- | --- | --- |
| Selected (recovery) | 41.45 ± 0.69 [40.00, 43.00] | 38.95 ± 1.05 [37.00, 41.00] | 38.35 ± 1.04 [35.00, 40.00] | 39.05 ± 1.05 [37.00, 41.00] |
| Selected (truth) | 41.95 ± 0.22 [41.00, 42.00] | 39.90 ± 0.31 [39.00, 40.00] | 39.90 ± 0.31 [39.00, 40.00] | 39.90 ± 0.31 [39.00, 40.00] |
| Selected only by recovery | 0.35 ± 0.59 [0.00, 2.00] | 0.55 ± 0.60 [0.00, 2.00] | 0.25 ± 0.55 [0.00, 2.00] | 0.65 ± 0.59 [0.00, 2.00] |
| Selected only by truth | 0.85 ± 0.49 [0.00, 2.00] | 1.50 ± 1.00 [0.00, 4.00] | 1.80 ± 1.11 [0.00, 5.00] | 1.50 ± 0.89 [0.00, 3.00] |
| Recovery χ² | 268.03 ± 655.92 [18.78, 2603.03] | 579.64 ± 1310.42 [14.62, 5627.82] | 248.13 ± 453.71 [13.27, 1699.69] | 238.72 ± 465.61 [16.04, 1497.44] |
| Recovery χ² / dof | 7.22 ± 17.73 [0.51, 70.35] | 17.18 ± 39.57 [0.41, 170.54] | 7.21 ± 13.25 [0.39, 49.99] | 6.96 ± 13.81 [0.47, 45.38] |
| Truth χ² | 1.46 ± 0.70 [0.61, 2.95] | 2.56 ± 2.21 [0.67, 8.53] | 2.56 ± 2.21 [0.67, 8.53] | 2.56 ± 2.21 [0.67, 8.53] |

Degrees of freedom equal the selected count minus four. A sign reversal shared by several strips can survive median clipping and yield a small within-transit SEM. The following counts use recovered-selected transits with a mean separation opposite in sign to the deposited transit mean. The final columns give a diagnostic subset with reduced χ² ≤ 2. This extra cut is used only in this table.

| Case | Opposite-sign selected transits | Draws with ≥1 | Draws with χ²/dof ≤2 | Subset RMS speed (mas/yr) | PA (deg) | Epoch (yr) | Miss (mas) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S | 3/829 | 3/20 | 15/20 | — | — | — | — |
| M | 5/779 | 5/20 | 13/20 | 0.49 | 4.73 | 0.25 | 8.34 |
| Mq44 | 4/767 | 4/20 | 15/20 | 0.79 | 4.34 | 0.48 | 7.23 |
| Mq54 | 5/781 | 4/20 | 15/20 | 0.60 | 5.33 | 0.32 | 9.37 |

The largest single-transit contribution to M χ² is 5085.7 (realization 1, transit 112652543683737326, year 2019.4021). Its deposited transit mean is +57.64 mas. Recovery gives -61.23 mas from 5/8 strips, with a pre-floor SEM of 0.16 mas.

## Window errors, including sign reversals

These distributions use every successfully constructed window, before transit averaging or selection. Δs is fitted minus deposited separation in mas. Separation bins use the absolute deposited value. Epoch bins are integer parts of the Julian years. An opposite sign counts as wrong if the recovered magnitude is at least 10⁻⁶ mas. Fits closer to zero are counted separately because the nominal zero start is floating-point negative. All fits enter the error statistics, including zero and wrong-sign fits. The machine-readable table also contains strict arithmetic opposite-sign counts, extrema, medians and joint separation-by-epoch bins.

| Case | Absolute s (mas) | N | Mean Δs | SD | RMS | 68th pct. abs. Δs | Wrong sign | Zero |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S | <20 | 3185 | -0.80 | 27.26 | 27.27 | 25.23 | 1084 (34.0%) | 910 |
| S | 20–<40 | 3031 | -4.25 | 35.53 | 35.78 | 39.65 | 1113 (36.7%) | 201 |
| S | 40–<70 | 1583 | 4.71 | 27.81 | 28.20 | 5.69 | 88 (5.6%) | 2 |
| S | 70–<100 | 2175 | -2.10 | 24.38 | 24.46 | 3.95 | 41 (1.9%) | 7 |
| S | ≥100 | 2794 | -0.44 | 16.05 | 16.05 | 1.51 | 8 (0.3%) | 0 |
| M | <20 | 3844 | -4.36 | 29.25 | 29.57 | 27.08 | 1363 (35.5%) | 1040 |
| M | 20–<40 | 2694 | 3.81 | 35.81 | 36.01 | 39.41 | 1004 (37.3%) | 241 |
| M | 40–<70 | 3427 | 2.29 | 33.23 | 33.30 | 5.52 | 283 (8.3%) | 5 |
| M | 70–<100 | 693 | -1.86 | 19.95 | 20.03 | 3.60 | 4 (0.6%) | 0 |
| M | ≥100 | 2096 | -0.14 | 23.79 | 23.78 | 1.94 | 18 (0.9%) | 0 |
| Mq44 | <20 | 3844 | -4.37 | 28.97 | 29.30 | 26.67 | 1344 (35.0%) | 1079 |
| Mq44 | 20–<40 | 2694 | 3.88 | 35.76 | 35.96 | 38.53 | 1002 (37.2%) | 261 |
| Mq44 | 40–<70 | 3427 | 1.75 | 32.06 | 32.10 | 6.05 | 264 (7.7%) | 7 |
| Mq44 | 70–<100 | 693 | -2.19 | 19.94 | 20.05 | 4.59 | 4 (0.6%) | 0 |
| Mq44 | ≥100 | 2096 | -0.45 | 22.79 | 22.78 | 2.55 | 15 (0.7%) | 0 |
| Mq54 | <20 | 3844 | -4.27 | 29.11 | 29.42 | 27.37 | 1365 (35.5%) | 1024 |
| Mq54 | 20–<40 | 2694 | 3.68 | 35.67 | 35.86 | 39.90 | 1008 (37.4%) | 228 |
| Mq54 | 40–<70 | 3427 | 2.78 | 34.37 | 34.48 | 5.40 | 300 (8.8%) | 6 |
| Mq54 | 70–<100 | 693 | -1.72 | 20.99 | 21.04 | 3.71 | 4 (0.6%) | 0 |
| Mq54 | ≥100 | 2096 | -0.18 | 22.97 | 22.97 | 1.97 | 17 (0.8%) | 0 |

| Case | Year | N | Mean Δs | SD | RMS | 68th pct. abs. Δs | Wrong sign | Zero |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S | 2014 | 614 | -14.93 | 30.29 | 33.75 | 33.65 | 241 (39.3%) | 130 |
| S | 2015 | 1358 | -0.31 | 22.79 | 22.78 | 16.81 | 284 (20.9%) | 271 |
| S | 2016 | 1436 | 0.23 | 23.57 | 23.56 | 9.92 | 302 (21.0%) | 277 |
| S | 2017 | 1358 | -0.32 | 23.19 | 23.18 | 9.42 | 209 (15.4%) | 125 |
| S | 2018 | 1259 | 5.61 | 26.55 | 27.13 | 6.07 | 136 (10.8%) | 36 |
| S | 2019 | 6743 | -1.66 | 28.96 | 29.00 | 9.81 | 1162 (17.2%) | 281 |
| M | 2014 | 609 | -21.42 | 34.39 | 40.49 | 43.24 | 277 (45.5%) | 92 |
| M | 2015 | 1354 | -0.42 | 27.01 | 27.00 | 20.03 | 316 (23.3%) | 225 |
| M | 2016 | 1436 | 1.33 | 25.27 | 25.30 | 9.61 | 291 (20.3%) | 281 |
| M | 2017 | 1357 | 0.24 | 27.04 | 27.03 | 9.34 | 234 (17.2%) | 115 |
| M | 2018 | 1256 | 5.38 | 30.53 | 30.99 | 9.71 | 161 (12.8%) | 40 |
| M | 2019 | 6742 | 0.65 | 32.25 | 32.26 | 14.33 | 1393 (20.7%) | 533 |
| Mq44 | 2014 | 609 | -21.61 | 34.33 | 40.54 | 43.62 | 277 (45.5%) | 97 |
| Mq44 | 2015 | 1354 | -0.10 | 27.60 | 27.59 | 19.92 | 307 (22.7%) | 235 |
| Mq44 | 2016 | 1436 | 0.87 | 24.27 | 24.28 | 9.66 | 298 (20.8%) | 277 |
| Mq44 | 2017 | 1357 | 0.02 | 26.39 | 26.38 | 9.29 | 223 (16.4%) | 124 |
| Mq44 | 2018 | 1256 | 5.31 | 30.12 | 30.57 | 10.20 | 157 (12.5%) | 41 |
| Mq44 | 2019 | 6742 | 0.38 | 31.49 | 31.49 | 14.66 | 1367 (20.3%) | 573 |
| Mq54 | 2014 | 609 | -20.81 | 34.54 | 40.31 | 43.09 | 270 (44.3%) | 98 |
| Mq54 | 2015 | 1354 | -0.77 | 26.53 | 26.53 | 20.10 | 312 (23.0%) | 224 |
| Mq54 | 2016 | 1436 | 1.43 | 25.52 | 25.55 | 9.57 | 292 (20.3%) | 282 |
| Mq54 | 2017 | 1357 | 0.35 | 25.99 | 25.98 | 9.64 | 241 (17.8%) | 112 |
| Mq54 | 2018 | 1256 | 5.11 | 30.29 | 30.70 | 9.61 | 160 (12.7%) | 36 |
| Mq54 | 2019 | 6742 | 0.92 | 32.89 | 32.90 | 14.36 | 1419 (21.0%) | 506 |

## Sample windows and limits of inference

![Donor components, summed pixels and blind fitted profiles](out/inject_examples_1932.png)

For 4 M windows we independently enumerated all donor pairs and all overlapping integer shifts. The recorded pair attained the global minimum in each case. Indexing the raw donor pixels directly also reproduced both saved component arrays to 10⁻⁹ electron. Shown are first-available-strip examples from M realization 0, chosen nearest to 15 and 120 mas in absolute deposited separation and at the largest absolute error among those strips. The three deposited → recovered separations (mas) are +15.5 → +30.0, -119.6 → -120.1, +59.4 → -77.8. A blended profile can give a close-looking fit with the wrong order of the components.

Each realization conditions on this field’s donors, scan sequence, pixel noise, and the adopted linear relative motion. Template splits use fewer stars than the real all-reference fit. Donors can come from different CCD rows, with different profile shapes, backgrounds, brightnesses and colours. The scaled sum of two observed noise realizations has different variance from a single Gaia observation of a pair with the same total flux. Zero padding truncates the secondary wings, and cropping 18 samples cannot reproduce the acquisition of a native 12-sample window. Any real acceleration lies outside the linear-motion test. Only a near-zero-miss moving trajectory was tested.

## Reproduction and data products

From the root of the repository, the following commands use nine fitting workers and one coordinator. The run used Python 3.14.10, NumPy 2.5.4, and SciPy 1.18.1.

```sh
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$PWD/.mpl" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=${PYTHON:-python3}
"$PY" gaia_epoch_images/scripts/inject_run.py --seed 1932 --realizations 20 --workers 9
"$PY" gaia_epoch_images/scripts/inject_analyze.py --seed 1932 --realizations 20
"$PY" gaia_epoch_images/scripts/relmotion.py gaia_epoch_images/out/imfit_allrow_windows.csv
```

Re-running the first command resumes complete transit/split transactions in gaia_epoch_images/out/inject_seed1932.sqlite. A fresh checkout without this generated database rebuilds all trials. Its window table stores one row for every attempted strip and case, with donor IDs, centroids, shift, backgrounds and flux scaling inputs, requested, deposited and recovered separations, and status. The split, example and replay tables preserve the star partitions, representative component pixels and real-window fits. The companion CSVs inject_trajectories_1932.csv, inject_transits_1932.csv and inject_window_errors_1932.csv contain per-realization trajectories, per-transit estimates and retained strips, and binned window residuals. The seed, realization index and transit ID determine the random stream independently of worker scheduling.
