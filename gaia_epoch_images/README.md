# Two stars in the Gaia DR4 epoch images of J1932

This directory holds the analysis behind Sections 2.3 and 3.3 and Figure 3 of the paper. It is our own analysis
of public Gaia DR4 epoch data, not a product of the Gaia consortium. The calibrated line-spread function (LSF)
of Gaia is not public, so we build an empirical one for every scan from stars observed in the same scan.

## Data (`downloads/`)

Gaia DR4 provides, for every transit of a source across the focal plane, the samples of the CCD windows read out
around it (`EPOCH_IMAGE`), the along-scan centroids with the scan position angle (`EPOCH_ASTROMETRY`) and the
G magnitude (`EPOCH_PHOTOMETRY`). For a star of G = 13-16 a window is a one-dimensional profile of 18 samples of
58.9 mas along the scan, each summed over 2.1 arcsec across it. We use the windows of the astrometric-field
CCDs AF2 to AF9.

- `target/`: J1932, 83 transits from 2014 September 16 to 2019 November 29.
- `reference_stars/`: 21 single stars of similar brightness within 3.9 arcmin, observed in the same scans.
- `control_pair/` and `control_pair_reference_stars/`: a static pair of similar brightness and separation,
  Gaia DR4 389636619892245248, with 16 reference stars of its own. Holl et al. (2023, A&A 674, A25, Figure 7)
  present it as an example of two stars of similar brightness, about 0.13 arcsec apart, that Gaia partially
  resolves. It lies 98 deg from J1932, which is why it needs its own reference stars.
- `gost/`: predicted transits and scan angles from the Gaia Observation Forecast Tool: `gost_transits.csv` for the
  time span of DR4 and `gost_full_mission.csv` for the whole mission, to 2025 January 15.

## Steps (`scripts/`), as run by `../run_all.sh`

1. `taskA_match.py` joins the epoch photometry with the scan angles and writes `out/taskA_transits.csv`: the G
   magnitude of every transit, its scan angle, its deficit `dG` relative to the scans across the pair, and
   whether DR4 detected two peaks (`multipeak`). `taskA_trend.py` tests the change of the deficit with time at a
   fixed scan angle.
2. `img_fit_target.py` builds, for every transit, a spline LSF from the windows of the reference stars that
   crossed the same field of view within 30 s (63 to 158 windows). It then fits every window of J1932 with one
   LSF and with two LSFs separated by `s` with a flux ratio `q`. Output: `out/imfit_allrow_windows.csv` (one row
   per window) and `out/imfit_allrow_lsf.csv` (one row per transit). The fits with `q` free give 0.49 on the 19
   best resolved transits. On the less well resolved transits `s` and `q` are not determined independently, so
   the separations used below come from a second fit of every window with `q` fixed at 0.5, the measured value
   rounded. Fits with `q` = 0.47 and 0.53 move the closest approach by +0.20 and -0.17 yr and the proper motion
   by -0.23 and +0.24 mas/yr (`derived_quantities.py`), so the rounding changes them by about a third of that.
3. `relmotion.py` takes, for each transit, the mean of the separations measured in its seven or eight CCD
   windows (windows farther than three robust standard deviations, or 3 mas, from the median are left out) with
   the standard error of that mean, adds a 1.5 mas error floor in quadrature, and fits
   an offset of star B from star A that changes linearly with time to the transits with |s| > 40 mas:
   `s = [dE + muE (t - 2017.5)] sin(psi) + [dN + muN (t - 2017.5)] cos(psi)`, where `psi` is the scan
   position angle. It prints the separation and position angle at 2017.5, the relative proper motion and the
   epoch and distance of closest approach. `transit_table.py` writes the separation of every transit, whether it
   is in the fit, and its residual to `out/transit_separations.csv` (the data of the right panel of Figure 3).
4. Tests, run with `../run_all.sh slow`:
   - `img_controls.py` fits single reference stars with two LSFs, and injects synthetic pairs made of two
     reference-star windows (`out/ctl_controls.csv`, `out/ctl_injections.csv`). It also saves the LSF of every
     transit (`out/ctl_lsf_tables.npz`) and the offsets of the reference-star centroids from their published
     positions (`out/ctl_caloffsets.csv`). `controls_report.py` summarizes the two tables.
   - `img_fit_variants.py` repeats the fits with other flux ratios (`out/var_q.csv`), with the LSF built from
     half of the reference stars (`out/var_half.csv`) and from stars on the same CCD row (`out/var_row.csv`).
     `img_fit_strips.py` builds the LSF separately for groups of CCD strips, AF2-5 and AF6-9
     (`out/var_strips_halves.csv`) or four pairs of strips (`out/var_strips_pairs.csv`), and fits each target
     window with the LSF of its own group. `variants_fit.py` fits the motion to each variant.
   - `pair_pipeline.py` applies the same fits to the control pair (`out/control1_windows.csv`), and
     `control_slope.py` measures the change of its separation.
   - `orientation_check.py` fits the published along-scan centroids and recovers the catalog proper motion, which
     fixes the sign convention: the window coordinate increases toward the scan position angle.
   - `inject_run.py` and `inject_analyze.py` (run with `../run_all.sh inject`, about 3 CPU-hours) pass synthetic
     pairs through the whole procedure. On every transit of J1932 the reference stars are divided at random into
     two halves. One half gives the LSF. From the other half a pair is made in every CCD window: the window of
     one star plus the window of another, scaled to 49% of its flux and shifted by a whole number of samples so
     that the separation is the one that a chosen relative motion gives at that epoch and scan angle. The
     windows and the motion are then fitted as for the real target, for pairs that do not move and for pairs
     with the motion measured for B, with 20 random divisions each. `INJECTION_TEST.md` gives the method and the results; the tables are
     `out/inject_trajectories_1932.csv`, `out/inject_transits_1932.csv` and `out/inject_window_errors_1932.csv`.
5. `forecast_full_mission.py` estimates what the same method would give with the transits of the whole mission
   (Gaia DR5): a Fisher forecast for J1932 and for the same pair with a later conjunction, written to
   `out/forecast_full_mission.csv`. It is statistical only and does not include any gain from the calibrated
   line-spread function.
6. `make_fig_gaia_pair.py` draws Figure 3 (`../figures/Gaia_epoch_images.pdf`).

`gimg.py`, `parse_astrom.py`, `img_load_all.py` and `lsf_tools.py` are the readers of the Gaia tables and the
fitting routines used by the scripts above.

## Columns of `out/imfit_allrow_windows.csv`

| Column | Meaning |
|---|---|
| `transit_id`, `year`, `psi` | Gaia transit, its epoch (Julian year) and scan position angle (deg) |
| `fov`, `row`, `af` | field of view, CCD row and CCD strip (2-9) |
| `chi2_1` | chi-square of the fit with one LSF |
| `chi2_q`, `s_q` | chi-square and separation (in samples) of the fit with two LSFs and q = 0.5 |
| `chi2_f`, `s_f`, `q_f` | the same with q free |
| `dw` | sample size in mas; multiply `s_q` by it to get the separation in mas |

For one transit (2016.33) the epoch astrometry gives no scan angle and no sample size, so `psi` and `dw` are
empty; it is used for the flux ratio (with the nominal sample size of 58.933 mas) but not for the motion.

## Result

- Flux ratio B/A = 0.49 (scatter 0.01 between the 19 transits with a separation above 90 mas along the scan).
- At 2017.5 star B lay 126.5 +/- 0.8 mas from star A at position angle 226 +/- 1 deg.
- Relative proper motion 14.7 +/- 0.5 mas/yr toward position angle 46 +/- 4 deg.
- Closest approach in 2026.1 at a signed miss distance of 1 +/- 7 mas; the microlensing event peaked at 2026.26.
  The statistical uncertainty of the date is 0.3 yr. Other ways of building the LSF (per half of the CCD strips,
  from stars on the same CCD row) and fits to half of the CCD strips give dates between 2025.8 and 2026.5, so
  the paper adopts 0.5 yr.
- These observations ended 6.3 yr before the event. On their own they give a probability of 13% that B passes
  within the Einstein radius of A (1.2 mas), and of 1% that it passes as close as it did (0.12 mas).
- Forecast for the full mission (Gaia DR5, 10.5 yr): for J1932 only 17 of the 79 transits predicted after
  2020 January have a separation above 40 mas along the scan, because the pair closes. The date of the
  conjunction would be known 1.7 times better and its distance of closest approach to 4.4 mas instead of 6.0.
  For the same pair with a conjunction in 2031 to 2040 the date improves by a factor of 3 and the distance of
  closest approach goes from 4.3-4.7 to 2.5-2.6 mas, still more than the Einstein radius of 1.2 mas.
- Control pair: change of the separation 0.0 +/- 0.2 mas/yr.
- Synthetic pairs passed through the whole measurement: 20 sets of static pairs at the dates and scan
  directions of J1932 come out with speeds of at most 5.0 mas/yr (median 0.5). Of 20 sets with the motion
  measured for B, 13 give a fit as good as that of J1932 and return the speed, the direction, and the date and
  distance of closest approach with rms errors of 0.5 mas/yr, 5 deg, 0.25 yr and 8 mas. In each of the other 7
  a single transit with a separation of 40-60 mas is fitted wrongly, in 5 of them with the two stars exchanged;
  this raises chi-square to between 139 and 5628, against 27.7 for J1932.

Which star is the lens does not follow from Gaia alone; it follows from the lightcurve, in which the fainter
star is the one that was not magnified.
