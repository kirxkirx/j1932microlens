#!/usr/bin/env python3
"""Numbers quoted in the J1932 paper that follow from the outputs of the other scripts.

The other scripts fit the lightcurve, fit two stars to the Gaia epoch images, compare the
Gaia microlensing catalogs and compute the survey exposure.  This script takes their saved
outputs and does the remaining arithmetic: every number in the abstract and in Sections 2.1,
2.3, 3.1, 3.3 and 4.1 to 4.4 that is not printed directly by one of those scripts.

Each line shows the computed value and, in brackets, the value quoted in the paper (the quoted
values are typed into this script; the manuscript is not read).  A line is marked

    DIFFERS       if the computed value does not round to the quoted one,
    APPROXIMATE   if it agrees only within a wider, stated margin, or if the statement in the
                  paper holds only under a condition named in the note.

The approximate items are listed again at the end.  The exit status is 1 if any line differs.
Run from anywhere:

    python derived_quantities.py
"""
import csv
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import BarycentricTrueEcliptic, SkyCoord, get_body_barycentric_posvel
from astropy.time import Time
from astropy.utils import iers
from scipy.stats import chi2 as chi2_distribution

iers.conf.auto_download = False

ROOT = Path(__file__).resolve().parent
GAIA = ROOT / "gaia_epoch_images"
sys.path.insert(0, str(GAIA / "scripts"))
from gimg import load_image  # noqa: E402  (reader of the Gaia DR4 EPOCH_IMAGE table)
from parse_astrom import load as load_astrometry  # noqa: E402  (reader of the EPOCH_ASTROMETRY table)

SOURCE_ID = "6771631226280730240"
TARGET = SkyCoord(293.18203794792 * u.deg, -22.65921630953 * u.deg)   # Gaia DR3 position used throughout
KAPPA = 8.144            # mas per solar mass
T0_GAIA = 2017.5         # reference epoch of the relative-motion fit
PIXEL_AL_MAS = 58.933    # along-scan sample size of the windows (from the image table)
PIXEL_AC_MAS = 176.8     # across-scan pixel size (Gaia documentation); 12 pixels are summed in a 1D window

failures = []
approximate = []
checked = 0


def show(label, value, quoted=None, tol=None, fmt=".2f", unit="", note="", approx=None):
    """Print one quantity and compare it with the value quoted in the paper, if one is given.
    tol is half of the last quoted digit; approx, if given, is a wider margin that is reported."""
    global checked
    text = f"  {label}: {value:{fmt}}{(' ' + unit) if unit else ''}"
    if quoted is not None:
        checked += 1
        text += f"   [paper: {quoted:g}{(' ' + unit) if unit else ''}]"
        if abs(value - quoted) <= tol * (1 + 1e-9):
            pass
        elif approx is not None and abs(value - quoted) <= approx:
            text += "   APPROXIMATE"
            approximate.append(f"{label.strip()}: {value:{fmt}} against {quoted:g} in the paper")
        else:
            text += "   DIFFERS"
            failures.append(label.strip())
    if note:
        text += f"   ({note})"
    print(text)


def remark(text):
    """Record a statement of the paper that holds only approximately or under a stated condition."""
    approximate.append(text)


def read_csv(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def magnification(u0):
    return (u0 * u0 + 2) / (abs(u0) * math.sqrt(u0 * u0 + 4))


def decimal_year(jd):
    return 2000.0 + (jd - 2451545.0) / 365.25


def calendar_date(year):
    return Time(2451545.0 + (year - 2000.0) * 365.25, format="jd").strftime("%Y-%m-%d")


# ------------------------------------------------------------------------------------------------
print("1. Lightcurve fit (Section 3.1; model/fit_results.json, blending_diagnostics.json, parallax_diagnostics.json)")
fit_file = json.loads((ROOT / "model/fit_results.json").read_text())
fit = fit_file["fit"]
p16, p50, p84 = fit_file["bootstrap"]["percentiles_16_50_84_columns_t0_HJD_TDB_u0_tE_days"]
t_E, u_0 = fit["tE_days"], fit["u0"]
A_max = magnification(u_0)
show("t_E", t_E, 29.8, 0.05, ".2f", "d")
show("   upper error (84th percentile of the night bootstrap minus best fit)", p84[2] - t_E, 2.5, 0.05)
show("   lower error (best fit minus 16th percentile)", t_E - p16[2], 0.8, 0.05)
show("peak magnification", A_max, 10.2, 0.05)
show("   upper error", magnification(p16[1]) - A_max, 1.4, 0.05)
show("   lower error", A_max - magnification(p84[1]), 0.4, 0.05)
show("chi-square", fit["chi2"], 1378.1, 0.05, ".1f")
show("degrees of freedom", fit["dof_nominal"], 1181, 0, "d")
per_band = {}
for item in fit["datasets"].values():
    per_band[item["band"]] = per_band.get(item["band"], 0) + item["n"]
for band, quoted in (("ASAS-SN g", 764), ("ATLAS o", 327), ("ATLAS c", 111), ("NMW", 16)):
    show(f"measurements in the fit, {band}", per_band[band], quoted, 0, "d")
t_event = decimal_year(fit["t0_HJD_TDB"])
show("epoch of the peak", t_event, 2026.26, 0.005, ".3f", "yr")

blending = json.loads((ROOT / "model/blending_diagnostics.json").read_text())
atlas = blending["ATLAS"]["measurements"]
fs_o, fs_c = atlas["o_source_fraction"]["best_fit"], atlas["c_source_fraction"]["best_fit"]
show("share of the magnified star in the pre-event light, ATLAS o", 100 * fs_o, 64, 0.5, ".2f", "%", approx=0.6,
     note="the paper quotes 64% for both bands")
show("share of the magnified star in the pre-event light, ATLAS c", 100 * fs_c, 64, 0.5, ".2f", "%")
factor_o = 1 + fs_o * (A_max - 1)
factor_c = 1 + fs_c * (A_max - 1)
show("rise of the total orange flux, factor", factor_o, 6.8, 0.05)
show("o before the event", atlas["o_total_AB"]["best_fit"], 15.35, 0.005, ".3f", "mag")
show("o at the peak", atlas["o_total_AB"]["best_fit"] - 2.5 * math.log10(factor_o), 13.26, 0.005, ".3f", "mag")
rise = 2.5 * math.log10(0.5 * (factor_o + factor_c))
show("rise of the combined light (mean of c and o)", rise, 2.1, 0.05, ".3f", "mag",
     f"o {2.5 * math.log10(factor_o):.3f}, c {2.5 * math.log10(factor_c):.3f}")
show("source colour c-o", atlas["source_c_minus_o"]["best_fit"], 0.40, 0.005, ".3f", "mag")
show("blend colour c-o", atlas["blend_c_minus_o"]["best_fit"], 0.42, 0.005, ".3f", "mag")
no_blend = blending["fit_tests"]["zero_atlas"]
show("increase of chi-square without ATLAS blend flux", no_blend["delta_chi2_from_reference"], 258, 0.5, ".1f")
show("t_E without ATLAS blend flux", no_blend["tE_days"], 22.8, 0.05, ".2f", "d")

parallax = json.loads((ROOT / "model/parallax_diagnostics.json").read_text())
branches = parallax["a_parallax"]["best_by_u0_sign"]
profile = parallax["a_parallax"]["profiles"]["pi_E_par"]["delta_chi2_1"]
pi_par = 0.5 * (branches["1"]["pi_E_par"] + branches["-1"]["pi_E_par"])
pi_par_err = 0.5 * (profile["upper"] - profile["lower"])
pa_parallax = parallax["direction"]["position_angle_deg_N_through_E"]
show("improvement of chi-square with parallax", branches["1"]["delta_chi2_vs_PSPL"], 14.4, 0.05, ".1f")
show("pi_E,parallel (mean of the two signs of u_0)", pi_par, 0.20, 0.005, ".3f")
show("   half-width of the interval with delta chi-square < 1", pi_par_err, 0.06, 0.005, ".3f")
show("position angle of the constrained direction", pa_parallax, 81, 0.5, ".1f", "deg")

nights = {math.floor(float(r["mjd_utc"])) for r in read_csv(ROOT / "model/fitted_photometry.csv")}
show("nights with measurements in the fit, resampled in the bootstrap", len(nights), 157, 0, "d")
show("resampled data sets", fit_file["bootstrap"]["successful"], 300, 0, "d")
# The 1% error floor of the ATLAS fluxes: their quoted errors near the peak, and how much the crossing
# time changes with no floor and with a 3% floor (model/sensitivity_checks.json, check_model_sensitivity.py).
_fitted = read_csv(ROOT / "model/fitted_photometry.csv")
_near_peak = [float(r["quoted_error"]) / float(r["flux"]) for r in _fitted
              if r["dataset"].startswith("ATLAS") and abs(float(r["mjd_utc"]) - fit["t0_MJD_UTC"]) < 5]
show("quoted errors of the ATLAS fluxes within 5 d of the peak (median)", 100 * float(np.median(_near_peak)), 0.3, 0.05,
     ".2f", "%", note=f"{len(_near_peak)} measurements")
_choices = json.loads((ROOT / "model/sensitivity_checks.json").read_text())["reduction_choices"]
_shift = [_choices[name]["tE_days"] - fit["tE_days"] for name in ("ATLAS_floor_0", "ATLAS_floor_3percent")]
print(f"  change of t_E with no ATLAS error floor and with a 3% floor: {_shift[0]:+.2f} and {_shift[1]:+.2f} d"
      "   [paper: less than 0.5 d]")
if max(abs(x) for x in _shift) >= 0.5:
    failures.append("change of t_E with the ATLAS error floor")
# The five ZTF r-band alert magnitudes are drawn in Figure 1 and are not fitted (fit_microlensing.py).
ztf = json.loads((ROOT / "model/model_plot_metadata.json").read_text())["ZTF_check"]
ztf_residuals = sorted(abs(x) for x in ztf["observed_minus_predicted_mag"])
show("ZTF alert magnitudes compared with the model", len(ztf_residuals), 5, 0, "d",
     note=f"share of the magnified star assumed in r: {100 * ztf['assumed_source_fraction']:.0f}%, baseline r = {ztf['baseline_r_mag']:.3f}")
print("     observed minus predicted: " + ", ".join(f"{x:+.3f}" for x in ztf["observed_minus_predicted_mag"])
      + " mag   [paper: four within 0.02 mag and the fifth within 0.07 mag]")
if ztf["assumed_source_fraction"] != 0.64 or ztf_residuals[3] > 0.02 or ztf_residuals[4] > 0.07:
    failures.append("ZTF alert magnitudes")

# ------------------------------------------------------------------------------------------------
print("\n2. Gaia observations before the event (Section 2.3)")
images = load_image(str(GAIA / "downloads/target/EPOCH_IMAGE.csv"))
windows = read_csv(GAIA / "out/imfit_allrow_windows.csv")
photometry = read_csv(GAIA / "out/taskA_transits.csv")
years = sorted({float(r["year"]) for r in windows if r["year"] not in ("", "nan")})
show("transits with epoch images", len(images), 83, 0, "d")
print(f"  first and last transit: {calendar_date(years[0])} and {calendar_date(years[-1])}   [paper: 2014 September 16 and 2019 November 29]")
if (calendar_date(years[0]), calendar_date(years[-1])) != ("2014-09-16", "2019-11-29"):
    failures.append("dates of the first and last transit")
show("transits with a G magnitude", len(photometry), 82, 0, "d")
lengths = [len(d["wins"][1]) for d in images if d["wins"] and d["wins"][1] is not None]
show("samples in a window (most frequent length)", max(set(lengths), key=lengths.count), 18, 0, "d",
     note=f"{lengths.count(18)} of {len(lengths)} transits")
sample_sizes = [float(r["dw"]) for r in windows if r["dw"] not in ("", "nan")]
show("sample size along the scan (median of the image table)", float(np.median(sample_sizes)), 58.9, 0.05, ".2f", "mas")
show("extent of a sample across the scan (12 pixels of 176.8 mas, from the Gaia documentation)", 12 * PIXEL_AC_MAS / 1000,
     2.1, 0.05, ".2f", "arcsec")
per_transit = {}
for r in windows:
    per_transit[r["transit_id"]] = per_transit.get(r["transit_id"], 0) + 1
counts = list(per_transit.values())
show("CCD windows fitted per transit (most frequent number)", max(set(counts), key=counts.count), 8, 0, "d",
     note=f"8 on {counts.count(8)} transits, 7 on {counts.count(7)}")
if set(counts) != {7, 8}:
    failures.append("windows per transit are not seven or eight")
# The windows of one transit: the time from the first to the last of them, and the scan direction.
# In the per-CCD arrays element 0 is the sky mapper and element 1 is AF1, whose window is shorter;
# the windows described in the paper and fitted here are those of AF2 to AF9.
astrometry = {a["transit_id"]: a for a in load_astrometry(str(GAIA / "downloads/target/EPOCH_ASTROMETRY.csv"))}
spans, angle_ranges = [], []
for image in images:
    strips = [c for c in range(2, 10) if c < len(image["ns_al"]) and image["ns_al"][c] > 0]
    times = astrometry[image["transit_id"]]["t_ns"]
    spans.append((times[strips[-1]] - times[strips[0]]) / 1e9)
    angles = [image["psi"][c] for c in strips if np.isfinite(image["psi"][c])]
    if angles:
        angle_ranges.append(max(angles) - min(angles))
show("time from the first to the last window of a transit (longest)", max(spans), 34, 0.5, ".1f", "s",
     note=f"{min(spans):.1f} s on the transits with seven windows in DR4")
print(f"  largest change of the scan direction within a transit: {max(angle_ranges):.4f} deg"
      "   [paper: the same scan direction]")
if max(angle_ranges) > 0.01:
    failures.append("scan direction changes within a transit")
ecliptic = TARGET.transform_to(BarycentricTrueEcliptic())
show("ecliptic latitude", ecliptic.lat.deg, -1, 0.5, ".2f", "deg")
psi = np.array([float(r["psi"]) for r in photometry]) % 180
dG = np.array([float(r["dG"]) for r in photometry])
multipeak = np.array([r["multipeak"].lower() == "true" for r in photometry])
year_phot = np.array([float(r["year"]) for r in photometry])
along = psi < 90
show("transits scanned along position angles 15-36 deg", int(along.sum()), 18, 0, "d",
     note=f"{psi[along].min():.1f} to {psi[along].max():.1f} deg")
show("transits scanned along position angles 126-175 deg", int((~along).sum()), 64, 0, "d",
     note=f"{psi[~along].min():.1f} to {psi[~along].max():.1f} deg")
# Near the ecliptic the scanning law admits only scans inclined by more than 45 deg to the ecliptic.
ecliptic_pole = SkyCoord(0 * u.deg, 90 * u.deg, frame=BarycentricTrueEcliptic()).icrs
pa_ecliptic = (TARGET.position_angle(ecliptic_pole).deg + 90) % 180        # direction of the ecliptic at J1932
inclination = np.abs((psi - pa_ecliptic + 90) % 180 - 90)
show("smallest angle between a scan of J1932 and the ecliptic", float(inclination.min()), 45, 0.5, ".1f", "deg",
     note=f"the ecliptic runs along position angle {pa_ecliptic:.0f} deg; excluded scan directions "
          f"{(pa_ecliptic - 45) % 180:.0f}-{(pa_ecliptic + 45) % 180:.0f} deg")

field = {r["source_id"]: float(r["phot_g_mean_mag"])
         for r in read_csv(ROOT / "blending_inputs/dr4_field_esa_7goav1e2/result.csv")}
reference = []
for path in sorted((GAIA / "downloads/reference_stars").glob("EPOCH_ASTROMETRY_*.csv")):
    with open(path, newline="") as stream:
        first = next(csv.DictReader(stream))
    star = SkyCoord(float(first["ra0"]) * u.deg, float(first["dec0"]) * u.deg)
    reference.append((first["source_id"], field[first["source_id"]], TARGET.separation(star).arcmin))
show("reference stars", len(reference), 21, 0, "d")
show("   brightest G", min(r[1] for r in reference), 14.1, 0.05, ".2f", "mag")
show("   faintest G", max(r[1] for r in reference), 15.9, 0.05, ".2f", "mag")
show("   largest distance from J1932", max(r[2] for r in reference), 3.9, 0.05, ".3f", "arcmin", approx=0.06,
     note="paper: within 3.9 arcmin")
with open(GAIA / "downloads/control_pair/EPOCH_ASTROMETRY_389636619892245248.csv", newline="") as stream:
    first = next(csv.DictReader(stream))
control_position = SkyCoord(float(first["ra0"]) * u.deg, float(first["dec0"]) * u.deg)
show("distance of the control pair from J1932", TARGET.separation(control_position).deg, 98, 0.5, ".1f", "deg")
show("reference stars of the control pair", len(list((GAIA / "downloads/control_pair_reference_stars").glob("EPOCH_IMAGE_*.csv"))),
     16, 0, "d")
control_catalog = read_csv(GAIA / "downloads/control_pair/gaia_source_389636619892245248.csv")[0]
show("Gaia DR4 G of the control pair", float(control_catalog["phot_g_mean_mag"]), 15.26, 0.005, ".3f", "mag")
catalog = read_csv(ROOT / "gaia_microlensing_catalogs/tap/j_dr4_gs.csv")[0]
G_TOTAL = float(catalog["phot_g_mean_mag"])
show("Gaia DR4 G of the unresolved source", G_TOTAL, 15.49, 0.005, ".3f", "mag")
show("renormalized unit weight error of the DR4 solution", float(catalog["ruwe"]), 7.1, 0.05, ".2f")
print(f"  DR4 variability flag: {catalog['phot_variable_flag']}   [paper: flagged as variable]")
if catalog["phot_variable_flag"] != "VARIABLE":
    failures.append("variability flag")

# ------------------------------------------------------------------------------------------------
print("\n3. Two stars in the Gaia epoch images (Section 3.3)")
show("scatter of G on the 64 scans along 126-175 deg", dG[~along].std(), 0.015, 0.0005, ".4f", "mag")
single = along & ~multipeak
show("smallest deficit on the other scans with one detection", dG[single].min(), 0.07, 0.005, ".3f", "mag",
     note=f"{single.sum()} scans")
show("largest deficit on the other scans with one detection", dG[single].max(), 0.29, 0.005, ".3f", "mag")
for value, quoted in zip(sorted(dG[multipeak]), (0.44, 0.44, 1.19)):
    show("deficit on a scan with two detected peaks", value, quoted, 0.006, ".3f", "mag",
         note=f"{100 * 10 ** (-0.4 * value):.0f}% of the light")
same_direction = single & (psi >= 31) & (psi <= 37)
order = np.argsort(year_phot[same_direction])
print("  deficits at a nearly fixed scan direction (31-37 deg): "
      + ", ".join(f"{d:.2f} in {y:.1f}" for y, d in zip(year_phot[same_direction][order], dG[same_direction][order]))
      + "   [paper: from 0.29 mag in 2016 to 0.07 mag in 2019]")


def transit_means(rows, column, need_epoch=True, with_ids=False):
    """Per transit: epoch, scan angle, mean along-scan separation (mas), its standard error, and the
    median flux ratio of the fits with q free.  For one transit the epoch astrometry gives no scan angle
    and no sample size; it is dropped unless need_epoch is False."""
    grouped = {}
    for r in rows:
        grouped.setdefault(r["transit_id"], []).append(r)
    out, ids = [], []
    for transit_id, group in grouped.items():
        try:
            year, angle = float(group[0]["year"]), float(group[0]["psi"])
        except ValueError:
            year = angle = float("nan")
        if need_epoch and (not (np.isfinite(year) and np.isfinite(angle)) or year <= 2014.75):
            continue
        # separations are stored in samples; one transit has no sample size in the table (see above)
        s = np.array([float(r[column]) * (float(r["dw"]) if r["dw"] not in ("", "nan") else PIXEL_AL_MAS) for r in group])
        median = np.median(s)
        good = np.abs(s - median) <= max(3 * 1.4826 * np.median(np.abs(s - median)), 3.0)
        if good.sum() > 1:
            q_free = np.median([float(r["q_f"]) for r in group]) if "q_f" in group[0] else np.nan
            out.append((year, angle, s[good].mean(), s[good].std(ddof=1) / np.sqrt(good.sum()), q_free))
            ids.append(transit_id)
    return (*np.array(out).T, ids) if with_ids else np.array(out).T


def motion_fit(t, angle, s, sem, s_min, floor=1.5):
    """Offset of B from A, linear in time, fitted to the along-scan separations at all scan angles:
    s = [dE + muE (t - T0)] sin(psi) + [dN + muN (t - T0)] cos(psi)."""
    rad = np.radians(angle)
    use = np.abs(s) > s_min
    err = np.hypot(sem, floor)[use]
    design = np.column_stack([np.sin(rad), np.cos(rad), (t - T0_GAIA) * np.sin(rad), (t - T0_GAIA) * np.cos(rad)])[use]
    weighted = design / err[:, None]
    covariance = np.linalg.inv(weighted.T @ weighted)
    best = covariance @ weighted.T @ (s[use] / err)
    chi2 = float(np.sum(((s[use] - design @ best) / err) ** 2))
    return best, covariance, chi2, int(use.sum())


def motion_summary(best, covariance, chi2, n, seed=5, draws=200000):
    scale = max(chi2 / (n - 4), 1.0)
    sample = np.random.default_rng(seed).multivariate_normal(best, covariance * scale, draws)
    dE, dN, muE, muN = sample.T
    mu = np.hypot(muE, muN)
    quantity = {
        "rho": np.hypot(dE, dN),
        "pa": np.degrees(np.arctan2(dE, dN)) % 360,
        "mu": mu,
        "pa_mu": np.degrees(np.arctan2(muE, muN)) % 360,
        "t_ca": T0_GAIA - (dE * muE + dN * muN) / mu ** 2,
        "b": (dE * muN - dN * muE) / mu,
    }
    summary = {k: (np.median(v), 0.5 * (np.percentile(v, 84) - np.percentile(v, 16))) for k, v in quantity.items()}
    speed2 = best[2] ** 2 + best[3] ** 2            # the best fit itself, used to compare variants
    summary["best"] = {"mu": math.sqrt(speed2), "t_ca": T0_GAIA - (best[0] * best[2] + best[1] * best[3]) / speed2}
    return summary


_, _, s_all, _, q_free = transit_means(windows, "s_q", need_epoch=False)
resolved = np.abs(s_all) > 90
q = float(np.mean(q_free[resolved]))
show("transits with an along-scan separation above 90 mas", int(resolved.sum()), 19, 0, "d",
     note=f"the next largest separation is {np.sort(np.abs(s_all))[-int(resolved.sum()) - 1]:.0f} mas")
show("flux ratio q = B/A on these transits (two LSFs, q free)", q, 0.49, 0.005, ".3f")
show("   scatter between transits", float(np.std(q_free[resolved], ddof=1)), 0.01, 0.005, ".3f")
t, angle, s, sem, _, transit_ids = transit_means(windows, "s_q", with_ids=True)
show("share of star A in the Gaia G flux", 100 / (1 + q), 67, 0.5, ".1f", "%")
show("share of star B in the Gaia G flux", 100 * q / (1 + q), 33, 0.5, ".1f", "%")
G_A = G_TOTAL + 2.5 * math.log10(1 + q)
G_B = G_TOTAL + 2.5 * math.log10((1 + q) / q)
show("G of star A", G_A, 15.92, 0.005, ".3f", "mag")
show("G of star B", G_B, 16.69, 0.005, ".3f", "mag", approx=0.02, note="a change of q by 0.01 changes this by 0.02 mag")

best, covariance, chi2, n_fit = motion_fit(t, angle, s, sem, 40.0)
motion = motion_summary(best, covariance, chi2, n_fit)
show("transits in the motion fit (separation above 40 mas)", n_fit, 41, 0, "d")
show("chi-square of the motion fit", chi2, 27.7, 0.05, ".1f", note=f"{n_fit - 4} degrees of freedom")
show("separation of B from A at 2017.5", motion["rho"][0], 126.5, 0.05, ".2f", "mas")
show("   uncertainty", motion["rho"][1], 0.8, 0.05, ".2f", "mas")
show("position angle of B from A at 2017.5", motion["pa"][0], 226, 0.5, ".1f", "deg")
show("   uncertainty", motion["pa"][1], 1, 0.5, ".1f", "deg")
show("relative proper motion", motion["mu"][0], 14.7, 0.05, ".2f", "mas/yr")
show("   uncertainty", motion["mu"][1], 0.5, 0.05, ".2f", "mas/yr")
show("direction of the relative proper motion", motion["pa_mu"][0], 46, 0.5, ".1f", "deg")
show("   uncertainty", motion["pa_mu"][1], 4, 0.5, ".1f", "deg")
for epoch, quoted in ((2015.3042, 159), (2019.7879, 93)):
    east, north = best[0] + best[2] * (epoch - T0_GAIA), best[1] + best[3] * (epoch - T0_GAIA)
    show(f"fitted separation at {epoch:.2f}", math.hypot(east, north), quoted, 0.5, ".1f", "mas")
show("extrapolated closest approach", motion["t_ca"][0], 2026.1, 0.05, ".2f", "yr")
show("   statistical uncertainty", motion["t_ca"][1], 0.3, 0.05, ".2f", "yr")
show("signed miss distance of B from A at closest approach", motion["b"][0], 1, 0.5, ".1f", "mas")
show("   uncertainty", motion["b"][1], 7, 0.5, ".1f", "mas")
_draw = np.random.default_rng(5).multivariate_normal(best, covariance * max(chi2 / (n_fit - 4), 1.0), 200000)
_at_peak = np.hypot(_draw[:, 0] + _draw[:, 2] * (t_event - T0_GAIA), _draw[:, 1] + _draw[:, 3] * (t_event - T0_GAIA))
print("     predicted distance of B from A at the peak of the event: median %.1f mas (16th-84th percentile %.1f-%.1f mas);"
      % (np.median(_at_peak), np.percentile(_at_peak, 16), np.percentile(_at_peak, 84)))
print("     the lightcurve requires %.2f mas" % (u_0 * motion["mu"][0] * t_E / 365.25))
MU, MU_ERR, PA_MU = motion["mu"][0], motion["mu"][1], motion["pa_mu"][0]

print("  Tests:")
injections = read_csv(GAIA / "out/ctl_injections.csv")
true = np.abs([float(r["s_true"]) for r in injections])
error = np.abs([float(r["s_fit"]) for r in injections]) - true
for low, high in ((90, 110), (110, 200), (90, 200)):
    inside = (true >= low) & (true < high)
    bias = float(np.median(error[inside]))
    scatter = float(1.4826 * np.median(np.abs(error[inside] - bias)))
    print(f"    synthetic pairs at {low}-{high} mas ({inside.sum()}): median error {bias:+.2f} mas, robust scatter {scatter:.2f} mas")
    if abs(bias) >= 0.2 or (low, high) == (90, 200) and not 0.5 <= scatter < 1.5:
        failures.append("injection test")
print("    [paper: bias below 0.2 mas and scatter of 1 mas at 90-200 mas; the scatter is the robust one, 1.48 MAD,")
print("     of the recovered minus the injected separation; a few fits per thousand fail by much more]")

control = read_csv(GAIA / "out/control1_windows.csv")
ct, cangle, cs, csem, _ = transit_means(control, "s_f")
cbest, ccov, _, cn = motion_fit(ct, cangle, cs, csem, 70.0)
draw = np.random.default_rng(1).multivariate_normal(cbest, ccov, 100000)
crho = np.hypot(draw[:, 0], draw[:, 1])
cslope = (draw[:, 0] * draw[:, 2] + draw[:, 1] * draw[:, 3]) / crho
show("    control pair, separation", float(np.median(crho)), 137, 0.5, ".1f", "mas", note=f"{cn} transits")
show("    control pair, change of the separation", float(np.median(cslope)), 0.0, 0.05, ".2f", "mas/yr")
show("       uncertainty", float(cslope.std()), 0.2, 0.05, ".2f", "mas/yr")
# Section 2.3: the separation of the control pair lies within the interval covered by the two stars of J1932.
control_separation = float(np.median(crho))
_epochs = np.linspace(2015.3042, 2019.7879, 4485)
_rho = np.hypot(best[0] + best[2] * (_epochs - T0_GAIA), best[1] + best[3] * (_epochs - T0_GAIA))
print(f"    control pair, {control_separation:.1f} mas, against {_rho[0]:.1f} to {_rho[-1]:.1f} mas for J1932, "
      f"which had this separation in {_epochs[np.argmin(np.abs(_rho - control_separation))]:.1f}"
      "   [paper: within the interval covered by J1932 in 2015-2019]")
if not _rho.min() < control_separation < _rho.max():
    failures.append("separation of the control pair is outside the interval covered by J1932")

adopted = {transit_ids[i] for i in range(len(transit_ids)) if abs(s[i]) > 40}       # the 41 transits of the fit


def variant(rows, same_transits=False):
    """Motion fit of a variant table; with same_transits, on the transits of the adopted fit only."""
    vt, vangle, vs, vsem, _, vids = transit_means(rows, "s_q", with_ids=True)
    if same_transits:
        keep = np.array([i in adopted for i in vids])
        return motion_summary(*motion_fit(vt[keep], vangle[keep], vs[keep], vsem[keep], 0.0))
    return motion_summary(*motion_fit(vt, vangle, vs, vsem, 40.0))


def table(name, variant_name, q_value=0.5):
    return [r for r in read_csv(GAIA / "out" / name) if r["variant"] == variant_name and abs(float(r["q"]) - q_value) < 1e-6]


axis = np.radians(motion["pa"][0])
near = np.abs(np.cos(np.radians(angle) - axis)) > 0.85
small = [("q = 0.47", variant(table("var_q.csv", "all", 0.47))),
         ("q = 0.53", variant(table("var_q.csv", "all", 0.53))),
         ("LSF from one half of the reference stars", variant(table("var_half.csv", "h1"))),
         ("LSF from the other half", variant(table("var_half.csv", "h2"))),
         (f"only the {int((near & (np.abs(s) > 40)).sum())} scans along 15-36 deg",
          motion_summary(*motion_fit(t[near], angle[near], s[near], sem[near], 40.0)))]
halves_lsf = variant(table("var_strips_halves.csv", "halves"))
row_lsf = variant(table("var_row.csv", "row"))
pairs_lsf = variant(table("var_strips_pairs.csv", "pairs"))
subsets = [("strips AF2-AF5 alone, one LSF for all strips", variant([r for r in windows if int(r["af"]) <= 5], True)),
           ("strips AF6-AF9 alone, one LSF for all strips", variant([r for r in windows if int(r["af"]) >= 6], True)),
           ("strips AF2-AF5 alone, LSF of that half", variant([r for r in table("var_strips_halves.csv", "halves") if int(r["af"]) <= 5], True)),
           ("strips AF6-AF9 alone, LSF of that half", variant([r for r in table("var_strips_halves.csv", "halves") if int(r["af"]) >= 6], True))]


def line(name, result):
    print(f"    {name}: closest approach {result['best']['t_ca']:.2f} ({result['best']['t_ca'] - motion['best']['t_ca']:+.2f} yr), "
          f"proper motion {result['best']['mu']:.2f} ({result['best']['mu'] - motion['best']['mu']:+.2f} mas/yr)")


print(f"    best fit of the adopted solution: closest approach {motion['best']['t_ca']:.2f}, proper motion {motion['best']['mu']:.2f} mas/yr")
for name, result in small:
    line(name, result)
    if (abs(result["best"]["t_ca"] - motion["best"]["t_ca"]) > motion["t_ca"][1]
            or abs(result["best"]["mu"] - motion["best"]["mu"]) > motion["mu"][1]):
        failures.append("variant " + name)
print(f"    [paper: these change the result by less than the uncertainties, {motion['t_ca'][1]:.2f} yr and {motion['mu'][1]:.2f} mas/yr]")
show("    closest approach with an LSF for each half of the CCD strips", halves_lsf["best"]["t_ca"], 2026.2, 0.05, ".2f", "yr",
     note=f"proper motion {halves_lsf['best']['mu']:.2f} mas/yr")
show("    closest approach with the LSF from stars on the same CCD row", row_lsf["best"]["t_ca"], 2025.9, 0.05, ".2f", "yr",
     note=f"proper motion {row_lsf['best']['mu']:.2f} mas/yr")
line("LSF for each of four pairs of CCD strips (not in the paper)", pairs_lsf)
for name, result in subsets:
    line(name, result)
dates = [result["best"]["t_ca"] for _, result in subsets]
show("    earliest closest approach from one half of the strips", min(dates), 2025.8, 0.05, ".2f", "yr")
show("    latest closest approach from one half of the strips", max(dates), 2026.5, 0.05, ".2f", "yr")
ADOPTED_DATE_ERROR = 0.5
everything = [r["best"]["t_ca"] for _, r in small + subsets] + [halves_lsf["best"]["t_ca"], row_lsf["best"]["t_ca"], pairs_lsf["best"]["t_ca"]]
largest_shift = max(abs(d - motion["t_ca"][0]) for d in everything)
show("    largest shift of the closest approach in all these fits", largest_shift, fmt=".2f", unit="yr",
     note=f"paper adopts an uncertainty of {ADOPTED_DATE_ERROR} yr")
if largest_shift > ADOPTED_DATE_ERROR:
    failures.append("a variant shifts the closest approach by more than the adopted uncertainty")

# Synthetic pairs passed through the whole measurement (scripts/inject_run.py, inject_analyze.py; INJECTION_TEST.md).
# Case S: pairs that do not move; case M: pairs with the motion measured for B.  "truth" is the motion fitted to the
# separations actually put into the windows.
injected = read_csv(GAIA / "out/inject_trajectories_1932.csv")
static = np.array([float(r["fit_speed"]) for r in injected if r["case_name"] == "S"])
moving = [r for r in injected if r["case_name"] == "M"]
good = [r for r in moving if float(r["fit_reduced"]) <= 2]
poor = [r for r in moving if float(r["fit_reduced"]) > 2]
error = lambda key: np.array([float(r["fit_" + key]) - float(r["truth_" + key]) for r in good])
wrap = lambda a: (a + 180) % 360 - 180
rms = lambda a: float(np.sqrt(np.mean(a ** 2)))
print("  Synthetic pairs passed through the whole measurement (INJECTION_TEST.md):")
show("    sets of static pairs", len(static), 20, 0, "d")
show("    largest speed measured for a static set", float(static.max()), fmt=".2f", unit="mas/yr", note="paper: at most 5 mas/yr")
if static.max() > 5.0:
    failures.append("a static synthetic pair is recovered with a speed above 5 mas/yr")
show("    median speed measured for the static sets", float(np.median(static)), 0.5, 0.05, ".2f", "mas/yr")
show("    sets of pairs with the motion measured for B", len(moving), 20, 0, "d")
reduced = sorted(float(r["fit_reduced"]) for r in good)
show("    of these, fits as good as that of J1932", len(good), 13, 0, "d",
     note=f"chi-square per degree of freedom {reduced[0]:.2f}-{reduced[-1]:.2f}; {chi2 / (n_fit - 4):.2f} for J1932")
show("       rms error of the speed", rms(error("speed")), 0.5, 0.05, ".2f", "mas/yr")
show("       rms error of the direction", rms(wrap(error("PA"))), 5, 0.5, ".1f", "deg")
show("       rms error of the date of closest approach", rms(error("date")), 0.25, 0.005, ".3f", "yr")
show("       rms error of the distance of closest approach", rms(error("miss")), 8, 0.5, ".1f", "mas")
show("    smallest chi-square of the other fits", min(float(r["fit_chi2"]) for r in poor), 139, 0.5, ".1f",
     note=f"{len(poor)} fits, up to {max(float(r['fit_chi2']) for r in poor):.0f}")
# what makes these fits poor: the contribution of every transit to chi-square
inj_transits = [x for x in read_csv(GAIA / "out/inject_transits_1932.csv") if x["case_name"] == "M" and x["fitted_selected"] == "1"]
dominated, exchanged = 0, 0
for r in poor:
    dE, dN, muE, muN = (float(r["fit_" + key]) for key in ("dE", "dN", "muE", "muN"))
    worst = (0.0, 0.0, 0.0)
    total = 0.0
    for x in inj_transits:
        if x["rep"] != r["rep"]:
            continue
        year, rad = float(x["year"]), math.radians(float(x["psi"]))
        model = (dE + muE * (year - T0_GAIA)) * math.sin(rad) + (dN + muN * (year - T0_GAIA)) * math.cos(rad)
        part = ((float(x["fitted_mean"]) - model) / math.hypot(float(x["fitted_sem"]), 1.5)) ** 2
        total += part
        if part > worst[0]:
            worst = (part, float(x["fitted_mean"]), float(x["injected_mean"]))
    dominated += worst[0] > 0.8 * total
    exchanged += worst[1] * worst[2] < 0
show("       of these, fits in which one transit gives more than 80% of chi-square", dominated, 7, 0, "d",
     note="paper: a single transit was fitted wrongly")
show("       of these, with the two stars exchanged on that transit", exchanged, fmt="d", note="paper: usually")
if exchanged <= len(poor) / 2:
    failures.append("the poor fits of the injection test are not mostly exchanges of the two stars")

# ------------------------------------------------------------------------------------------------
print("\n4. The lens (Sections 4.2 and 4.3)")
show("share of the blend in the lightcurve fit (ATLAS o)", 100 * (1 - fs_o), 36, 0.6, ".1f", "%")
# Could the fainter star be the magnified one?  (check_source_star.py)
source_test = json.loads((ROOT / "model/source_star_test.json").read_text())
show("share of star B, tried as the share of the magnified star", 100 * source_test["share_of_B"], 33, 0.5, ".1f", "%")
show("   increase of chi-square of such a fit", source_test["fit_with_the_share_of_B"]["delta_chi2"], 296, 0.5, ".1f")
for name, quoted, plus, minus in (("source", 0.40, 0.02, 0.05), ("blend", 0.42, 0.08, 0.03)):
    colour = atlas[f"{name}_c_minus_o"]
    show(f"c-o of the {name}: upper error (84th percentile of the night bootstrap minus best fit)",
         colour["p84"] - colour["best_fit"], plus, 0.005, ".3f", "mag")
    show(f"c-o of the {name}: lower error", colour["best_fit"] - colour["p16"], minus, 0.005, ".3f", "mag")
bright = sum(1 for sid, g in field.items() if g <= G_B and sid != SOURCE_ID)
density = bright / math.pi                                   # the list covers a circle of radius 1 deg
probability = density * math.pi * (0.16 / 3600) ** 2
show("stars at least as bright as B per square degree (Gaia DR4, within 1 deg)", density, fmt=".0f")
show("probability of one of them within 0.16 arcsec of a given star, in units of 1e-5", 1e5 * probability, 3, 0.5, ".2f")

SEPARATION = motion["rho"][0] / 1000                         # arcsec
TOTAL_MASS = 1.7                                             # solar masses; a generous total for two G-K dwarfs
gm_over_au = 29.7847 ** 2                                    # G Msun / au in (km/s)^2
# bound if 4.74 mu d < sqrt(2 G M / (separation d)), with d in pc
d_bound = (2 * gm_over_au * TOTAL_MASS / (SEPARATION * (4.7405 * MU / 1000) ** 2)) ** (1 / 3)
show(f"largest distance at which the pair could be bound (total mass {TOTAL_MASS} Msun)", d_bound, 170, 5, ".0f", "pc")
print(f"     absolute G magnitudes at that distance: {G_A - 5 * math.log10(d_bound / 10):.1f} and "
      f"{G_B - 5 * math.log10(d_bound / 10):.1f} (M dwarfs)")


def chance_of_arrival(sigma, b_max, dt_max, separation, elapsed):
    """Probability that a star with a random proper motion (isotropic Gaussian, sigma per axis, relative
    to A), now at `separation` from A, passes within b_max of A within dt_max of the event.
    For a motion at angle phi from the direction to A, the miss distance is separation |sin phi| and the
    time of closest approach is separation cos(phi) / speed, so the speed must lie between
    separation cos(phi) / (elapsed + dt_max) and separation cos(phi) / (elapsed - dt_max).  The Gaussian
    integrates over the speed analytically; the integral over phi is done numerically."""
    phi_max = math.asin(min(1.0, b_max / separation))
    phi = np.linspace(-phi_max, phi_max, 20001)
    slow = separation * np.cos(phi) / (elapsed + dt_max)
    fast = separation * np.cos(phi) / (elapsed - dt_max)
    integrand = (np.exp(-slow ** 2 / (2 * sigma ** 2)) - np.exp(-fast ** 2 / (2 * sigma ** 2))) / (2 * math.pi)
    return float(np.sum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(phi)))


elapsed = t_event - T0_GAIA
chance = chance_of_arrival(7.0, motion["b"][1], ADOPTED_DATE_ERROR, motion["rho"][0], elapsed)
largest = max(chance_of_arrival(sig, motion["b"][1], ADOPTED_DATE_ERROR, motion["rho"][0], elapsed) for sig in np.arange(3, 30.1, 0.25))
print("  chance that an unrelated star at this separation, with a random proper motion, passes within 7 mas of A")
print("  within 0.5 yr of the event:")
show("     for a dispersion of 7 mas/yr per axis", 100 * chance, fmt=".3f", unit="%")
show("     largest value for any dispersion", 100 * largest, fmt=".3f", unit="%", note="paper: less than 0.2%")
if largest >= 0.002:
    failures.append("chance of arrival")
show("  miss distance required by the lightcurve, u_0 theta_E", u_0 * MU * t_E / 365.25, 0.12, 0.005, ".3f", "mas",
     note=f"the uncertainty of the miss distance is {motion['b'][1] / (u_0 * MU * t_E / 365.25):.0f} times larger; paper: 60 times")

theta_E = MU * t_E / 365.25
theta_hi = theta_E * math.hypot((p84[2] - t_E) / t_E, MU_ERR / MU)
theta_lo = theta_E * math.hypot((t_E - p16[2]) / t_E, MU_ERR / MU)
show("theta_E = mu t_E", theta_E, 1.2, 0.05, ".3f", "mas", note=f"+{theta_hi:.2f} -{theta_lo:.2f}; paper: +-0.1")
# What the Gaia data alone predict (abstract and Section 4.2): the date of the conjunction (above) and the chance
# that B passes close enough to A for a photometric event.  The miss distance is drawn from the motion fit.
_miss = (_draw[:, 0] * _draw[:, 3] - _draw[:, 1] * _draw[:, 2]) / np.hypot(_draw[:, 2], _draw[:, 3])
_last = float(np.max(t[np.abs(s) > 40]))
show("last Gaia transit used in the motion fit", _last, 2019, 1.0, ".2f", "yr", note="paper: the observations used here ended in 2019")
show("time from that transit to the peak of the event", t_event - _last, 6, 0.5, ".2f", "yr", note="paper: six years, more than six years")
show("probability of a pass within theta_E, from the Gaia data alone", 100 * float(np.mean(np.abs(_miss) < theta_E)), 13, 0.5, ".1f", "%")
show("probability of a pass within u_0 theta_E, as close as it was", 100 * float(np.mean(np.abs(_miss) < u_0 * theta_E)), 1, 0.5, ".1f", "%")
# What the full 10.5 yr of Gaia data (DR5) would add: gaia_epoch_images/scripts/forecast_full_mission.py applies the
# method of the paper to the transits predicted for the whole mission, for J1932 and for the same pair with the
# conjunction in 2031, 2034 and 2040.  The paper: "two to three times more precisely than DR4", "about 3 mas".
_forecast = [r for r in read_csv(GAIA / "out/forecast_full_mission.csv") if r["case"] == "main"]
_dr4 = {r["conjunction"]: r for r in _forecast if r["span"] == "DR4"}
_full = {r["conjunction"]: r for r in _forecast if r["span"] == "full mission"}
_gain = [float(_dr4[k]["sigma_date_yr"]) / float(_full[k]["sigma_date_yr"]) for k in _full]
_approach = [float(r["sigma_closest_approach_mas"]) for r in _full.values()]
print("  forecast for the full mission against the DR4 time span, conjunctions in " + ", ".join(sorted(_full)) + ":")
show("   smallest gain in the precision of the date", min(_gain), 2, 0.3, ".2f", note="for J1932 itself")
show("   largest gain in the precision of the date", max(_gain), 3, 0.3, ".2f")
show("   uncertainty of the distance of closest approach, mean of these cases", float(np.mean(_approach)), 3, 0.5, ".2f", "mas",
     note=f"{min(_approach):.1f} to {max(_approach):.1f} mas; with the DR4 time span "
          f"{min(float(r['sigma_closest_approach_mas']) for r in _dr4.values()):.1f} to {max(float(r['sigma_closest_approach_mas']) for r in _dr4.values()):.1f} mas")
if min(_approach) <= theta_E:
    failures.append("the forecast uncertainty of the closest approach is not larger than theta_E")
angle_between = math.radians(pa_parallax - PA_MU)
pi_E = pi_par / math.cos(angle_between)
pi_E_err = pi_par_err / math.cos(angle_between)
show("pi_E = pi_E,parallel / cos(81 deg - 46 deg)", pi_E, 0.24, 0.005, ".3f")
show("   uncertainty", pi_E_err, 0.07, 0.005, ".3f")
mass = theta_E / (KAPPA * pi_E)
show("lens mass from theta_E and pi_E", mass, 0.6, 0.05, ".2f", "Msun")
show("   upper error", theta_E / (KAPPA * (pi_E - pi_E_err)) - mass, 0.3, 0.05, ".2f", "Msun")
show("   lower error", mass - theta_E / (KAPPA * (pi_E + pi_E_err)), 0.1, 0.05, ".2f", "Msun")

mass_file = json.loads((ROOT / "model/mass_estimate_v2/mass_results.json").read_text())
dwarf = mass_file["blend_as_lens"]["nominal"]
colour_total = mass_file["photometry"]["gaia_dr4_BP_RP_total"]
show("Gaia BP-RP of the combined light, assigned to the lens", colour_total, 1.10, 0.005, ".3f", "mag")
show("total Galactic extinction A_0 in this direction (Gaia DR4 map)", mass_file["dust_column"]["DR4_total_A0_median_mag"],
     0.34, 0.005, ".3f", "mag")
show("reddening of BP-RP", colour_total - dwarf["lens_BP_RP_dereddened"], 0.14, 0.005, ".3f", "mag")
show("extinction in G", dwarf["lens_AG"], 0.28, 0.005, ".3f", "mag")
show("corrected BP-RP", dwarf["lens_BP_RP_dereddened"], 0.97, 0.005, ".3f", "mag")
show("absolute G magnitude of a main-sequence star of this colour", dwarf["lens_M_G"], 5.4, 0.05, ".2f", "mag")
show("mass of a main-sequence star with the colour of the blend (estimate_lens_mass_v2.py)", dwarf["M_L_sun"], 0.9, 0.05,
     ".2f", "Msun", note=f"M_G = {dwarf['lens_M_G']:.2f}, A_G = {dwarf['lens_AG']:.2f}")
D_L = 10 ** ((G_B - dwarf["lens_M_G"] - dwarf["lens_AG"] + 5) / 5) / 1000
show("its distance for G = %.2f" % G_B, D_L, 1.6, 0.05, ".2f", "kpc")
M_DWARF = 0.9          # the rounded mass that the paper uses from here on
pi_rel = theta_E ** 2 / (KAPPA * M_DWARF)
D_S = 1 / (1 / D_L - pi_rel)
show("relative parallax for a 0.9 Msun lens", pi_rel, fmt=".3f", unit="mas")
show("source distance", D_S, 2.2, 0.05, ".2f", "kpc", approx=0.06)
predicted = pi_rel / theta_E * math.cos(angle_between)
show("predicted pi_E,parallel", predicted, 0.13, 0.006, ".3f",
     note=f"{(pi_par - predicted) / pi_par_err:.1f} sigma below the measured value")
show("source brighter than a main-sequence star of its colour by", (G_B - G_A) + 5 * math.log10(D_S / D_L), 1.6, 0.05,
     ".2f", "mag")

peak = Time(fit["t0_HJD_TDB"], format="jd", scale="tdb")
velocity = get_body_barycentric_posvel("earth", peak)[1].xyz.to_value(u.au / u.yr)
ra, dec = TARGET.ra.rad, TARGET.dec.rad
east = np.array([-math.sin(ra), math.cos(ra), 0.0])
north = np.array([-math.sin(dec) * math.cos(ra), -math.sin(dec) * math.sin(ra), math.cos(dec)])
v_sky = math.hypot(velocity @ east, velocity @ north)
show("velocity of the Earth across the line of sight at the peak", v_sky, fmt=".2f", unit="au/yr",
     note=f"{v_sky * 4.7405:.1f} km/s")
show("change of the relative proper motion seen from the Earth, 0.9 Msun lens", pi_rel * v_sky, fmt=".2f", unit="mas/yr",
     note="paper: less than 0.3 mas/yr")
show("   the same with the relative parallax from theta_E and pi_E", theta_E * pi_E * v_sky, fmt=".2f", unit="mas/yr")
if max(pi_rel, theta_E * pi_E) * v_sky >= 0.3:
    failures.append("geocentric correction")
for epoch, quoted in ((2028.5, 33), (2030.0, 55)):
    show(f"separation of lens and source at {epoch:.1f}", MU * (epoch - t_event), quoted, 0.5, ".1f", "mas")

# ------------------------------------------------------------------------------------------------
print("\n5. Comparison with earlier events (Section 4.1)")
G_PEAK = G_TOTAL - rise
show("G at the peak, with the rise observed in the ATLAS bands", G_PEAK, 13.4, 0.05, ".3f", "mag")
rise_gaia = 2.5 * math.log10(1 + (A_max - 1) / (1 + q))
show("   the same with the share of star A in G measured in the Gaia images", G_TOTAL - rise_gaia, 13.4, 0.05, ".3f", "mag",
     approx=0.06, note=f"rise {rise_gaia:.3f} mag")
events = read_csv(ROOT / "gaia_microlensing_catalogs/union_events.csv")
b_j1932 = abs(TARGET.galactic.b.deg)
show("distance of J1932 from the Galactic plane", b_j1932, 18.83, 0.005, ".3f", "deg")
show("candidates in the combined Gaia DR3 and DR4 catalogs", len(events), 1477, 0, "d")
show("   in DR4", sum(1 for r in events if r["dr4_source_id"]), 1360, 0, "d")
show("   only in DR3", sum(1 for r in events if not r["dr4_source_id"]), 117, 0, "d")
named = read_csv(ROOT / "gaia_microlensing_catalogs/gaia_dr3_only_crosscheck.csv")
show("   of these, also in ground-based event lists", sum(1 for r in named if r["first_ground_based_name_in_dr3_table_e1"].strip()),
     95, 0, "d", note=f"of {len(named)}")
brighter = [r for r in events if float(r["baseline_G"]) < G_TOTAL]
show("candidates with a brighter baseline than J1932", len(brighter), 49, 0, "d")
show("   largest distance from the plane among them", max(abs(float(r["b"])) for r in brighter), 13, 0.5, ".2f", "deg")
high = [r for r in events if abs(float(r["b"])) >= b_j1932]
show("candidates at least as far from the plane as J1932", len(high), 12, 0, "d")
show("   brightest baseline among them", min(float(r["baseline_G"]) for r in high), 16.33, 0.005, ".2f", "mag")
both = [r for r in events if float(r["baseline_G"]) <= G_TOTAL and float(r["baseline_G"]) - float(r["G_observed_min"]) >= 2]
show("candidates with a baseline at least as bright and an observed rise of 2 mag or more", len(both), 3, 0, "d")
show("   largest distance from the plane among them", max(abs(float(r["b"])) for r in both), 11, 0.5, ".2f", "deg")
show("candidates observed brighter than the peak of J1932", sum(1 for r in events if float(r["G_observed_min"]) < G_PEAK),
     12, 0, "d")


def duration_above(gain, source_fraction):
    """Time during which the total light exceeds the baseline by `gain` magnitudes."""
    a = 1 + (10 ** (0.4 * gain) - 1) / source_fraction
    u2 = 2 * (a / math.sqrt(a * a - 1) - 1)
    return 2 * t_E * math.sqrt(max(0.0, u2 - u_0 * u_0))


fs_G = blending["Gaia_G"]["measurements"]["DR4_source_fraction"]["best_fit"]
width = duration_above(2.0, fs_G)
epochs = sorted(float(r["g_obs_time"]) for r in read_csv(GAIA / "downloads/target/EPOCH_PHOTOMETRY.csv") if r["g_mag"])
start, end = Time(["2014-07-25T10:30", "2020-01-20T22:00"], scale="utc").tcb.jd - 2455197.5   # DR4 time span
covered, right = 0.0, start
for epoch in epochs:
    low, high_edge = max(start, epoch - width / 2), min(end, epoch + width / 2)
    if high_edge > max(right, low):
        covered += high_edge - max(right, low)
    right = max(right, high_edge)
show("time J1932 spent more than 2 mag above its baseline in G", width, fmt=".2f", unit="d")
show("chance that one of the Gaia visits falls in that time", 100 * covered / (end - start), 5, 0.5, ".1f", "%")
gspc = read_csv(next((ROOT / "blending_inputs").glob("gaia_dr3_gspc_*/result.csv")))[0]
V_BASE = float(gspc["v_jkc_mag"])
show("V before the event (Gaia synthetic photometry)", V_BASE, 15.71, 0.005, ".3f", "mag")
show("V at the peak", V_BASE - rise, 13.6, 0.05, ".2f", "mag")
show("I at the peak (Gaia synthetic photometry and the same rise)", float(gspc["i_jkc_mag"]) - rise, 12.7, 0.06, ".2f", "mag")

# ------------------------------------------------------------------------------------------------
print("\n6. How often such events occur (Section 4.4)")
rate_file = json.loads((ROOT / "survey_rate/control_time_results.json").read_text())
exposure = rate_file["efficiencies"]["disc14_depth"]
pairs = read_csv(ROOT / "survey_rate/visits.csv.gz")
show("pairs of survey images", len(pairs), 59247, 0, "d")
show("length of the interval", rate_file["days"], 349, 0, ".0f", "d")
show("peak of the event scaled to the discovery magnitudes", rate_file["disc_peak"], 13.5, 0.05, ".2f", "mag")
show("its baseline", rate_file["disc_baseline"], 15.6, 0.05, ".2f", "mag")
show("time brighter than 14 mag", rate_file["disc_days_above_14"], 7.4, 0.05, ".2f", "d")
show("discovery probability", 100 * exposure["mean_detection_probability"], 50, 0.5, ".1f", "%")
for text in (ROOT / "survey_rate/verification.txt").read_text().splitlines():
    if text.startswith("Exact directional effective days and probability: disc14_depth"):
        show("   the same at the position of J1932", 100 * float(text.split()[-1]), 71, 0.5, ".1f", "%")
years_covered = exposure["full_sky_years"]
show("equivalent coverage of the whole sky", years_covered, 0.48, 0.005, ".3f", "yr")
show("events like J1932 per year over the whole sky", 1 / years_covered, 2.1, 0.05, ".2f")
show("   lower 95% limit for one detected event", chi2_distribution.ppf(0.025, 2) / (2 * years_covered), 0.05, 0.005, ".3f")
show("   upper 95% limit", chi2_distribution.ppf(0.975, 4) / (2 * years_covered), 11.6, 0.05, ".2f")
recovery = {(r["run"], r["input_mag"]): float(r["recovery_fraction"]) for r in read_csv(ROOT / "survey_rate/injection_recovery.csv")}
show("artificial stars recovered near 14 mag, first field", 100 * recovery[("Vul-01, 100 per bin", "14.12")], 77, 0.5, ".0f", "%")
show("artificial stars recovered near 14 mag, second field", 100 * recovery[("Boo-02, 1000 per bin", "14.21")], 97, 0.5, ".1f", "%")
V_SOURCE = V_BASE - 2.5 * math.log10(0.64)
show("V of the magnified star alone", V_SOURCE, 16.2, 0.05, ".2f", "mag")
# Han (2008, ApJ 681, 806), Table 1: 3.8 and 23 events per year over the whole sky per unit of impact
# parameter for sources brighter than V = 16 and V = 18; interpolated logarithmically in the rate.
han = 3.8 * (23.0 / 3.8) ** ((V_SOURCE - 16) / 2) * u_0
show("rate predicted by Han (2008) for such a source and |u_0| < %.3f" % u_0, han, 0.5, 0.05, ".2f", "per year",
     approx=0.06, note="paper: about 0.5")

# ------------------------------------------------------------------------------------------------
print("\n7. The survey and the brightness before the event (Section 2.1)")
limits = np.array([float(r["limiting_magnitude"]) for r in pairs])
show("median limiting magnitude of the pairs of survey images", float(np.median(limits)), 14.7, 0.05, ".2f", "mag",
     note=f"16th-84th percentile {np.percentile(limits, 16):.1f}-{np.percentile(limits, 84):.1f}")
footprints = np.load(ROOT / "survey_rate/footprints.npz", allow_pickle=True)["boundary"]
used = sorted({int(r["footprint"]) for r in pairs})
show("southern limit of the imaged area (declination)", float(np.nanmin(footprints[used][..., 1])), -39, 0.5, ".1f", "deg",
     note=f"southernmost field centers near {np.nanmean(footprints[used][..., 1], axis=1).min():.0f} deg")
neowise = json.loads((ROOT / "archival_photometry/archival_verification_tables_2026-12-06.json").read_text())["neowise"]["samples"]["standard"]
visits = neowise["visit_medians_summary"]
show("NEOWISE exposures that pass the quality and contamination flags", neowise["n_exposures"], 182, 0, "d")
show("NEOWISE visits", visits["n"], 20, 0, "d")
show("median of the visit medians, W1", float(visits["median"]), 13.48, 0.005, ".3f", "mag")
show("scatter of the visit medians (1.4826 times the median absolute deviation)", float(visits["robust_rms"]), 0.016, 0.0005,
     ".4f", "mag")

print()
print(f"{checked} quoted values compared; {len(failures)} differ.")
if approximate:
    print(f"{len(approximate)} statements hold only approximately or under a condition:")
    for item in approximate:
        print("  - " + item)
if failures:
    print("DIFFERENT FROM THE PAPER: " + "; ".join(failures))
    sys.exit(1)
