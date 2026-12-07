#!/usr/bin/env python3
"""Diagnostics of the exploratory annual-parallax fit (Section 3.1 of the J1932 Letter).

Data, error floors and scales, the 5-sigma mask, the nonnegative source/blend fluxes and
the HJD_TDB time system are exactly those of fit_microlensing.py: load_data() and
robust_prepare() are called with its defaults and every fit uses fit_microlensing.Problem
(kind="parallax": geocentric annual parallax with t_0_par = REFERENCE_HJD = 2461135.5).
Errors and the outlier mask stay fixed in all subset fits.

(a) parallax fits for both signs of u0, with a multistart that maps the four
    (sign u0, sign pi_E,perp) branches; pi_E split into components parallel and
    perpendicular to the projected Earth->Sun direction at t_0_par (the direction of the
    Earth's acceleration, which fixes the light-curve asymmetry); Delta chi2 = 1 profile
    intervals for both components;
(b) per-point Delta chi2 = chi2(PSPL) - chi2(parallax), summed by survey, series and UTC
    date (floor of MJD_UTC, the night blocks of the bootstrap); cumulative curve;
(c) Moon separation (topocentric at the MPC site of each ATLAS unit; geocentric for
    ASAS-SN and NMW, with the range over the four ASAS-SN host sites) and the Moon's
    illuminated fraction for every point;
(d) parallax refits after excluding the dominant night or Moon-affected points, and a
    leave-one-UTC-night-out jackknife;
(e) shifts of t0, u0 and tE caused by the parallax terms.

Run:  python check_parallax_diagnostics.py [--output-dir model]
Writes parallax_diagnostics.json and parallax_diagnostics.md in the output directory.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import time
import warnings

import numpy as np
from scipy.optimize import brentq, least_squares
import astropy.units as units
from astropy.coordinates import (AltAz, EarthLocation, GeocentricTrueEcliptic, SkyCoord,
                                 get_body, get_body_barycentric)
from astropy.time import Time
from astropy.utils import iers
import MulensModel as mm

from fit_microlensing import COORDS, REFERENCE_HJD, ROOT, Problem, load_data, robust_prepare

iers.conf.auto_download = False
iers.conf.auto_max_age = None  # installed IERS-A table, offline; used for Moon geometry only
warnings.filterwarnings("ignore", message=".*dubious year.*")

LO = [-15, np.log(.001), np.log(1)]   # parameter box of Problem.fit: t0 - REFERENCE_HJD,
HI = [15, np.log(2), np.log(1000)]    # ln|u0|, ln tE
PI_MAX = 5.                           # |pi_E,N|, |pi_E,E| <= 5 as in Problem.fit
TOL = dict(max_nfev=4000, ftol=1e-12, xtol=1e-12, gtol=1e-12)
PAR_STARTS = (-.2, 0., .2, .5)
PERP_STARTS = (-2., -1.2, -.75, -.3, 0., .3, .75, 1.2, 2.)
EARTH_RADIUS_KM = 6378.137
# Camera-to-site mapping: ATLAS Operations and Instrumentation Guide, Table 1.
# MPC observatory codes (minorplanetcenter.net/iau/lists/ObsCodes.html, read 2026-12-06):
# name, east longitude (deg), rho cos(phi'), rho sin(phi') in Earth equatorial radii.
ATLAS_SITES = {"01a": ("T08 ATLAS-MLO, Mauna Loa", 204.42395, .943290, .332467),
               "02a": ("T05 ATLAS-HKO, Haleakala", 203.74299, .936236, .351547),
               "03a": ("M22 ATLAS South Africa, Sutherland", 20.81033, .845561, -.532616),
               "04a": ("W68 ATLAS Chile, Rio Hurtado", 289.23502, .862845, -.504269)}
# Sites of the ASAS-SN units (LCO enclosures). The camera-to-unit mapping is not
# documented in the data, so ASAS-SN separations are geocentric; these sites only bound
# the topocentric correction.
ASASSN_SITES = {"Haleakala": ("T03 Haleakala-LCO Clamshell #3", 203.74247, .936240, .351538),
                "Cerro Tololo": ("W85 Cerro Tololo-LCO A", 289.19519, .865591, -.499760),
                "McDonald": ("V37 McDonald Observatory-LCO ELP", 255.98483, .861053, .507428),
                "Sutherland": ("K93 Sutherland-LCO C", 20.81011, .845560, -.532620)}


def site_location(lon, rho_cos, rho_sin):
    lam = np.radians(lon)
    xyz = EARTH_RADIUS_KM*np.array([rho_cos*np.cos(lam), rho_cos*np.sin(lam), rho_sin])
    return EarthLocation.from_geocentric(*xyz, unit=units.km)


def constrained_direction():
    """Projected Earth->Sun direction at t_0_par in MulensModel's (N, E) sky basis."""
    coords = mm.Coordinates(COORDS)
    north, east = coords.north_projected, coords.east_projected
    t = Time(REFERENCE_HJD, format="jd", scale="tdb")
    sun = (get_body_barycentric("sun", t) - get_body_barycentric("earth", t)).xyz.to_value(units.au)
    s_n, s_e = float(sun @ north), float(sun @ east)
    pa = np.degrees(np.arctan2(s_e, s_n)) % 360
    n_par = np.array([np.cos(np.radians(pa)), np.sin(np.radians(pa))])
    n_perp = np.array([-n_par[1], n_par[0]])          # position angle pa + 90 deg
    # Second difference of MulensModel's own parallax offset (the trajectory's acceleration).
    h = 1.
    parameters = mm.ModelParameters({"t_0": REFERENCE_HJD, "u_0": .1, "t_E": 30.,
                                     "pi_E_N": 0., "pi_E_E": 0., "t_0_par": REFERENCE_HJD})
    delta = mm.Trajectory(REFERENCE_HJD + np.array([-h, 0., h]), parameters=parameters,
                          parallax={"earth_orbital": True}, coords=COORDS).parallax_delta_N_E
    acc = [float((delta[k][2] - 2*delta[k][1] + delta[k][0])/h**2) for k in "NE"]
    ecliptic = COORDS.transform_to(GeocentricTrueEcliptic(obstime=t))
    ahead = SkyCoord(lon=ecliptic.lon + .01*units.deg, lat=ecliptic.lat,
                     frame=GeocentricTrueEcliptic(obstime=t)).icrs
    return {
        "definition": "n_par = unit vector of the Earth->Sun direction at t_0_par projected on the sky at the "
                      "event (MulensModel north_projected/east_projected basis; equivalently the direction of the "
                      "Earth's heliocentric acceleration); pi_E,par = pi_E . n_par, pi_E,perp = pi_E . n_perp, "
                      "n_perp at position angle PA + 90 deg. MulensModel's offset vector delta_s accelerates along "
                      "-n_par, so delta_tau ~ 0.5 (pi_E . a)(t - t_0_par)^2 depends on pi_E,par only.",
        "t_0_par_HJD_TDB": REFERENCE_HJD,
        "position_angle_deg_N_through_E": float(pa),
        "n_par_NE": n_par.tolist(), "n_perp_NE": n_perp.tolist(),
        "projected_sun_offset_au": float(np.hypot(s_n, s_e)),
        "sun_target_elongation_deg": float(np.degrees(np.arccos(sun @ COORDS.icrs.cartesian.xyz.value /
                                                                np.linalg.norm(sun)))),
        "mulensmodel_offset_acceleration_NE_au_per_day2": acc,
        "mulensmodel_offset_acceleration_position_angle_deg": float(np.degrees(np.arctan2(acc[1], acc[0])) % 360),
        "target_ecliptic_lon_lat_deg": [float(ecliptic.lon.deg), float(ecliptic.lat.deg)],
        "ecliptic_position_angle_at_target_deg": float(COORDS.position_angle(ahead).deg),
    }


def chi2(solution):
    return float(np.sum(solution.fun**2))


class Fits:
    """PSPL and annual-parallax fits of one data selection with fit_microlensing.Problem."""

    def __init__(self, datasets, direction):
        self.data = datasets
        self.pspl = Problem(datasets)
        self.par = {s: Problem(datasets, kind="parallax", u0_sign=s) for s in (1, -1)}
        self.n_par = np.array(direction["n_par_NE"])
        self.n_perp = np.array(direction["n_perp_NE"])

    def components(self, pi_n, pi_e):
        pi = np.array([pi_n, pi_e])
        return float(pi @ self.n_par), float(pi @ self.n_perp)

    def fit_pspl(self, start):
        first = self.pspl.fit(start)
        polished = least_squares(self.pspl.residual, first.x, bounds=(LO, HI), **TOL)
        return min((first, polished), key=chi2)

    def fit_parallax(self, start3, extra_starts=None, grid=True):
        """Best solution in each (sign u0, sign pi_E,perp) branch from a multistart."""
        branches = {}
        for s, problem in self.par.items():
            starts = [np.r_[start3, n, e] for n, e in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]]
            if grid:
                starts += [np.r_[start3, a*self.n_par + b*self.n_perp]
                           for a in PAR_STARTS for b in PERP_STARTS]
            starts += [np.asarray(x) for x in (extra_starts or {}).get(s, [])]
            for x0 in starts:
                x0 = np.clip(x0, LO + [-PI_MAX]*2, HI + [PI_MAX]*2)
                sol = least_squares(problem.residual, x0, bounds=(LO + [-PI_MAX]*2, HI + [PI_MAX]*2), **TOL)
                perp = self.components(*sol.x[3:5])[1]
                key = (s, -1 if perp < 0 else 1)
                if key not in branches or chi2(sol) < chi2(branches[key]):
                    branches[key] = sol
        return branches

    def profile(self, which, value, start3s, other_starts):
        """Minimum chi2 over (t0, u0, tE, other component, fluxes, sign u0) at fixed component."""
        best = (np.inf, 0, None)
        for s, problem in self.par.items():
            def residual(q, problem=problem):
                pi = (value*self.n_par + q[3]*self.n_perp if which == "par"
                      else q[3]*self.n_par + value*self.n_perp)
                return problem.residual(np.r_[q[:3], pi])
            for start3 in start3s:
                for w in other_starts:
                    sol = least_squares(residual, np.r_[start3, w], bounds=(LO + [-PI_MAX], HI + [PI_MAX]), **TOL)
                    if chi2(sol) < best[0]:
                        best = (chi2(sol), s, sol.x.copy())
        return best

    def describe(self, solution, sign, pspl_chi2):
        p = solution.x
        u0 = float(np.exp(p[1]))
        par, perp = self.components(*p[3:5])
        return {"u0_sign": int(sign), "chi2": chi2(solution), "delta_chi2_vs_PSPL": pspl_chi2 - chi2(solution),
                "pi_E_N": float(p[3]), "pi_E_E": float(p[4]), "pi_E_par": par, "pi_E_perp": perp,
                "pi_E": float(np.hypot(p[3], p[4])), "t0_HJD_TDB": REFERENCE_HJD + float(p[0]),
                "u0_signed": sign*u0, "tE_days": float(np.exp(p[2])),
                "Amax_PSPL_formula": float((u0*u0 + 2)/(u0*np.sqrt(u0*u0 + 4)))}


def profile_scan(fits, which, values, start3s, other_starts):
    rows = []
    for v in values:
        c, s, x = fits.profile(which, float(v), start3s, other_starts)
        rows.append({"value": float(v), "chi2": c, "u0_sign": int(s), "other_component": float(x[3]),
                     "t0_HJD_TDB": REFERENCE_HJD + float(x[0]), "u0": float(np.exp(x[1])),
                     "tE_days": float(np.exp(x[2]))})
    return rows


def interval(fits, which, rows, chi2_min, level, start3s, other_starts):
    """Ends of the connected profile region chi2 <= chi2_min + level around the grid minimum."""
    values = np.array([r["value"] for r in rows])
    curve = np.array([r["chi2"] for r in rows])
    target = chi2_min + level
    inside = curve <= target
    k = int(np.argmin(curve))
    f = lambda v: fits.profile(which, v, start3s, other_starts)[0] - target
    ends = []
    for step in (-1, 1):
        j = k
        while 0 <= j + step < len(values) and inside[j + step]:
            j += step
        if not 0 <= j + step < len(values):
            ends.append(None)       # still inside at the edge of the scanned range
        else:
            ends.append(float(brentq(f, *sorted((values[j], values[j + step])), xtol=2e-4)))
    regions, start = [], None
    for v, flag in zip(values, inside):
        if flag and start is None:
            start = v
        if not flag and start is not None:
            regions.append([float(start), float(prev)])
            start = None
        prev = v
    if start is not None:
        regions.append([float(start), float(values[-1])])
    return {"level": level, "lower": ends[0], "upper": ends[1],
            "grid_regions_inside": regions, "scanned_range": [float(values[0]), float(values[-1])]}


def moon_geometry(mjd, location=None):
    t = Time(mjd, format="mjd", scale="utc")
    moon = get_body("moon", t, location=location)
    out = {"sep": moon.separation(COORDS.transform_to(moon.frame)).deg}
    if location is not None:
        frame = AltAz(obstime=t, location=location)
        out["moon_alt"] = moon.transform_to(frame).alt.deg
        out["target_alt"] = COORDS.transform_to(frame).alt.deg
    return out


def illuminated_fraction(mjd):
    t = Time(mjd, format="mjd", scale="utc")
    moon, sun = get_body("moon", t), get_body("sun", t)
    elongation = sun.separation(moon)
    phase = np.arctan2(sun.distance*np.sin(elongation), moon.distance - sun.distance*np.cos(elongation))
    return np.asarray((1 + np.cos(phase))/2, dtype=float)


def subset(datasets, keep):
    """Apply a boolean mask over the concatenated points; errors stay as adopted."""
    out, i = [], 0
    for d in datasets:
        m = keep[i:i + len(d.flux)]
        i += len(d.flux)
        if m.any():
            out.append(d.subset(np.flatnonzero(m)))
    return out


def branch_label(sign, perp_sign):
    return f"u0{'+' if sign > 0 else '-'}_perp{'+' if perp_sign > 0 else '-'}"


def analyse_selection(datasets, keep, direction, pspl_start, warm, scan_values, profile_par=True, grid=True):
    data = subset(datasets, keep)
    fits = Fits(data, direction)
    pspl = fits.fit_pspl(pspl_start)
    base = chi2(pspl)
    branches = fits.fit_parallax(pspl.x[:3], warm, grid=grid)
    described = {branch_label(s, q): fits.describe(sol, s, base)
                 for (s, q), sol in sorted(branches.items(), reverse=True)}
    best_key = min(described, key=lambda k: described[k]["chi2"])
    out = {"n": int(sum(len(d.flux) for d in data)), "n_removed": int((~keep).sum()),
           "PSPL": {"chi2": base, "t0_HJD_TDB": REFERENCE_HJD + float(pspl.x[0]),
                    "u0": float(np.exp(pspl.x[1])), "tE_days": float(np.exp(pspl.x[2]))},
           "branches": described, "best_branch": best_key,
           "best_by_u0_sign": {str(s): min((v for v in described.values() if v["u0_sign"] == s),
                                           key=lambda v: v["chi2"]) for s in (1, -1)}}
    if profile_par:
        start3s = [pspl.x[:3], min(branches.values(), key=chi2).x[:3]]
        others = (-1.5, -.8, 0., .8, 1.5)
        rows = profile_scan(fits, "par", scan_values, start3s, others)
        chi2_min = min(described[best_key]["chi2"], min(r["chi2"] for r in rows))
        out["pi_E_par_profile"] = {
            "chi2_min": chi2_min,
            "delta_chi2_1": interval(fits, "par", rows, chi2_min, 1., start3s, others),
            "chi2_at_pi_E_par_0": fits.profile("par", 0., start3s, others)[0],
        }
        out["pi_E_par_profile"]["delta_chi2_pi_E_par_0_vs_min"] = out["pi_E_par_profile"]["chi2_at_pi_E_par_0"] - chi2_min
        out["pi_E_par_profile"]["grid"] = rows
    return out, fits, pspl, branches


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def utc_date(mjd_day):
    return Time(float(mjd_day), format="mjd", scale="utc").iso[:10]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT/"lightcurves")
    parser.add_argument("--model-dir", type=Path, default=ROOT/"model", help="saved fit products to compare with")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"model")
    parser.add_argument("--skip-jackknife", action="store_true")
    args = parser.parse_args()
    clock = time.time()
    direction = constrained_direction()

    # Exactly the preparation of fit_microlensing.main() with its default settings.
    raw, _, _ = load_data(args.data_dir, 61000., .01)
    cleaned, scales, clipped, robust_p = robust_prepare(raw)
    fits = Fits(cleaned, direction)
    pspl_first = fits.pspl.fit(robust_p)          # the fit reported in the paper
    pspl = fits.fit_pspl(robust_p)
    chi2_pspl = chi2(pspl_first)
    result = {"settings": {"atlas_start_mjd": 61000., "atlas_floor": .01, "t_0_par_HJD_TDB": REFERENCE_HJD,
                           "error_scales": scales, "n_clipped_5sigma": len(clipped),
                           "parallax_model": "MulensModel annual (earth_orbital) parallax, geocentric, "
                                             "t_0_par = 2461135.5 HJD_TDB; Problem(kind='parallax')",
                           "fixed_in_subset_fits": "adopted (scaled) errors and the 5-sigma mask of the full fit",
                           "optimizer": "scipy least_squares, bounds of Problem.fit, ftol=xtol=gtol=1e-12 "
                                        "after the Problem.fit multistart"},
              "versions": {p: version(p) for p in ("MulensModel", "numpy", "scipy", "astropy")},
              "direction": direction}

    # Reproduction of the saved numbers.
    repro = {"PSPL_chi2_Problem_fit": chi2_pspl, "PSPL_chi2_polished": chi2(pspl),
             "PSPL_t0_u0_tE": [REFERENCE_HJD + float(pspl_first.x[0]), float(np.exp(pspl_first.x[1])),
                               float(np.exp(pspl_first.x[2]))]}
    for s in (1, -1):
        sol = fits.par[s].fit(pspl_first.x)        # as fit_microlensing --higher-order / check_model_sensitivity
        repro[f"parallax_Problem_fit_u0_sign_{s:+d}"] = fits.describe(sol, s, chi2_pspl)
    saved = {}
    if (args.model_dir/"fit_results.json").exists():
        record = json.loads((args.model_dir/"fit_results.json").read_text())
        saved = record
        hp = record.get("higher_order_exploratory", {}).get("parallax", {})
        repro["saved_fit_results"] = {"PSPL_chi2": record["fit"]["chi2"], "parallax_chi2": hp.get("chi2"),
                                      "pi_E_N": hp.get("pi_E_N"), "pi_E_E": hp.get("pi_E_E")}
        repro["PSPL_chi2_difference_vs_saved"] = chi2_pspl - record["fit"]["chi2"]
        if hp:
            repro["parallax_chi2_difference_vs_saved"] = repro["parallax_Problem_fit_u0_sign_+1"]["chi2"] - hp["chi2"]
    table_path = args.model_dir/"fitted_photometry.csv"
    if table_path.exists():
        table = np.genfromtxt(table_path, delimiter=",", names=True, dtype=None, encoding="utf-8")
        same = all(np.array_equal(table[table["dataset"] == d.name]["input_line"], d.line) and
                   np.allclose(table[table["dataset"] == d.name]["adopted_error"], d.error, rtol=1e-12, atol=0)
                   for d in cleaned)
        repro["cleaned_data_identical_to_saved_fitted_photometry"] = bool(same)
    result["reproduction"] = repro

    # (a) Parallax branches, local covariance and profile likelihoods.
    branches = fits.fit_parallax(pspl.x[:3])
    labelled = {branch_label(s, q): (s, sol) for (s, q), sol in sorted(branches.items(), reverse=True)}
    described = {k: fits.describe(sol, s, chi2_pspl) for k, (s, sol) in labelled.items()}
    best_key = min(described, key=lambda k: described[k]["chi2"])
    best_sign, best_sol = labelled[best_key]
    covariance = np.linalg.pinv(best_sol.jac.T @ best_sol.jac)[3:5, 3:5]
    rotation = np.vstack([fits.n_par, fits.n_perp])
    cov_rot = rotation @ covariance @ rotation.T
    eigval, eigvec = np.linalg.eigh(covariance)
    stiff = eigvec[:, 0]
    result["a_parallax"] = {
        "branches": described, "best_branch": best_key,
        "best_by_u0_sign": {str(s): min((v for v in described.values() if v["u0_sign"] == s),
                                        key=lambda v: v["chi2"]) for s in (1, -1)},
        "branch_note": "branch = (sign of u0, sign of pi_E,perp); Problem.fit from its five starts finds only the "
                       "pi_E,perp < 0 branch for each u0 sign",
        "local_covariance_at_best": {
            "sigma_pi_E_par": float(np.sqrt(cov_rot[0, 0])), "sigma_pi_E_perp": float(np.sqrt(cov_rot[1, 1])),
            "correlation_par_perp": float(cov_rot[0, 1]/np.sqrt(cov_rot[0, 0]*cov_rot[1, 1])),
            "best_constrained_direction_position_angle_deg": float(np.degrees(np.arctan2(stiff[1], stiff[0])) % 180),
            "sigma_along_best_and_worst_directions": np.sqrt(eigval).tolist(),
            "note": "from the least-squares Jacobian (fluxes profiled); the perp direction is strongly non-Gaussian"},
    }
    start3s = [pspl.x[:3], best_sol.x[:3]]
    par_values = np.round(np.arange(-.10, .6001, .01), 4)
    rows_par = profile_scan(fits, "par", par_values, start3s, (-1.5, -.8, 0., .8, 1.5))
    perp_values = np.round(np.r_[np.arange(-5, -3.01, .5), np.arange(-3, 3.001, .05), np.arange(3.5, 5.01, .5)], 4)
    rows_perp = profile_scan(fits, "perp", perp_values, start3s, (-.2, .2, .5))
    chi2_min = min([described[best_key]["chi2"]] + [r["chi2"] for r in rows_par + rows_perp])
    prof = {"chi2_min": chi2_min, "pi_E_par": {}, "pi_E_perp": {}}
    for level in (1., 4.):
        prof["pi_E_par"][f"delta_chi2_{level:g}"] = interval(fits, "par", rows_par, chi2_min, level, start3s, (-1.5, -.8, 0., .8, 1.5))
        prof["pi_E_perp"][f"delta_chi2_{level:g}"] = interval(fits, "perp", rows_perp, chi2_min, level, start3s, (-.2, .2, .5))
    for s in (1, -1):    # per-sign pi_E,par interval
        one = Fits(cleaned, direction)
        one.par = {s: one.par[s]}
        rows_s = profile_scan(one, "par", par_values, start3s, (-1.5, -.8, 0., .8, 1.5))
        cmin = min([result["a_parallax"]["best_by_u0_sign"][str(s)]["chi2"]] + [r["chi2"] for r in rows_s])
        prof["pi_E_par"][f"delta_chi2_1_u0_sign_{s:+d}_only"] = interval(one, "par", rows_s, cmin, 1., start3s, (-1.5, -.8, 0., .8, 1.5))
    at_zero_perp = fits.profile("perp", 0., start3s, (-.2, .2, .5))
    at_zero_par = fits.profile("par", 0., start3s, (-1.5, -.8, 0., .8, 1.5))
    prof["pi_E_perp_fixed_0"] = {"chi2": at_zero_perp[0], "delta_chi2_vs_PSPL": chi2_pspl - at_zero_perp[0],
                                 "delta_chi2_vs_min": at_zero_perp[0] - chi2_min, "pi_E_par": float(at_zero_perp[2][3]),
                                 "u0_sign": int(at_zero_perp[1])}
    prof["pi_E_par_fixed_0"] = {"chi2": at_zero_par[0], "delta_chi2_vs_PSPL": chi2_pspl - at_zero_par[0],
                                "delta_chi2_vs_min": at_zero_par[0] - chi2_min, "pi_E_perp": float(at_zero_par[2][3])}
    prof["grid_pi_E_par"], prof["grid_pi_E_perp"] = rows_par, rows_perp
    result["a_parallax"]["profiles"] = prof
    result["a_parallax"]["naive_information_criteria"] = {
        "delta_BIC_2_parameters": -described[best_key]["delta_chi2_vs_PSPL"] + 2*np.log(len(fits.pspl.flux)),
        "delta_BIC_pi_E_par_only": -prof["pi_E_perp_fixed_0"]["delta_chi2_vs_PSPL"] + np.log(len(fits.pspl.flux)),
        "p_value_chi2_2dof": float(np.exp(-described[best_key]["delta_chi2_vs_PSPL"]/2)),
        "note": "formal values; they assume Gaussian errors with correct scaling"}
    print(f"(a) done {time.time()-clock:.0f} s", flush=True)

    # (b) Per-point Delta chi2 for the best parallax solution.
    names = np.concatenate([[d.name]*len(d.flux) for d in cleaned])
    surveys = np.array([n.split()[0] for n in names])
    mjd = np.concatenate([d.mjd for d in cleaned])
    hjd = np.concatenate([d.hjd for d in cleaned])
    day = np.floor(mjd).astype(int)
    r0 = fits.pspl.residual(pspl_first.x)
    r1 = fits.par[best_sign].residual(best_sol.x)
    dchi2 = r0**2 - r1**2
    paper_sol = fits.par[1].fit(pspl_first.x)
    dchi2_paper = r0**2 - fits.par[1].residual(paper_sol.x)**2
    per = {"solution": best_key, "total": float(dchi2.sum()),
           "by_survey": {s: float(dchi2[surveys == s].sum()) for s in np.unique(surveys)},
           "by_series": {n: {"n": int((names == n).sum()), "delta_chi2": float(dchi2[names == n].sum()),
                             "delta_chi2_paper_solution_u0+": float(dchi2_paper[names == n].sum())}
                         for n in np.unique(names)},
           "positive_sum": float(dchi2[dchi2 > 0].sum()), "negative_sum": float(dchi2[dchi2 < 0].sum())}

    # (c) Moon geometry for every point.
    sep_geo = moon_geometry(mjd)["sep"]
    illum = illuminated_fraction(mjd)
    sep = sep_geo.copy()
    moon_alt = np.full(len(mjd), np.nan)
    target_alt = np.full(len(mjd), np.nan)
    sep_site_min = np.full(len(mjd), np.nan)
    sep_site_max = np.full(len(mjd), np.nan)
    for code, (label, lon, rc, rs) in ATLAS_SITES.items():
        m = (surveys == "ATLAS") & np.char.endswith(names.astype(str), code)
        if m.any():
            g = moon_geometry(mjd[m], site_location(lon, rc, rs))
            sep[m], moon_alt[m], target_alt[m] = g["sep"], g["moon_alt"], g["target_alt"]
    asas = surveys == "ASAS-SN"
    site_seps = np.array([moon_geometry(mjd[asas], site_location(lon, rc, rs))["sep"]
                          for label, lon, rc, rs in ASASSN_SITES.values()])
    sep_site_min[asas], sep_site_max[asas] = site_seps.min(axis=0), site_seps.max(axis=0)
    atlas = surveys == "ATLAS"
    moon = {"method": {"ATLAS": "topocentric Moon at the MPC site of each unit (astropy get_body, builtin ephemeris)",
                       "ASAS-SN": "geocentric Moon; columns sep_site_min/max give the range over the four ASAS-SN sites",
                       "NMW": "geocentric Moon (informational, not used in cuts)",
                       "illuminated_fraction": "geocentric, (1 + cos phase angle)/2",
                       "sites": {"ATLAS": {k: [v[0], v[1], v[2], v[3]] for k, v in ATLAS_SITES.items()},
                                 "ASAS-SN": {k: [v[0], v[1], v[2], v[3]] for k, v in ASASSN_SITES.items()}}},
            "max_abs_topocentric_minus_geocentric_ATLAS_deg": float(np.nanmax(abs(sep[atlas] - sep_geo[atlas]))),
            "max_abs_site_minus_geocentric_ASAS-SN_deg": float(np.nanmax(np.abs(site_seps - sep_geo[asas]))),
            "counts": {}}
    selections = {
        "ii_ATLAS_moon_sep_lt_30": atlas & (sep < 30),
        "iii_ATLAS_ASASSN_moon_sep_lt_60_illum_gt_0.5": (atlas | asas) & (sep < 60) & (illum > .5),
        "iii_ATLAS_only_moon_sep_lt_60_illum_gt_0.5": atlas & (sep < 60) & (illum > .5),
    }
    selections["iv_union_ii_iii"] = selections["ii_ATLAS_moon_sep_lt_30"] | selections["iii_ATLAS_ASASSN_moon_sep_lt_60_illum_gt_0.5"]
    selections["iv_union_ii_iii_ATLAS_only"] = selections["ii_ATLAS_moon_sep_lt_30"] | selections["iii_ATLAS_only_moon_sep_lt_60_illum_gt_0.5"]
    ambiguous = asas & (illum > .5) & (sep_site_min < 60) & (sep_site_max >= 60)
    moon["ASAS-SN_points_whose_cut_iii_membership_depends_on_site"] = int(ambiguous.sum())
    for key, m in selections.items():
        moon["counts"][key] = {s: int((m & (surveys == s)).sum()) for s in ("ATLAS", "ASAS-SN")}
        moon["counts"][key]["delta_chi2_of_points_in_full_fit"] = float(dchi2[m].sum())
        moon["counts"][key]["moon_below_horizon_ATLAS"] = int((m & atlas & (moon_alt < 0)).sum())

    nights = []
    for k in np.unique(day):
        m = day == k
        series = {}
        for n in np.unique(names[m]):
            mm_ = m & (names == n)
            series[n] = {"n": int(mm_.sum()), "delta_chi2": float(dchi2[mm_].sum()),
                         "moon_sep_deg_min_max": [float(sep[mm_].min()), float(sep[mm_].max())],
                         "moon_illum": float(illum[mm_].mean()),
                         "moon_alt_deg_min_max": ([float(np.nanmin(moon_alt[mm_])), float(np.nanmax(moon_alt[mm_]))]
                                                  if np.isfinite(moon_alt[mm_]).any() else None)}
        nights.append({"utc_date_mjd": int(k), "utc_date": utc_date(k), "t_minus_t0_days": float(np.mean(hjd[m]) - described[best_key]["t0_HJD_TDB"]),
                       "n": int(m.sum()), "delta_chi2": float(dchi2[m].sum()), "series": series})
    nights.sort(key=lambda z: -abs(z["delta_chi2"]))
    per["by_utc_date_sorted_by_abs"] = nights
    top = max(nights, key=lambda z: z["delta_chi2"])
    per["largest_positive_night"] = {"utc_date_mjd": top["utc_date_mjd"], "utc_date": top["utc_date"],
                                     "delta_chi2": top["delta_chi2"], "share_of_total": top["delta_chi2"]/dchi2.sum()}
    order = np.argsort(hjd)
    cumulative = np.cumsum(dchi2[order])
    t0_best = described[best_key]["t0_HJD_TDB"]
    per["cumulative_at_t_minus_t0"] = {f"{dt:+g}": float(cumulative[hjd[order] <= t0_best + dt][-1]
                                                       if (hjd[order] <= t0_best + dt).any() else 0.)
                                       for dt in (-100, -60, -40, -30, -25, -20, -15, -10, -5, 0, 5, 10, 20, 30, 40, 60, 100, 200)}
    per["cumulative_curve"] = {"hjd_tdb": hjd[order], "mjd_utc": mjd[order], "series": names[order],
                               "delta_chi2": dchi2[order], "cumulative": cumulative}
    per["points"] = [{"series": n, "input_line": int(line), "mjd_utc": float(t), "hjd_tdb": float(h),
                      "utc_date_mjd": int(k), "norm_resid_PSPL": float(a), "norm_resid_parallax": float(b),
                      "delta_chi2": float(c), "moon_sep_deg": float(s_), "moon_sep_geocentric_deg": float(g_),
                      "moon_illum": float(i_), "moon_alt_deg": float(ma), "target_alt_deg": float(ta),
                      "moon_sep_ASASSN_sites_min_max_deg": [float(lo), float(hi)]}
                     for n, line, t, h, k, a, b, c, s_, g_, i_, ma, ta, lo, hi in zip(
                         names, np.concatenate([d.line for d in cleaned]), mjd, hjd, day, r0, r1, dchi2, sep,
                         sep_geo, illum, moon_alt, target_alt, sep_site_min, sep_site_max)]
    result["b_per_point"] = per
    result["c_moon"] = moon
    print(f"(b, c) done {time.time()-clock:.0f} s", flush=True)

    # (d) Refits after exclusions (errors and mask fixed).
    warm = {}
    for (s, q), sol in branches.items():
        warm.setdefault(s, []).append(sol.x)
    scan = np.round(np.arange(-.30, .7001, .02), 4)
    tests = {"i_dominant_utc_night_" + top["utc_date"]: day == top["utc_date_mjd"]}
    tests.update(selections)
    tests["ref_without_ATLAS_o_04a"] = names == "ATLAS o 04a"
    tests["ref_ATLAS_only"] = surveys != "ATLAS"
    tests["ref_ASASSN_only"] = surveys != "ASAS-SN"
    exclusion = {}
    for key, remove in tests.items():
        summary, _, _, _ = analyse_selection(cleaned, ~remove, direction, pspl.x, warm, scan)
        summary["removed_by_survey"] = {s: int((remove & (surveys == s)).sum()) for s in np.unique(surveys)}
        summary["removed_delta_chi2_in_full_fit"] = float(dchi2[remove].sum())
        exclusion[key] = summary
        b = summary["branches"][summary["best_branch"]]
        print(f"(d) {key}: removed {summary['n_removed']}, dchi2 {b['delta_chi2_vs_PSPL']:.3f}, "
              f"pi_par {b['pi_E_par']:.4f}, pi_perp {b['pi_E_perp']:.4f}", flush=True)
    result["d_exclusions"] = exclusion

    if not args.skip_jackknife:
        jack = []
        for k in np.unique(day):
            summary, _, _, _ = analyse_selection(cleaned, day != k, direction, pspl.x, warm, scan,
                                                 profile_par=False, grid=False)
            b = summary["branches"][summary["best_branch"]]
            jack.append({"utc_date_mjd": int(k), "utc_date": utc_date(k), "n_removed": summary["n_removed"],
                         "delta_chi2": b["delta_chi2_vs_PSPL"], "pi_E_par": b["pi_E_par"], "pi_E_perp": b["pi_E_perp"],
                         "best_branch": summary["best_branch"]})
        jack.sort(key=lambda z: z["delta_chi2"])
        result["d_night_jackknife"] = {
            "n_nights": len(jack), "lowest_10": jack[:10], "highest_3": jack[-3:],
            "pi_E_par_range": [min(j["pi_E_par"] for j in jack), max(j["pi_E_par"] for j in jack)],
            "delta_chi2_range": [jack[0]["delta_chi2"], jack[-1]["delta_chi2"]], "all": jack}
        print(f"jackknife done {time.time()-clock:.0f} s", flush=True)

    # (e) Shifts of the point-lens parameters.
    shifts = {}
    base = {"t0": REFERENCE_HJD + float(pspl_first.x[0]), "u0": float(np.exp(pspl_first.x[1])),
            "tE": float(np.exp(pspl_first.x[2]))}
    for key, v in described.items():
        shifts[key] = {"delta_t0_days": v["t0_HJD_TDB"] - base["t0"], "delta_abs_u0": abs(v["u0_signed"]) - base["u0"],
                       "delta_tE_days": v["tE_days"] - base["tE"],
                       "delta_Amax": v["Amax_PSPL_formula"] - (base["u0"]**2 + 2)/(base["u0"]*np.sqrt(base["u0"]**2 + 4))}
    boot = saved.get("bootstrap", {}).get("percentiles_16_50_84_columns_t0_HJD_TDB_u0_tE_days")
    if boot:
        boot = np.array(boot)
        best = np.array([base["t0"], base["u0"], base["tE"]])
        shifts["bootstrap_interval_minus_plus_from_saved_fit"] = {
            name: [float(best[i] - boot[0, i]), float(boot[2, i] - best[i])] for i, name in enumerate(("t0", "u0", "tE"))}
    shifts["PSPL"] = base
    result["e_parameter_shifts"] = shifts
    result["runtime_s"] = time.time() - clock

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/"parallax_diagnostics.json").write_text(json.dumps(clean(result), indent=1) + "\n")
    (args.output_dir/"parallax_diagnostics.md").write_text(markdown(result))
    print(f"Wrote {args.output_dir/'parallax_diagnostics.json'} and .md ({time.time()-clock:.0f} s)", flush=True)


def fmt_interval(iv):
    lo = "unbounded" if iv["lower"] is None else f"{iv['lower']:.4f}"
    hi = "unbounded" if iv["upper"] is None else f"{iv['upper']:.4f}"
    return f"[{lo}, {hi}]"


def markdown(r):
    d, a, b, c = r["direction"], r["a_parallax"], r["b_per_point"], r["c_moon"]
    p = a["profiles"]
    rep = r["reproduction"]
    lines = ["# Annual-parallax diagnostics for TCP J19324367-2239307", "",
             "Generated by `check_parallax_diagnostics.py` (all numbers below are copied from "
             "`parallax_diagnostics.json`). Data, error scales, 5-sigma mask, flux constraints and time system "
             "are those of `fit_microlensing.py`; geocentric annual parallax with t_0,par = 2461135.5 HJD_TDB. "
             "Errors and the mask are held fixed in all subset fits.", "",
             "## Reproduction", "",
             f"- PSPL chi2 = {rep['PSPL_chi2_Problem_fit']:.6f} (saved {rep.get('saved_fit_results', {}).get('PSPL_chi2')}).",
             f"- Parallax via Problem.fit, u0 > 0: chi2 = {rep['parallax_Problem_fit_u0_sign_+1']['chi2']:.6f}, "
             f"Delta chi2 = {rep['parallax_Problem_fit_u0_sign_+1']['delta_chi2_vs_PSPL']:.6f}, "
             f"pi_E,N = {rep['parallax_Problem_fit_u0_sign_+1']['pi_E_N']:.6f}, pi_E,E = {rep['parallax_Problem_fit_u0_sign_+1']['pi_E_E']:.6f}.",
             f"- Parallax via Problem.fit, u0 < 0: chi2 = {rep['parallax_Problem_fit_u0_sign_-1']['chi2']:.6f}, "
             f"Delta chi2 = {rep['parallax_Problem_fit_u0_sign_-1']['delta_chi2_vs_PSPL']:.6f}, "
             f"pi_E,N = {rep['parallax_Problem_fit_u0_sign_-1']['pi_E_N']:.6f}, pi_E,E = {rep['parallax_Problem_fit_u0_sign_-1']['pi_E_E']:.6f}.",
             f"- Cleaned data identical to saved fitted_photometry.csv: {rep.get('cleaned_data_identical_to_saved_fitted_photometry')}.", "",
             "## (a) Constrained direction and parallax branches", "",
             f"Constrained direction: projected Earth->Sun direction at t_0,par, position angle "
             f"{d['position_angle_deg_N_through_E']:.3f} deg (N through E); MulensModel's offset acceleration points to "
             f"{d['mulensmodel_offset_acceleration_position_angle_deg']:.3f} deg; the ecliptic runs at PA "
             f"{d['ecliptic_position_angle_at_target_deg']:.3f} deg at the target (ecliptic latitude "
             f"{d['target_ecliptic_lon_lat_deg'][1]:.3f} deg). Sun-target elongation {d['sun_target_elongation_deg']:.2f} deg, "
             f"projected Sun offset {d['projected_sun_offset_au']:.4f} au.", "",
             "| branch | chi2 | Delta chi2 | pi_E,N | pi_E,E | pi_E,par | pi_E,perp | t0 (HJD_TDB) | u0 | tE (d) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in a["branches"].items():
        lines.append(f"| {k} | {v['chi2']:.6f} | {v['delta_chi2_vs_PSPL']:.6f} | {v['pi_E_N']:.5f} | {v['pi_E_E']:.5f} | "
                     f"{v['pi_E_par']:.5f} | {v['pi_E_perp']:.5f} | {v['t0_HJD_TDB']:.5f} | {v['u0_signed']:+.6f} | {v['tE_days']:.4f} |")
    lc = a["local_covariance_at_best"]
    lines += ["", f"Best branch: {a['best_branch']}. Local (Jacobian) errors at the best fit: sigma(pi_E,par) = "
              f"{lc['sigma_pi_E_par']:.4f}, sigma(pi_E,perp) = {lc['sigma_pi_E_perp']:.4f}; best-constrained direction "
              f"PA = {lc['best_constrained_direction_position_angle_deg']:.2f} deg (mod 180).", "",
              f"Profile likelihoods (minimum chi2 = {p['chi2_min']:.6f}; both u0 signs and all branches profiled):", "",
              f"- pi_E,par: Delta chi2 = 1 interval {fmt_interval(p['pi_E_par']['delta_chi2_1'])}; Delta chi2 = 4 "
              f"{fmt_interval(p['pi_E_par']['delta_chi2_4'])}; u0 > 0 only {fmt_interval(p['pi_E_par']['delta_chi2_1_u0_sign_+1_only'])}; "
              f"u0 < 0 only {fmt_interval(p['pi_E_par']['delta_chi2_1_u0_sign_-1_only'])}.",
              f"- pi_E,par = 0 (pi_E,perp free): Delta chi2 vs minimum = {p['pi_E_par_fixed_0']['delta_chi2_vs_min']:.4f} "
              f"(vs PSPL {p['pi_E_par_fixed_0']['delta_chi2_vs_PSPL']:.4f}).",
              f"- pi_E,perp: Delta chi2 = 1 interval {fmt_interval(p['pi_E_perp']['delta_chi2_1'])}; Delta chi2 = 4 "
              f"{fmt_interval(p['pi_E_perp']['delta_chi2_4'])} (scanned {p['pi_E_perp']['delta_chi2_1']['scanned_range']}).",
              f"- pi_E,perp fixed at 0: Delta chi2 vs PSPL = {p['pi_E_perp_fixed_0']['delta_chi2_vs_PSPL']:.4f} for one parameter, "
              f"pi_E,par = {p['pi_E_perp_fixed_0']['pi_E_par']:.4f}; {p['pi_E_perp_fixed_0']['delta_chi2_vs_min']:.4f} above the minimum.", "",
              "## (b) Where the Delta chi2 comes from (best branch)", "",
              f"Total {b['total']:.4f} = positive {b['positive_sum']:.4f} + negative {b['negative_sum']:.4f}. By survey: " +
              ", ".join(f"{k} {v:.4f}" for k, v in b["by_survey"].items()) + ".", "",
              "| series | n | Delta chi2 | (u0>0 paper solution) |", "|---|---|---|---|"]
    for k, v in b["by_series"].items():
        lines.append(f"| {k} | {v['n']} | {v['delta_chi2']:.4f} | {v['delta_chi2_paper_solution_u0+']:.4f} |")
    lines += ["", "Nights (UTC date = floor MJD_UTC) with the largest |Delta chi2|:", "",
              "| UTC date | MJD | t - t0 (d) | n | Delta chi2 | series: n, Delta chi2, Moon sep (deg), illum, Moon alt (deg) |",
              "|---|---|---|---|---|---|"]
    for n in b["by_utc_date_sorted_by_abs"][:12]:
        parts = []
        for s, v in n["series"].items():
            alt = "" if v["moon_alt_deg_min_max"] is None else f", alt {v['moon_alt_deg_min_max'][0]:.0f}..{v['moon_alt_deg_min_max'][1]:.0f}"
            parts.append(f"{s}: {v['n']}, {v['delta_chi2']:+.3f}, {v['moon_sep_deg_min_max'][0]:.1f}-{v['moon_sep_deg_min_max'][1]:.1f}, {v['moon_illum']:.2f}{alt}")
        lines.append(f"| {n['utc_date']} | {n['utc_date_mjd']} | {n['t_minus_t0_days']:+.1f} | {n['n']} | {n['delta_chi2']:+.4f} | {'; '.join(parts)} |")
    lines += ["", "Cumulative Delta chi2 (time-ordered) at t - t0: " +
              ", ".join(f"{k} d: {v:.3f}" for k, v in b["cumulative_at_t_minus_t0"].items()) + ".", "",
              "## (c) Moon geometry", "",
              f"ATLAS: topocentric at the MPC sites; ASAS-SN and NMW: geocentric. Largest topocentric-geocentric difference "
              f"for ATLAS points {c['max_abs_topocentric_minus_geocentric_ATLAS_deg']:.3f} deg; for ASAS-SN the four possible "
              f"sites differ from geocentric by up to {c['max_abs_site_minus_geocentric_ASAS-SN_deg']:.3f} deg, and "
              f"{c['ASAS-SN_points_whose_cut_iii_membership_depends_on_site']} ASAS-SN points change cut (iii) membership "
              "depending on the site.", "", "| selection | ATLAS | ASAS-SN | Delta chi2 carried in full fit | ATLAS with Moon below horizon |",
              "|---|---|---|---|---|"]
    for k, v in c["counts"].items():
        lines.append(f"| {k} | {v['ATLAS']} | {v['ASAS-SN']} | {v['delta_chi2_of_points_in_full_fit']:.4f} | {v['moon_below_horizon_ATLAS']} |")
    lines += ["", "## (d) Refits after exclusions (errors and mask fixed)", "",
              "| test | removed | Delta chi2 u0>0 | Delta chi2 u0<0 | best pi_E,par | best pi_E,perp | pi_E,par Delta chi2=1 | Delta chi2 at pi_E,par=0 |",
              "|---|---|---|---|---|---|---|---|"]
    for k, v in r["d_exclusions"].items():
        bb = v["branches"][v["best_branch"]]
        pp = v["pi_E_par_profile"]
        lines.append(f"| {k} | {v['n_removed']} | {v['best_by_u0_sign']['1']['delta_chi2_vs_PSPL']:.4f} | "
                     f"{v['best_by_u0_sign']['-1']['delta_chi2_vs_PSPL']:.4f} | {bb['pi_E_par']:.4f} | {bb['pi_E_perp']:.4f} | "
                     f"{fmt_interval(pp['delta_chi2_1'])} | {pp['delta_chi2_pi_E_par_0_vs_min']:.4f} |")
    if "d_night_jackknife" in r:
        j = r["d_night_jackknife"]
        lines += ["", f"Leave-one-UTC-night-out jackknife over {j['n_nights']} nights: Delta chi2 ranges "
                  f"{j['delta_chi2_range'][0]:.4f}-{j['delta_chi2_range'][1]:.4f}, best pi_E,par "
                  f"{j['pi_E_par_range'][0]:.4f}-{j['pi_E_par_range'][1]:.4f}. Lowest Delta chi2 after removing: " +
                  "; ".join(f"{x['utc_date']} ({x['n_removed']} pts) {x['delta_chi2']:.3f}" for x in j["lowest_10"][:6]) + "."]
    e = r["e_parameter_shifts"]
    lines += ["", "## (e) Point-lens parameter shifts caused by the parallax terms", "",
              "| branch | Delta t0 (d) | Delta abs(u0) | Delta tE (d) | Delta Amax |", "|---|---|---|---|---|"]
    for k, v in e.items():
        if k.startswith("u0"):
            lines.append(f"| {k} | {v['delta_t0_days']:+.5f} | {v['delta_abs_u0']:+.6f} | {v['delta_tE_days']:+.4f} | {v['delta_Amax']:+.4f} |")
    if "bootstrap_interval_minus_plus_from_saved_fit" in e:
        lines += ["", "Night-bootstrap intervals of the PSPL fit (minus, plus): " +
                  ", ".join(f"{k} {v[0]:.4f}/{v[1]:.4f}" for k, v in e["bootstrap_interval_minus_plus_from_saved_fit"].items()) + "."]
    lines += ["", "## Caveats", "",
              "- Error scales and the 5-sigma mask come from the full-data robust fit and are not re-derived in subset fits.",
              "- ASAS-SN Moon separations are geocentric (camera-to-site mapping not used); NMW is not cut.",
              "- Profile intervals assume the rescaled errors are correct and Gaussian; they ignore night-correlated systematics.",
              ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
