#!/usr/bin/env python3
"""Reproducible preliminary blended microlensing fit; see MODEL_REPORT.md.

Run with python fit_microlensing.py. Uses MulensModel for magnification,
SciPy for optimization, and a night-block bootstrap for conditional uncertainty.
The input photometry is never modified. All exclusions are exported for review.
"""

import argparse
import csv
from dataclasses import dataclass, replace
from importlib.metadata import version
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/microlens-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
import astropy.units as units
from astropy.constants import c as SPEED_OF_LIGHT
from astropy.coordinates import SkyCoord, get_body_barycentric
from astropy.time import Time
from astropy.utils import iers
import MulensModel as mm
from scipy.optimize import least_squares

from plot_lightcurve import (JD_AXIS_LABEL, PUBLICATION_STYLE,
                            fractional_utc_to_mjd, mjd_to_plot_jd)

iers.conf.auto_download = False
ROOT = Path(__file__).resolve().parent
REFERENCE_HJD = 2461135.5
COORDS = SkyCoord(293.18203794792 * units.deg, -22.65921630953 * units.deg)
COLORS = {"ASAS-SN g": "#2864b4", "ATLAS o": "#d77b14",
          "ATLAS c": "#168b85", "NMW": "#a52b82"}
# ZTF is shown in the lightcurve figure as an independent check and is not fitted.  Its public data
# release (DR24) ends in 2025, so for 2026 only the five r-band alert magnitudes of March 22-30 exist;
# with no point at the peak or on the decline they cannot fix a source and a blend flux of their own.
# The curve drawn for them is a prediction: the fitted magnification, the r baseline of 2018-2025 and
# the share of the magnified star measured in the ATLAS bands (Section 3.1 of the paper).
ZTF_ALERTS = ROOT / "archival_photometry/dl/alerce_detections/body"
ZTF_RELEASE = ROOT / "archival_photometry/dl/ztf_dr24/body"
ZTF_SOURCE_FRACTION = 0.64

# Figure 1 of the paper (model_lightcurve.*) in the style of Figures 3 and 4 (gaia_epoch_images/scripts/
# make_fig_gaia_pair.py, gaia_microlensing_catalogs/plot_gaia_comparison_dr3dr4.py), drawn at its printed
# size (width=0.86\textwidth) so that its 8.5-pt lettering matches Figure 3.  COLORS and PUBLICATION_STYLE
# remain those of the diagnostic plots model_flux_residuals.* and bootstrap_degeneracy.*.
LC_FIGSIZE = (6.1, 3.4)
LC_STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42,
            "font.size": 8.5, "axes.labelsize": "medium", "xtick.labelsize": "medium",
            "ytick.labelsize": "medium", "axes.linewidth": 0.7, "xtick.minor.visible": False,
            "ytick.minor.visible": False}
INK, SLATE, RUST = "#191919", "#354f67", "#af421e"     # the colours of Figures 3 and 4
# Legend label and marker of each series, in legend order; its model curve has the colour of its points.
LC_SERIES = {
    "ASAS-SN g": ("ASAS-SN $g$", dict(marker="o", ms=2.7, color=SLATE, mec="white", mew=0.35)),
    "ATLAS c": ("ATLAS $c$", dict(marker="o", ms=2.7, color="#2f9e8f", mec="white", mew=0.35)),
    "ATLAS o": ("ATLAS $o$", dict(marker="o", ms=2.7, color=RUST, mec="white", mew=0.35)),
    "NMW": ("NMW-TexasTech\n(unfiltered, $V$ zero-point)",
            dict(marker="D", ms=3.0, color="#b38a24", mec="#7a5f1a", mew=0.6)),
    "ZTF": ("ZTF $r$ (not fitted)", dict(marker="s", ms=3.8, color=INK, mec="white", mew=0.5)),
}
LC_CURVE, LC_ZTF_CURVE = dict(ls="-", lw=1.2), dict(ls="--", lw=1.0)
# The dashes of the ZTF legend handle (15.2 pt long) are shifted so that one lies whole under the square.
LC_ZTF_HANDLE = dict(LC_ZTF_CURVE, ls=(4.85, (3.7, 1.6)))
LC_BAR_ALPHA = 0.7      # survey error bars; the long NMW-TexasTech bars are opaque, as in Figure 3


@dataclass
class Dataset:
    name: str
    band: str
    mjd: np.ndarray
    hjd: np.ndarray
    flux: np.ndarray
    quoted_error: np.ndarray
    error: np.ndarray
    line: np.ndarray

    def subset(self, index):
        return replace(self, **{key: getattr(self, key)[index] for key in
                       ("mjd", "hjd", "flux", "quoted_error", "error", "line")})


def heliocentric_jd(mjd):
    """Common HJD_TDB from UTC MJD, using a geocentric observer and builtin ephemeris."""
    t = Time(mjd, format="mjd", scale="utc")
    # An observer at Earth's center needs no Earth-rotation/IERS table.
    earth_sun = get_body_barycentric("earth", t.tdb) - get_body_barycentric("sun", t.tdb)
    delay = (earth_sun.xyz * COORDS.icrs.cartesian.xyz[:, None]).sum(axis=0) / SPEED_OF_LIGHT
    return t.tdb.jd + delay.to_value(units.day)


def hjd_to_utc_mjd(hjd):
    guess = hjd - 2400000.5
    for _ in range(3):
        guess += hjd - float(heliocentric_jd([guess])[0])
    return guess


def load_data(data_dir, atlas_start, atlas_floor):
    groups, rejected = {}, []

    def add(name, band, line, t, flux, error):
        groups.setdefault((name, band), []).append((t, flux, error, line))

    with (data_dir / "export.csv").open(newline="") as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            t = fractional_utc_to_mjd(row["UT Date"])
            f, e = float(row["flux(mJy)"]), float(row["flux_err"])
            if not np.isfinite(t + f + e) or e <= 0 or (f == 99.99 and e == 99.99):
                rejected.append(["export.csv", line, t, "invalid/sentinel flux"])
                continue
            if f <= 0:
                rejected.append(["export.csv", line, t, "nonpositive measured flux"])
                continue
            band = "ASAS-SN " + row["Filter"].strip()
            add(band + " " + row["Camera"], band, line, t, f, e)

    atlas = np.genfromtxt(data_dir / "atlas.txt", names=True, dtype=None, encoding="utf-8")
    historic = {}
    for line, row in enumerate(atlas, 2):
        t, f, e = float(row["MJD"]), float(row["uJy"]) / 1000, float(row["duJy"]) / 1000
        band = "ATLAS " + row["F"]
        name = band + " " + row["Obs"][:3]
        if row["F"] not in ("o", "c"):
            rejected.append(["atlas.txt", line, t, "filter outside o/c"])
            continue
        if t < atlas_start:
            rejected.append(["atlas.txt", line, t, "outside fitted ATLAS season"])
            if np.isfinite(f + e) and e > 0 and row["err"] == 0 and row["mag5sig"] > 0:
                historic.setdefault(name, []).append(f)
            continue
        if (not np.isfinite(t + f + e) or e <= 0 or row["err"] != 0
                or row["mag5sig"] <= 0):
            rejected.append(["atlas.txt", line, t, "invalid flux/error/flag or nonsensical mag5sig"])
            continue
        if f <= 0:
            rejected.append(["atlas.txt", line, t, "nonpositive measured flux"])
            continue
        # Positive low-S/N flux estimates are retained. No chi/N selection.
        add(name, band, line, t, f, e)

    for line, (jd, mag, error) in enumerate(np.loadtxt(data_dir / "nmw.txt", ndmin=2), 1):
        if not np.isfinite(jd + mag + error) or error <= 0:
            rejected.append(["nmw.txt", line, jd - 2400000.5, "invalid magnitude/error"])
            continue
        # NMW is unfiltered with a V zero-point, not standard V-band photometry.
        # Fit its own relative source/blend fluxes, with 1 at reported mag 16.
        flux = 10 ** (-0.4 * (mag - 16))
        add("NMW", "NMW", line, jd - 2400000.5, flux, flux * error * np.log(10) / 2.5)

    data = []
    for (name, band), rows in sorted(groups.items()):
        t, f, e, line = np.asarray(rows).T
        order = np.argsort(t)
        t, f, e, line = t[order], f[order], e[order], line[order].astype(int)
        floor = atlas_floor * np.maximum(abs(f), max(0, np.median(f))) if band.startswith("ATLAS") else 0
        data.append(Dataset(name, band, t, heliocentric_jd(t), f, e, np.hypot(e, floor), line))
    history = {name: {"n": len(f), "median_mJy": float(np.median(f)),
               "mad_mJy": float(1.4826 * np.median(abs(np.asarray(f) - np.median(f))))}
               for name, f in historic.items()}
    return data, rejected, history


def load_ztf_check():
    """ZTF r-band alert magnitudes of the event and the median r magnitude before it."""
    alerts = sorted((row for row in json.loads(ZTF_ALERTS.read_text()) if row["fid"] == 2),
                    key=lambda row: row["mjd"])
    mjd = np.array([row["mjd"] for row in alerts])
    # magpsf_corr is the total brightness: the reference-image flux plus the flux of the difference image.
    mag = np.array([row["magpsf_corr"] for row in alerts])
    error = np.array([row["sigmapsf_corr"] for row in alerts])
    with ZTF_RELEASE.open(newline="") as stream:
        baseline = [float(row["mag"]) for row in csv.DictReader(stream)
                    if row["filtercode"] == "zr" and int(row["catflags"]) == 0]
    return mjd, mag, error, float(np.median(baseline)), len(baseline)


def ztf_prediction(magnification, baseline):
    """Predicted r magnitude for the share of the magnified star measured in the ATLAS bands."""
    return baseline - 2.5 * np.log10(ZTF_SOURCE_FRACTION * magnification + 1 - ZTF_SOURCE_FRACTION)


class Problem:
    """Profile independent source and blend fluxes at each lens geometry."""

    def __init__(self, data, kind="pspl", positive_blend=True, u0_sign=1):
        self.data, self.kind, self.positive_blend = data, kind, positive_blend
        self.u0_sign = u0_sign
        self.time = np.concatenate([d.hjd for d in data])
        self.flux = np.concatenate([d.flux for d in data])
        self.error = np.concatenate([d.error for d in data])
        self.group = np.repeat(np.arange(len(data)), [len(d.flux) for d in data])
        params = {"t_0": REFERENCE_HJD, "u_0": .1, "t_E": 30.}
        if kind == "parallax":
            params.update(pi_E_N=0., pi_E_E=0., t_0_par=REFERENCE_HJD)
        if kind == "finite_source":
            params["rho"] = .01
        self.model = mm.Model(params, coords=COORDS)
        self.model.parallax(earth_orbital=kind == "parallax", satellite=False, topocentric=False)
        if kind == "finite_source":
            self.model.set_magnification_methods([
                self.time.min() - 100, "finite_source_uniform_Lee09", self.time.max() + 100])
        self.last_parameters = None

    def magnification(self, p):
        key = tuple(p)
        if key != self.last_parameters:
            self.model.parameters.t_0 = REFERENCE_HJD + p[0]
            self.model.parameters.u_0 = self.u0_sign*np.exp(p[1])
            self.model.parameters.t_E = np.exp(p[2])
            if self.kind == "parallax":
                self.model.parameters.pi_E_N, self.model.parameters.pi_E_E = p[3:5]
            if self.kind == "finite_source":
                self.model.parameters.rho = np.exp(p[3])
            self.last_magnification = self.model.get_magnification(self.time)
            self.last_parameters = key
        return self.last_magnification

    def flux_fit(self, a):
        w, g = 1 / self.error ** 2, self.group
        # Work with A-1 to reduce cancellation in weakly magnified baselines.
        x = a - 1
        sw = np.bincount(g, w)
        sx, sxx = np.bincount(g, w*x), np.bincount(g, w*x*x)
        sy, sxy = np.bincount(g, w*self.flux), np.bincount(g, w*x*self.flux)
        determinant = sxx - sx*sx/sw
        fs = np.divide(sxy - sx*sy/sw, determinant, out=np.zeros_like(sw), where=determinant > 1e-18)
        fb = (sy - sx*fs)/sw - fs
        invalid = (fs < 0) | ((fb < 0) if self.positive_blend else False)
        # The constrained 2-D quadratic minimum lies on one of these boundaries.
        for i in np.flatnonzero(invalid):
            sel = g == i
            candidates = [(0., max(0., sy[i]/sw[i])),
                          (max(0., np.sum(w[sel]*a[sel]*self.flux[sel]) /
                           np.sum(w[sel]*a[sel]**2)), 0.)]
            fs[i], fb[i] = min(candidates, key=lambda v: np.sum(
                w[sel]*(self.flux[sel] - v[0]*a[sel] - v[1])**2))
        return fs, fb

    def residual(self, p):
        a = self.magnification(p)
        fs, fb = self.flux_fit(a)
        return (self.flux - fs[self.group]*a - fb[self.group])/self.error

    def fit(self, start=None, multistart=True):
        start = np.array([-.8, np.log(.1), np.log(30.)]) if start is None else np.array(start)
        lo, hi = [-15, np.log(.001), np.log(1)], [15, np.log(2), np.log(1000)]
        starts = [start]
        if self.kind == "pspl" and multistart:
            starts += [np.array([-.8, np.log(u), np.log(te)]) for u, te in [(.03, 80), (.3, 15)]]
        if self.kind == "parallax":
            lo += [-5, -5]
            hi += [5, 5]
            starts = [np.r_[start[:3], n, e] for n, e in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]]
        if self.kind == "finite_source":
            lo += [np.log(1e-5)]
            hi += [np.log(.5)]
            starts = [np.r_[start[:3], np.log(rho)] for rho in [.001, .03, .1]]
        solutions = [least_squares(self.residual, p, bounds=(lo, hi), max_nfev=400,
                     ftol=1e-9, xtol=1e-9, gtol=1e-7) for p in starts]
        good = [sol for sol in solutions if sol.success and np.all(np.isfinite(sol.fun))]
        if not good:
            raise RuntimeError(f"{self.kind} optimization did not converge")
        best = min(good, key=lambda sol: np.sum(sol.fun**2))
        return best

    def summarize(self, solution):
        p = solution.x
        a = self.magnification(p)
        fs, fb = self.flux_fit(a)
        residual = self.residual(p)
        result = {"kind": self.kind, "t0_HJD_TDB": REFERENCE_HJD + p[0],
                  "u0": float(np.exp(p[1])), "tE_days": float(np.exp(p[2])),
                  "chi2": float(np.sum(residual**2)), "n": len(residual),
                  "n_parameters_nominal": len(p) + 2*len(self.data), "datasets": {}}
        result["dof_nominal"] = result["n"] - result["n_parameters_nominal"]
        result["reduced_chi2"] = result["chi2"]/result["dof_nominal"]
        result["Amax_PSPL"] = float((result["u0"]**2+2)/(result["u0"]*np.sqrt(result["u0"]**2+4)))
        if self.kind == "parallax":
            result.update(pi_E_N=float(p[3]), pi_E_E=float(p[4]), t0_par_HJD_TDB=REFERENCE_HJD,
                          u0_signed=self.u0_sign*result["u0"])
        if self.kind == "finite_source":
            result["rho_uniform_source"] = float(np.exp(p[3]))
        for i, d in enumerate(self.data):
            result["datasets"][d.name] = {"n": len(d.flux), "band": d.band,
                "source_flux": float(fs[i]), "blend_flux": float(fb[i]),
                "source_fraction": float(fs[i]/(fs[i]+fb[i])),
                "flux_unit": "relative (mag 16 = 1)" if d.band == "NMW" else "mJy",
                "chi2": float(np.sum(residual[self.group == i]**2))}
        return result


def robust_prepare(data):
    """Three robust fits estimate per-instrument scatter; one logged 5-sigma cut."""
    problem = Problem(data)
    p = np.array([-.8, np.log(.1), np.log(30.)])
    fs, fb = problem.flux_fit(problem.magnification(p))
    initial = np.r_[p, np.maximum(fs, 1e-8), np.maximum(fb, 1e-8)]
    n = len(data)
    scale = np.ones(n)

    def residual(x):
        model = x[3:3+n][problem.group]*problem.magnification(x[:3]) + x[3+n:][problem.group]
        return (problem.flux-model)/(problem.error*scale[problem.group])

    bounds = ([-15, np.log(.001), np.log(1)] + [0.]*(2*n),
              [15, np.log(2), np.log(1000)] + [1e4]*(2*n))
    for iteration in range(3):
        sol = least_squares(residual, initial, bounds=bounds, loss="soft_l1", f_scale=2.,
                            max_nfev=700, ftol=1e-9, xtol=1e-9, x_scale="jac")
        if not sol.success:
            raise RuntimeError("Robust preparation did not converge: " + sol.message)
        initial = sol.x
        raw_residual = residual(initial)*scale[problem.group]
        for i in range(n):
            r = raw_residual[problem.group == i]
            scale[i] = max(1., 1.4826*np.median(abs(r-np.median(r))))
        print(f"Robust pass {iteration+1}: tE={np.exp(initial[2]):.3f} d", flush=True)
    r = residual(initial)
    cleaned, omitted = [], []
    for i, d in enumerate(data):
        rr = r[problem.group == i]
        keep = abs(rr) <= 5.
        for line, t, sig in zip(d.line[~keep], d.mjd[~keep], rr[~keep]):
            omitted.append([d.name, int(line), float(t), float(sig)])
        cleaned.append(replace(d.subset(keep), error=d.error[keep]*scale[i]))
    return cleaned, dict(zip([d.name for d in data], scale.tolist())), omitted, initial[:3]


def bootstrap(data, start, count, seed):
    """Resample global UTC-night blocks, preserving within-night survey correlations."""
    rng = np.random.default_rng(seed)
    nights = np.unique(np.concatenate([np.floor(d.mjd).astype(int) for d in data]))
    samples, failures = [], 0
    for k in range(count):
        drawn = rng.choice(nights, size=len(nights), replace=True)
        blocks = []
        for d in data:
            day = np.floor(d.mjd).astype(int)
            index = np.concatenate([np.flatnonzero(day == night) for night in drawn])
            if len(index):
                blocks.append(d.subset(index))
        try:
            sol = Problem(blocks).fit(start, multistart=False)
            samples.append([REFERENCE_HJD+sol.x[0], np.exp(sol.x[1]), np.exp(sol.x[2])])
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            failures += 1
        if (k+1) % 50 == 0:
            print(f"Night bootstrap {k+1}/{count}", flush=True)
    return np.asarray(samples).reshape(-1, 3), failures


def save_plots(output, data, result, p, samples):
    plt.rcParams.update(PUBLICATION_STYLE)
    grid_mjd = np.linspace(hjd_to_utc_mjd(result["t0_HJD_TDB"])-100,
                           hjd_to_utc_mjd(result["t0_HJD_TDB"])+165, 2500)
    grid_x = mjd_to_plot_jd(grid_mjd)
    grid_hjd = heliocentric_jd(grid_mjd)
    model = mm.Model({"t_0": result["t0_HJD_TDB"], "u_0": result["u0"], "t_E": result["tE_days"]})
    magnification = model.get_magnification(grid_hjd)
    fig, axes = plt.subplots(4, 2, figsize=(14, 12), sharex="col",
                             gridspec_kw={"width_ratios": [2.3, 1]})
    for row, band in enumerate(COLORS):
        for d in [d for d in data if d.band == band]:
            fit = result["datasets"][d.name]
            fs, fb = fit["source_flux"], fit["blend_flux"]
            predicted = fs*model.get_magnification(d.hjd)+fb
            axes[row, 0].errorbar(mjd_to_plot_jd(d.mjd), d.flux, d.error, fmt=".", ms=4,
                                  color=COLORS[band], alpha=.45, elinewidth=.6)
            covered = (grid_mjd >= d.mjd.min()) & (grid_mjd <= d.mjd.max())
            axes[row, 0].plot(grid_x[covered], (fs*magnification+fb)[covered],
                              color=COLORS[band], lw=.8, alpha=.7)
            axes[row, 1].scatter(mjd_to_plot_jd(d.mjd), (d.flux-predicted)/d.error,
                                 s=12, color=COLORS[band], alpha=.5)
        flux_label = ("NMW\nRelative flux" if band == "NMW"
                      else band + "\nFlux (mJy)")
        axes[row, 0].set_ylabel(flux_label)
        if band == "NMW":
            axes[row, 0].text(.98, .9, "Unfiltered, V zero-point",
                              transform=axes[row, 0].transAxes, ha="right", fontsize=16)
        axes[row, 1].axhline(0, color="0.4", lw=.8)
        axes[row, 1].set_ylim(-6, 6)
        for ax in axes[row]:
            ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    axes[0, 0].set_title("Point-lens flux models")
    axes[0, 1].set_title("Normalized residuals", fontsize=20)
    for ax in axes[-1]:
        ax.set_xlabel(JD_AXIS_LABEL, fontsize=19)
    axes[0, 0].set_xlim(grid_x.min(), grid_x.max())
    axes[0, 1].set_xlim(grid_x.min(), grid_x.max())
    axes[-1, 0].xaxis.set_major_locator(MultipleLocator(50))
    axes[-1, 1].xaxis.set_major_locator(MultipleLocator(100))
    fig.suptitle(f"TCP J19324367−2239307: tE = {result['tE_days']:.2f} d, |u0| = {result['u0']:.4f}")
    fig.tight_layout(rect=(0, .05, 1, .96))
    fig.text(.5, .015, "Independent camera/filter source and blend fluxes; empirical errors and one logged outlier pass.", ha="center", fontsize=15)
    for suffix in ("png", "pdf"):
        fig.savefig(output/f"model_flux_residuals.{suffix}", dpi=180)
    plt.close(fig)

    # Put each band's data on one fitted reference photometric system. This is
    # an affine display calibration, not a refit or an inter-band color correction.
    references = {"ASAS-SN g": "ASAS-SN g bi", "ATLAS o": "ATLAS o 02a",
                  "ATLAS c": "ATLAS c 02a", "NMW": "NMW"}
    metadata = {
        "model": "saved blended point-source/point-lens best fit",
        "time_axis": {"label": JD_AXIS_LABEL, "value": "MJD_UTC + 0.5",
                      "fit_time_system": "HJD_TDB (unchanged)"},
        "reference_datasets": references,
        "calibration": "F_ref = scale * F_camera + offset; scale = Fs_ref / Fs_camera; offset = Fb_ref - scale * Fb_camera",
        "error_propagation": "Both quoted and adopted flux uncertainties multiplied by abs(scale). Magnitude errors use the transformed adopted error / transformed flux. Calibration parameters held fixed; their covariance is not added to displayed error bars.",
        "point_selection": "Native flux > 0, native flux / quoted_error >= 3, and transformed flux > 0. The model fit retains all saved valid fluxes.",
        "model_curves": "One reference-camera Fs*A(t)+Fb curve per band across the complete displayed +/-100-day window; no magnification averaging.",
        "NMW": "Unfiltered with V zero-point; its independent relative flux has 1 at reported mag 16. It is not converted to standard V-band flux.",
        "datasets": {},
    }
    ztf_mjd, ztf_mag, ztf_error, ztf_baseline, ztf_n_baseline = load_ztf_check()
    ztf_model = ztf_prediction(model.get_magnification(heliocentric_jd(ztf_mjd)), ztf_baseline)
    metadata["ZTF_check"] = {
        "role": "Shown for comparison only; not fitted and without influence on any fitted parameter.",
        "points": "ALeRCE magpsf_corr and sigmapsf_corr of the r-band alerts of ZTF26aaoytwi",
        "baseline_r_mag": ztf_baseline, "baseline_measurements_DR24_2018_2025": ztf_n_baseline,
        "assumed_source_fraction": ZTF_SOURCE_FRACTION,
        "curve": "baseline - 2.5 log10(fs A(t) + 1 - fs) with the fitted A(t)",
        "mjd_utc": ztf_mjd.tolist(), "mag": ztf_mag.tolist(), "mag_error": ztf_error.tolist(),
        "observed_minus_predicted_mag": (ztf_mag - ztf_model).tolist(),
    }
    # The figure of the paper shows the ZTF points; the version without them is kept as well.
    # Drawing order: error bars, survey points, model curves (which the ~550 ASAS-SN points in the window
    # would otherwise hide), NMW-TexasTech points, ZTF prediction and points.
    with plt.rc_context(LC_STYLE):
        for with_ztf, stem in ((True, "model_lightcurve"), (False, "model_lightcurve_without_ZTF")):
            fig, ax = plt.subplots(figsize=LC_FIGSIZE)
            for band in COLORS:                 # this order fixes the key order of model_plot_metadata.json
                style = LC_SERIES[band][1]
                reference = result["datasets"][references[band]]
                zero = 16. if band == "NMW" else 16.4
                for d in [d for d in data if d.band == band]:
                    fit = result["datasets"][d.name]
                    if min(fit["source_flux"], reference["source_flux"]) <= 0:
                        raise ValueError(f"Cannot place {d.name} on a reference camera with nonpositive source flux")
                    scale = reference["source_flux"] / fit["source_flux"]
                    offset = reference["blend_flux"] - scale * fit["blend_flux"]
                    flux = scale*d.flux + offset
                    valid = (d.flux > 0) & (d.flux/d.quoted_error >= 3) & (flux > 0)
                    mag = zero-2.5*np.log10(flux[valid])
                    error = 2.5/np.log(10)*scale*d.error[valid]/flux[valid]
                    nmw = band == "NMW"
                    ax.errorbar(mjd_to_plot_jd(d.mjd[valid]), mag, error, ls="none", **style,
                                ecolor=to_rgba(style["color"], 1 if nmw else LC_BAR_ALPHA),
                                elinewidth=.6 if nmw else .5, zorder=3.5 if nmw else 3)
                    metadata["datasets"][d.name] = {
                        "reference_dataset": references[band], "scale": float(scale),
                        "offset": float(offset), "native_flux_unit": fit["flux_unit"],
                        "native_source_flux": fit["source_flux"], "native_blend_flux": fit["blend_flux"],
                        "reference_source_flux": reference["source_flux"],
                        "reference_blend_flux": reference["blend_flux"],
                        "retained_fit_measurements": len(d.flux),
                        "passes_magnitude_display_selection": int(valid.sum()),
                    }
                mf = reference["source_flux"]*magnification + reference["blend_flux"]
                ax.plot(grid_x, zero-2.5*np.log10(mf), color=style["color"], **LC_CURVE, zorder=3.2)
            if with_ztf:
                ax.plot(grid_x, ztf_prediction(magnification, ztf_baseline), color=INK, **LC_ZTF_CURVE, zorder=4)
                ax.errorbar(mjd_to_plot_jd(ztf_mjd), ztf_mag, ztf_error, ls="none", **LC_SERIES["ZTF"][1],
                            elinewidth=.6, zorder=5)
            for points in ax.containers:
                points[2][0].set_zorder(2)      # the error bars of all series lie below all points and curves
            center = float(mjd_to_plot_jd(hjd_to_utc_mjd(result["t0_HJD_TDB"])))
            ax.axvline(center, color="0.55", ls=":", lw=1, zorder=1)
            ax.set_xlim(center-100, center+100)
            ax.set_ylim(17.2, 12.7)
            ax.xaxis.set_major_locator(MultipleLocator(25))
            ax.yaxis.set_major_locator(MultipleLocator(.5))
            ax.ticklabel_format(axis="x", style="plain", useOffset=False)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.set_xlabel(JD_AXIS_LABEL)
            ax.set_ylabel("Magnitude")
            # Each legend entry shows the points of the series on its curve.
            keys = [key for key in LC_SERIES if with_ztf or key != "ZTF"]
            ax.legend([Line2D([], [], **(LC_ZTF_HANDLE if key == "ZTF" else LC_CURVE), **LC_SERIES[key][1])
                       for key in keys], [LC_SERIES[key][0] for key in keys], loc="upper left",
                      frameon=False, fontsize=7.6, handlelength=2.0, handletextpad=0.5, labelspacing=0.35,
                      borderaxespad=0.6)
            fig.tight_layout(pad=0.3)
            for suffix in ("png", "pdf"):
                fig.savefig(output/f"{stem}.{suffix}", dpi=300)
            plt.close(fig)
    (output/"model_plot_metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
    if len(samples):
        fig, ax = plt.subplots(figsize=(8, 6.5))
        ax.scatter(samples[:, 1], samples[:, 2], s=22, alpha=.5)
        ax.plot(result["u0"], result["tE_days"], "r*", ms=16, label="Fit to retained data")
        ax.set_xlabel(r"$|u_0|$ (Einstein-radius units)")
        ax.set_ylabel(r"$t_E$ (days)")
        ax.set_title("Night bootstrap: parameter correlation", fontsize=20)
        ax.legend()
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            fig.savefig(output/f"bootstrap_degeneracy.{suffix}", dpi=180)
        plt.close(fig)


def regenerate_saved_plots(output):
    """Rebuild figures from saved fit products without fitting or changing inference."""
    result = json.loads((output/"fit_results.json").read_text())["fit"]
    photometry = np.genfromtxt(output/"fitted_photometry.csv", delimiter=",", names=True,
                               dtype=None, encoding="utf-8", ndmin=1)
    data = []
    for name, item in result["datasets"].items():
        rows = photometry[photometry["dataset"] == name]
        if len(rows) != item["n"]:
            raise ValueError(f"Saved measurement count does not match fit for {name}")
        data.append(Dataset(name, item["band"], rows["mjd_utc"], rows["hjd_tdb"],
                            rows["flux"], rows["quoted_error"], rows["adopted_error"],
                            rows["input_line"]))
    samples = np.loadtxt(output/"bootstrap_samples.csv", delimiter=",", skiprows=1, ndmin=2)
    save_plots(output, data, result, None, samples)


def write_csv(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT/"lightcurves")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"model")
    parser.add_argument("--atlas-start-mjd", type=float, default=61000.)
    parser.add_argument("--atlas-floor", type=float, default=.01)
    parser.add_argument("--bootstrap", type=int, default=300)
    parser.add_argument("--seed", type=int, default=19324367)
    parser.add_argument("--higher-order", action="store_true", help="exploratory annual-parallax and uniform finite-source fits")
    parser.add_argument("--plots-only", action="store_true", help="regenerate figures from saved fit products without refitting")
    args = parser.parse_args()
    if args.bootstrap < 0 or args.atlas_floor < 0:
        parser.error("bootstrap and error floor must be nonnegative")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if args.plots_only:
        regenerate_saved_plots(output)
        print(f"Regenerated plots from saved fit products in {output}", flush=True)
        return
    data, rejected, history = load_data(args.data_dir, args.atlas_start_mjd, args.atlas_floor)
    print(f"Loaded {sum(len(d.flux) for d in data)} flux measurements in {len(data)} datasets", flush=True)
    cleaned, scales, clipped, robust_p = robust_prepare(data)
    problem = Problem(cleaned)
    sol = problem.fit(robust_p)
    result = problem.summarize(sol)
    result["t0_MJD_UTC"] = hjd_to_utc_mjd(result["t0_HJD_TDB"])
    result["t0_UTC"] = Time(result["t0_MJD_UTC"], format="mjd", scale="utc").isot
    covariance = np.linalg.pinv(sol.jac.T @ sol.jac)
    result["conditional_local_errors_t0_u0_tE"] = (np.sqrt(np.diag(covariance))*[1, result["u0"], result["tE_days"]]).tolist()
    result["conditional_correlation"] = (covariance/np.sqrt(np.outer(np.diag(covariance), np.diag(covariance)))).tolist()
    print(json.dumps({k: v for k, v in result.items() if k != "datasets"}, indent=2), flush=True)
    # Independent implementations must agree, including at high magnification.
    import VBMicrolensing
    vb = VBMicrolensing.VBMicrolensing()
    u_test = np.geomspace(.001, 20, 40)
    analytic = (u_test*u_test+2)/(u_test*np.sqrt(u_test*u_test+4))
    np.testing.assert_allclose([vb.PSPLMag(float(u)) for u in u_test], analytic, rtol=1e-12)
    a = problem.magnification(sol.x)
    u = np.hypot(result["u0"], (problem.time-result["t0_HJD_TDB"])/result["tE_days"])
    np.testing.assert_allclose(a, (u*u+2)/(u*np.sqrt(u*u+4)), rtol=1e-12)

    sensitivity = {}
    subsets = {"ASAS_only": [d for d in cleaned if d.band.startswith("ASAS")],
               "ATLAS_only": [d for d in cleaned if d.band.startswith("ATLAS")],
               "without_ATLAS_04a": [d for d in cleaned if not d.name.endswith("04a")]}
    for name, subset in subsets.items():
        check = Problem(subset)
        sensitivity[name] = check.summarize(check.fit(sol.x))
    check = Problem(cleaned, positive_blend=False)
    sensitivity["allow_negative_blend"] = check.summarize(check.fit(sol.x))
    sensitivity["robust_unclipped_geometry"] = {"t0_HJD_TDB": REFERENCE_HJD+robust_p[0],
                                              "u0": np.exp(robust_p[1]), "tE_days": np.exp(robust_p[2])}
    higher = {}
    if args.higher_order:
        for kind in ("parallax", "finite_source"):
            print(f"Exploratory {kind} fit", flush=True)
            check = Problem(cleaned, kind=kind)
            higher[kind] = check.summarize(check.fit(sol.x))
            higher[kind]["delta_chi2_vs_PSPL"] = result["chi2"]-higher[kind]["chi2"]
            print(json.dumps({k:v for k,v in higher[kind].items() if k != "datasets"}), flush=True)

    samples, failures = bootstrap(cleaned, sol.x, args.bootstrap, args.seed)
    boot = {"requested": args.bootstrap, "successful": len(samples), "failures": failures,
            "seed": args.seed, "method": "resample global UTC-night blocks with replacement; fixed errors and mask"}
    if len(samples):
        boot["percentiles_16_50_84_columns_t0_HJD_TDB_u0_tE_days"] = np.percentile(samples, [16,50,84], axis=0).tolist()
    results = {"fit": result, "bootstrap": boot, "error_scales": scales,
               "sensitivity": sensitivity, "higher_order_exploratory": higher,
               "historical_ATLAS_flux_summary": history,
               "settings": {"atlas_start_mjd": args.atlas_start_mjd, "atlas_floor": args.atlas_floor,
                            "flux_selection": "strictly positive measured flux; no additional S/N cut",
                            "time": "HJD_TDB calculated from UTC with builtin geocentric heliocentric correction",
                            "source_coords_deg": [COORDS.ra.deg, COORDS.dec.deg]},
               "versions": {p: version(p) for p in ["MulensModel", "VBMicrolensing", "numpy", "scipy", "astropy", "matplotlib"]}}
    (output/"fit_results.json").write_text(json.dumps(results, indent=2)+"\n")
    write_csv(output/"input_exclusions.csv", ["file", "line", "mjd_utc", "reason"], rejected)
    write_csv(output/"outlier_exclusions.csv", ["dataset", "input_line", "mjd_utc", "robust_scaled_residual"], clipped)
    write_csv(output/"bootstrap_samples.csv", ["t0_HJD_TDB", "u0", "tE_days"], samples)
    rows = []
    for d in cleaned:
        fit = result["datasets"][d.name]
        model = mm.Model({"t_0": result["t0_HJD_TDB"], "u_0": result["u0"], "t_E": result["tE_days"]})
        predicted = fit["source_flux"]*model.get_magnification(d.hjd)+fit["blend_flux"]
        rows.extend(zip([d.name]*len(d.flux), d.line, d.mjd, d.hjd, d.flux, d.quoted_error,
                        d.error, predicted, (d.flux-predicted)/d.error))
    write_csv(output/"fitted_photometry.csv", ["dataset", "input_line", "mjd_utc", "hjd_tdb",
              "flux", "quoted_error", "adopted_error", "model_flux", "normalized_residual"], rows)
    save_plots(output, cleaned, result, sol.x, samples)
    print(f"Saved model, diagnostics and audit tables in {output}", flush=True)


if __name__ == "__main__":
    main()
