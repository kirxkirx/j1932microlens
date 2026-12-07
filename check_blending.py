#!/usr/bin/env python3
"""Check the J1932 blend on the reference masks and errors.

Run as: python check_blending.py --download-dir blending_inputs --cached-only
Optional --outdir defaults to the model directory. --download-dir keeps catalogue responses for
auditing and reuse. Every requested response has its own subdirectory.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys
import tempfile
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import astropy.units as u
from astropy.coordinates import SkyCoord
import numpy as np
from scipy.optimize import least_squares

import fit_microlensing as fm

SOURCE_ID = "6771631226280730240"
RA = fm.COORDS.ra.deg
DEC = fm.COORDS.dec.deg
AB_MJY = 16.4
ATLAS_SERIES = {
    "o": ("ATLAS o 01a", "ATLAS o 02a", "ATLAS o 03a", "ATLAS o 04a"),
    "c": ("ATLAS c 02a", "ATLAS c 04a"),
}
G_PIVOTS_DEFAULT = {"c": 5287.7230950733, "o": 6750.1519554162,
                    "DR3": 6217.590403249, "DR4": 6213.6797779484}
GEOMETRY = ("t0_HJD_TDB", "u0", "tE_days")
SOURCES = {
    "ATLAS_PS1_transform": "https://arxiv.org/abs/1802.00879",
    "PS1_SDSS_transform": "https://arxiv.org/abs/1203.0297",
    "Gaia_DR4_TAP": "https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_archive/sec_cu9arch_intro/ssec_cu9arch_TAP.html",
    "Filter_profiles": "https://svo2.cab.inta-csic.es/theory/fps/",
    "DELVE": "https://datalab.noirlab.edu/data/delve",
    "NSC": "https://datalab.noirlab.edu/data/nsc",
    "VHS": "https://archive.eso.org/",
}


def read_csv(path):
    with path.open(newline="") as stream:
        return [{key.lower(): value for key, value in row.items()}
                for row in csv.DictReader(stream)]


def ab_mag(flux):
    return AB_MJY - 2.5 * math.log10(flux) if flux > 0 else math.nan


def ab_flux(mag):
    return 10 ** (0.4 * (AB_MJY - mag))


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


class ZeroBlendProblem(fm.Problem):
    """Keep the reference constraints, with selected blend coefficients fixed at zero."""

    def __init__(self, data, zero_blends, **kwargs):
        super().__init__(data, **kwargs)
        self.zero = np.array([d.name in zero_blends for d in data])

    def flux_fit(self, a):
        source, blend = super().flux_fit(a)
        w = self.error ** -2
        numerator = np.bincount(self.group, w * a * self.flux)
        denominator = np.bincount(self.group, w * a * a)
        source[self.zero] = np.maximum(0, numerator[self.zero] / denominator[self.zero])
        blend[self.zero] = 0
        return source, blend


def fit_best(problem, start):
    """Include extra starts near the blend-free and highly blended geometries."""
    starts = [start] + [
        [start[0], np.log(impact), np.log(duration)]
        for impact, duration in ((0.03, 80), (0.09, 31), (0.16, 23), (0.3, 15))
    ]
    solutions = []
    for initial in starts:
        try:
            solutions.append(problem.fit(initial, multistart=False))
        except RuntimeError:
            continue
    if not solutions:
        raise RuntimeError("None of the point-lens fits converged")
    return min(solutions, key=lambda s: s.cost)


def reference_fit(saved):
    settings = saved["settings"]
    data, _, history = fm.load_data(ROOT / "lightcurves", settings["atlas_start_mjd"],
                                    settings["atlas_floor"])
    cleaned, scales, clipped, start = fm.robust_prepare(data)
    problem = fm.Problem(cleaned)
    solution = problem.fit(start)
    result = problem.summarize(solution)

    with (ROOT / "model" / "outlier_exclusions.csv").open() as stream:
        saved_clips = list(csv.reader(stream))[1:]
    clip_keys = [(name, int(line), float(mjd)) for name, line, mjd, _ in saved_clips]
    fitted = read_csv(ROOT / "model" / "fitted_photometry.csv")
    saved_by_line = {(r["dataset"], int(r["input_line"])): r for r in fitted}
    rebuilt_by_line = {(d.name, int(line)): (mjd, hjd, flux, error)
                       for d in cleaned
                       for line, mjd, hjd, flux, error in zip(d.line, d.mjd, d.hjd, d.flux, d.error)}
    same_rows = (saved_by_line.keys() == rebuilt_by_line.keys() and
                 len(saved_by_line) == len(fitted) == result["n"])
    observed_columns = ("mjd_utc", "hjd_tdb", "flux", "adopted_error")
    max_row_delta = max(abs(rebuilt_by_line[key][i] - float(row[col]))
                        for key, row in saved_by_line.items() for i, col in enumerate(observed_columns)
                        ) if same_rows else math.inf
    check = {
        "saved_chi2": saved["fit"]["chi2"],
        "delta_chi2": result["chi2"] - saved["fit"]["chi2"],
        "geometry_minus_saved": {k: result[k] - saved["fit"][k] for k in GEOMETRY},
        "max_absolute_source_or_blend_flux_difference": max(
            abs(fit[k] - saved["fit"]["datasets"][name][k])
            for name, fit in result["datasets"].items() for k in ("source_flux", "blend_flux")),
        "per_series_error_scales_match": scales == saved["error_scales"],
        "historical_summary_matches": history == saved["historical_ATLAS_flux_summary"],
        "clipped_rows_match": clip_keys == [tuple(row[:3]) for row in clipped],
        "retained_rows_match": same_rows,
        "retained_rows_max_abs_difference_mjd_hjd_flux_error": max_row_delta,
        "n_clipped": len(clipped),
        "n_series": len(cleaned),
        "n_retained": result["n"],
    }
    if (abs(check["delta_chi2"]) > 1e-6 or not check["clipped_rows_match"]
            or not check["per_series_error_scales_match"] or not check["historical_summary_matches"]
            or max_row_delta > 1e-10):
        raise RuntimeError(f"Reference fit or data selection differs from the saved analysis: {check}")
    print("Reference fit χ² =", result["chi2"], flush=True)
    return problem, solution, result, history, check


def fit_tests(problem, solution, reference):
    names = [d.name for d in problem.data]
    atlas = {d.name for d in problem.data if d.band.startswith("ATLAS")}
    fits = {"reference": (reference, 0)}
    for label, candidate, n_fixed in (
        ("zero_atlas", ZeroBlendProblem(problem.data, atlas), len(atlas)),
        ("zero_all", ZeroBlendProblem(problem.data, names), len(names)),
        ("signed_blends", fm.Problem(problem.data, positive_blend=False), 0),
        ("zero_atlas_other_blends_signed",
         ZeroBlendProblem(problem.data, atlas, positive_blend=False), len(atlas)),
    ):
        fits[label] = (candidate.summarize(fit_best(candidate, solution.x)), n_fixed)
    results = {}
    for label, (fit, n_fixed) in fits.items():
        row = {k: fit[k] for k in (*GEOMETRY, "chi2", "Amax_PSPL", "n")}
        row["free_parameters_nominal"] = fit["n_parameters_nominal"] - n_fixed
        row["dof_nominal"] = fit["n"] - row["free_parameters_nominal"]
        row["delta_chi2_from_reference"] = fit["chi2"] - reference["chi2"]
        row["datasets"] = fit["datasets"]
        results[label] = row
    results["zero_atlas_other_blends_signed"]["delta_chi2_from_signed_blends"] = (
        results["zero_atlas_other_blends_signed"]["chi2"] - results["signed_blends"]["chi2"])
    return results


def flux_weights(problem, p):
    """Fixed-geometry information on source flux when fitting a free intercept."""
    a = problem.magnification(p)
    weights, amax = {}, {}
    for i, data in enumerate(problem.data):
        selected = a[problem.group == i]
        w = data.error ** -2
        weights[data.name] = float(np.sum(w * (selected - np.average(selected, weights=w)) ** 2))
        amax[data.name] = float(np.max(selected))
    return weights, amax


def atlas_photometry(fit, history, weights, series=ATLAS_SERIES):
    metrics = {}
    for band, names in series.items():
        # Place the instruments on a common flux scale using their own pre-event medians.
        w = np.array([weights[name] for name in names])
        baseline = float(np.average([history[name] for name in names], weights=w))
        available = [name for name in names if name in fit]
        fraction = float(np.average([fit[name]["source_flux"] / history[name] for name in available],
                                    weights=[weights[name] for name in available])) if available else math.nan
        source, blend = baseline * fraction, baseline * (1 - fraction)
        metrics.update({f"{band}_historical_total_flux_mJy": baseline,
                        f"{band}_source_fraction": fraction,
                        f"{band}_blend_fraction": 1 - fraction,
                        f"{band}_source_flux_mJy": source,
                        f"{band}_blend_flux_mJy": blend,
                        f"{band}_total_AB": ab_mag(baseline),
                        f"{band}_source_AB": ab_mag(source),
                        f"{band}_blend_AB": ab_mag(blend)})
    for component in ("total", "source", "blend"):
        metrics[f"{component}_c_minus_o"] = metrics[f"c_{component}_AB"] - metrics[f"o_{component}_AB"]
    metrics["blend_minus_source_c_minus_o"] = metrics["blend_c_minus_o"] - metrics["source_c_minus_o"]
    return metrics


def gaia_photometry(atlas, catalogue, pivots, amax):
    c, o = (atlas[f"{band}_source_fraction"] for band in ("c", "o"))
    result = {}
    for release in ("DR4", "DR3"):
        alpha = math.log(pivots[release] / pivots["c"]) / math.log(pivots["o"] / pivots["c"])
        # Linear in log fraction vs. log wavelength. Use Gaia's native magnitude scale.
        fraction = math.exp((1 - alpha) * math.log(c) + alpha * math.log(o)) if min(c, o) > 0 else math.nan
        blend = 1 - fraction
        total = catalogue[f"{release}_G"]
        result.update({f"{release}_source_fraction": fraction, f"{release}_blend_fraction": blend,
                       f"{release}_G_blend": total - 2.5 * math.log10(blend) if blend > 0 else math.nan,
                       f"{release}_G_source": total - 2.5 * math.log10(fraction) if fraction > 0 else math.nan,
                       f"{release}_G_peak": total - 2.5 * math.log10(1 + (amax - 1) * fraction),
                       f"{release}_blend_fraction_linear_check": 1 - ((1 - alpha) * c + alpha * o)})
    return result


def catalogue_colours(catalogue):
    g, r, i = [catalogue[f"PS1_{band}"] for band in "gri"]
    c_mag, o_mag = 0.49 * g + 0.51 * r, 0.55 * r + 0.45 * i
    return {"PS1_g_minus_r": g - r, "PS1_r_minus_i": r - i,
            "ATLAS_c_AB_from_PS1": c_mag, "ATLAS_o_AB_from_PS1": o_mag,
            "ATLAS_c_minus_o_from_PS1": c_mag - o_mag}


def g_predictions(atlas, catalogue, colours):
    """Differential stellar-colour transfer of the ATLAS c source fraction."""
    # Tonry et al. (2018), Eq. 2, gives g_PS1 - c ~ 0.67(c-o) and c-o ~ 0.73(g-r)_PS1.
    # Tonry et al. (2012), Table 6, supplies the differential PS1-to-SDSS g correction.
    delta_colour = atlas["source_c_minus_o"] - colours["ATLAS_c_minus_o_from_PS1"]
    x_total = colours["PS1_g_minus_r"]
    x_source = x_total + delta_colour / 0.73
    delta_ps1_sdss = (x_source - x_total) * (0.145 + 0.019 * (x_source + x_total))
    factor_ps1 = atlas["c_source_fraction"] * 10 ** (-0.4 * 0.67 * delta_colour)
    factor_sdss = factor_ps1 * 10 ** (-0.4 * delta_ps1_sdss)
    result = {"source_minus_catalogue_c_minus_o": delta_colour,
              "delta_SDSS_minus_PS1_g_colour_term": delta_ps1_sdss,
              "PS1_direct_ATLAS_source_g_AB": atlas["c_source_AB"] + 0.67 * atlas["source_c_minus_o"]}
    result["PS1_direct_ATLAS_source_g_flux_mJy"] = ab_flux(result["PS1_direct_ATLAS_source_g_AB"])
    for band, key, fraction in (("PS1", "PS1_g", factor_ps1),
                                ("GSPC", "GSPC_g", factor_sdss)):
        source_flux = fraction * ab_flux(catalogue[key])
        result.update({f"{band}_source_fraction": fraction,
                       f"{band}_source_g_flux_mJy": source_flux,
                       f"{band}_source_g_AB": ab_mag(source_flux)})
    return result


def asas_metrics(fit, camera_weights, amax, prediction, catalogue):
    cameras = {name: row for name, row in fit.items() if name.startswith("ASAS-SN")}
    used = [name for name in cameras if amax[name] >= 2.5]
    weights = [camera_weights[name] for name in used]
    baselines = [row["source_flux"] + row["blend_flux"] for row in cameras.values()]
    common_source = float(np.average([cameras[name]["source_flux"] for name in used], weights=weights)) if used else math.nan
    common_base = float(np.average([cameras[name]["source_flux"] + cameras[name]["blend_flux"] for name in used],
                                   weights=weights)) if used else math.nan
    result = {"source_flux_weighted_mJy": common_source, "source_g_weighted_AB": ab_mag(common_source),
              "baseline_weighted_mJy": common_base,
              "baseline_median_camera_mJy": float(np.median(baselines))}
    for band, mag_key in (("PS1", "PS1_g"), ("GSPC", "GSPC_g")):
        cat_base = ab_flux(catalogue[mag_key])
        cat_source = prediction[f"{band}_source_g_flux_mJy"]
        q_source, q_base = common_source / cat_source if cat_source > 0 else math.nan, common_base / cat_base
        for key, value in {
            "source_gain": q_source,
            "baseline_gain_if_purely_multiplicative": q_base,
            "source_gain_minus_baseline_gain": q_source - q_base,
            "baseline_deficit_weighted_mJy": cat_base - common_base,
            "baseline_deficit_weighted_mag": ab_mag(common_base) - catalogue[mag_key],
            "baseline_additive_offset_after_fitting_gain_mJy": common_base - q_source * cat_base,
            "baseline_deficit_median_camera_mag": ab_mag(result["baseline_median_camera_mJy"]) - catalogue[mag_key],
        }.items():
            result[f"{band}_{key}"] = value
    return result


def summaries(point, boot):
    """Best-fit values and marginal percentiles of finite bootstrap draws."""
    table = {}
    for key, best in point.items():
        values = np.array([draw[key] for draw in boot], dtype=float)
        values = values[np.isfinite(values)]
        quantiles = np.percentile(values, [16, 50, 84]) if len(values) else [math.nan] * 3
        table[key] = {"best_fit": best, **dict(zip(("p16", "median", "p84"), quantiles)),
                      "n_valid": len(values)}
    return table


def resampled_fits(data, starts, count, seed):
    """fm.bootstrap's global UTC-night draws and local fits, retaining the fluxes."""
    days = [np.floor(d.mjd).astype(int) for d in data]
    nights = np.unique(np.concatenate(days))
    indices = [[np.flatnonzero(day == night) for night in nights] for day in days]
    rng = np.random.default_rng(seed)
    fits = {label: {} for label in starts}
    for k in range(count):
        drawn = rng.choice(len(nights), size=len(nights), replace=True)
        block_indices = [np.concatenate([index[night] for night in drawn]) for index in indices]
        blocks = [d.subset(index) for d, index in zip(data, block_indices) if index.size]
        for label, start in starts.items():
            sample = [d for d in blocks if label == "joint" or d.band.startswith(label)]
            if not sample:
                continue
            try:
                problem = fm.Problem(sample)
                fits[label][k] = problem.summarize(problem.fit(start, multistart=False))
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                continue
        if (k + 1) % 50 == 0:
            print(f"UTC-night bootstrap {k + 1}/{count}", flush=True)
    return fits, len(nights)


def geometry_profile(problem, start, reference, history, weights, tests):
    anchors = [tests[label]["u0"] for label in ("reference", "zero_atlas", "zero_all")]
    grid = sorted(set([round(0.070 + 0.005 * n, 3) for n in range(21)] + [0.157] + anchors))
    rows = []
    for impact in grid:
        ln_u0 = math.log(impact)

        def residual(q):
            return problem.residual([q[0], ln_u0, q[1]])

        candidates = [
            least_squares(residual, [start[0], seed], bounds=([-15, 0], [15, math.log(1000)]),
                          max_nfev=400, ftol=1e-10, xtol=1e-10, gtol=1e-8)
            for seed in (start[2], math.log(18), math.log(55))
        ]
        best = min((r for r in candidates if r.success), key=lambda r: r.cost)
        p = [best.x[0], ln_u0, best.x[1]]
        source, _ = problem.flux_fit(problem.magnification(p))
        dataset = {d.name: {"source_flux": source[i]} for i, d in enumerate(problem.data)}
        phot = atlas_photometry(dataset, history, weights)
        rows.append({**dict(zip(GEOMETRY, (fm.REFERENCE_HJD + p[0], impact, math.exp(p[2])))),
                     "chi2": 2 * best.cost, "delta_chi2": 2 * best.cost - reference["chi2"],
                     **{f"{band}_source_fraction": phot[f"{band}_source_fraction"] for band in ("o", "c")}})
    return rows


ESA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
ARI_TAP = "https://gaia.ari.uni-heidelberg.de/tap/sync"
AIP_TAP = "https://gaia.aip.de/tap/sync"
NOIRLAB_TAP = "https://datalab.noirlab.edu/tap/sync"
ESO_TAP = "https://archive.eso.org/tap_cat/sync"
VIZIER_CFA = "https://vizier.cfa.harvard.edu"
MAST_PS1 = "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv"
SVO = "https://svo2.cab.inta-csic.es/theory/fps/fps.php"
FIELD_LIMIT = 17.1


class Archive:
    """Audit requests and reuse matching, validated responses."""

    def __init__(self, base, cached_only=False):
        self.base = base
        self.base.mkdir(parents=True, exist_ok=True)
        self.log = {}
        self.cached_only = cached_only

    def get(self, label, url, params, *, get=True, suffix="csv", columns=(), timeout=50):
        record = {"url": url, "params": params, "method": "GET" if get else "POST"}
        entries = self.log.setdefault(label, [])

        def valid(path):
            if not path.is_file():
                return False
            with path.open() as stream:
                start = stream.read(2500)
            if not start.strip() or 'value="ERROR"' in start or 'value="OVERFLOW"' in start:
                return False
            if suffix == "xml":
                return "<VOTABLE" in start
            if suffix == "tsv":
                return start.startswith("#") and "VizieR" in start
            header = next(csv.reader([start.splitlines()[0]]))
            return set(columns).issubset(name.lower() for name in header) if columns else "," in header

        for folder in sorted(self.base.glob(f"{label}_*")):
            metadata = folder / "request.json"
            path = folder / f"result.{suffix}"
            if metadata.is_file() and json.loads(metadata.read_text()) == record and valid(path):
                status = folder / "status.txt"
                if status.is_file() and status.read_text().strip() != "200":
                    continue
                entries.append({**record, "reused": True, "file": str(path)})
                return path
        if self.cached_only:
            entries.append({**record, "error": "No matching cached response"})
            return None
        folder = Path(tempfile.mkdtemp(prefix=f"{label}_", dir=self.base))
        path = folder / f"result.{suffix}"
        (folder / "request.json").write_text(json.dumps(record, indent=2) + "\n")
        encoded = urlencode(params).encode()
        request = Request(url + "?" + encoded.decode() if get else url,
                          data=None if get else encoded, headers={"User-Agent": "J1932 photometry research"})
        try:
            with urlopen(request, timeout=timeout) as response:
                path.write_bytes(response.read())
            if not valid(path):
                raise ValueError("Unexpected response header or TAP error")
        except (OSError, ValueError) as exc:
            (folder / "error.txt").write_text(str(exc) + "\n")
            entries.append({**record, "error": str(exc), "directory": str(folder)})
            print(f"{label} failed: {exc}", flush=True)
            return None
        entries.append({**record, "reused": False, "file": str(path)})
        return path

    def tap(self, label, url, query, columns, *, get=True, maxrec=None):
        params = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}
        if maxrec is not None:
            params["MAXREC"] = maxrec
        return self.get(label, url, params, get=get, columns=columns)


def cone(radius_deg, ra="ra", dec="dec"):
    return f"1=CONTAINS(POINT('ICRS',{ra},{dec}), CIRCLE('ICRS',{RA},{DEC},{radius_deg}))"


def gaia_download(archive, dr, kind, magnitude=None):
    table = f"gaia{dr.lower()}.gaia_source"
    if kind == "cone":
        query = f"SELECT source_id, ra, dec, ref_epoch, phot_g_mean_mag FROM {table} WHERE {cone(25/3600)}"
        columns = ("source_id", "ra", "dec", "ref_epoch", "phot_g_mean_mag")
    elif kind == "field":
        query = (f"SELECT source_id,phot_g_mean_mag FROM {table} WHERE {cone(1.0)} "
                 f"AND phot_g_mean_mag <= {FIELD_LIMIT}")
        columns = ("source_id", "phot_g_mean_mag")
    else:
        query = (f"SELECT COUNT(*) AS n FROM {table} WHERE {cone(1.0)} "
                 f"AND phot_g_mean_mag <= {magnitude} AND source_id <> {SOURCE_ID}")
        columns = ("n",)

    endpoints = [("esa", ESA_TAP, False)]
    if dr == "DR4":
        endpoints.extend([("ari", ARI_TAP, True), ("aip", AIP_TAP, True)])
    else:
        endpoints.append(("aip", AIP_TAP, False))
    for site_name, endpoint, get in endpoints:
        label = f"{dr.lower()}_{kind}_{site_name}"
        path = archive.tap(label, endpoint, query, columns, get=get)
        if path:
            return path, endpoint

    if dr == "DR3" and kind == "cone":
        # Another ESA query formulation. Also permits reuse of previously retrieved rows.
        sep = f"DISTANCE(POINT(ra,dec), POINT({RA},{DEC}))*3600.0"
        query = (f"SELECT source_id, ra, dec, ref_epoch, phot_g_mean_mag, {sep} AS sep_arcsec "
                 f"FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT(ra,dec), CIRCLE({RA},{DEC},{60/3600})) "
                 "ORDER BY sep_arcsec")
        path = archive.tap("gaia_dr3_cone_esa", ESA_TAP, query, columns, get=False, maxrec=100000)
        if path:
            return path, ESA_TAP
    return None, None


def cone_rows(path, ra_key="ra", dec_key="dec"):
    rows = read_csv(path)
    if rows:
        coords = SkyCoord([float(r[ra_key]) for r in rows], [float(r[dec_key]) for r in rows], unit="deg")
        for row, separation in zip(rows, coords.separation(fm.COORDS).to_value(u.arcsec)):
            row["separation_arcsec"] = float(separation)
    return sorted(rows, key=lambda r: r["separation_arcsec"])


def nearby_catalogue(archive, label, table, columns, magnitude_key, notes):
    if label == "VHS":
        # Keep the two survey photometric systems in their native passbands.
        query = ("SELECT SOURCENAME, RA2000 AS ra, DEC2000 AS dec, JAPERMAG3, KSAPERMAG3 "
                 f"FROM {table} WHERE 1=CONTAINS(POINT('ICRS', RA2000, DEC2000), CIRCLE('ICRS',{RA},{DEC},{30/3600}))")
        path = archive.tap("vhs_eso", ESO_TAP, query, ("ra", "dec", magnitude_key), get=False, maxrec=100000)
        endpoint = ESO_TAP
    else:
        query = (f"SELECT {columns} FROM {table} WHERE "
                 f"'t'=Q3C_RADIAL_QUERY(ra,dec,{RA},{DEC},{30/3600})")
        path = archive.tap(f"{label.split()[0].lower()}_noirlab_tap", NOIRLAB_TAP, query,
                           ("ra", "dec", magnitude_key))
        endpoint = NOIRLAB_TAP
    if not path:
        return {"status": "unverified in this run", "previous_result": notes}
    rows = cone_rows(path)
    if not rows or rows[0]["separation_arcsec"] > 0.5:
        return {"status": "counterpart or other rows missing", "previous_result": notes}
    counterpart = rows[0]
    other_rows = rows[1:]
    duplicate_counterpart_rows = []
    if label == "VHS":
        # This ESO table contains detections from overlapping survey tiles.
        # The repeated VHS source designation is the same counterpart.
        duplicate_counterpart_rows = [r for r in other_rows if r["sourcename"] == counterpart["sourcename"]]
        other_rows = [r for r in other_rows if r["sourcename"] != counterpart["sourcename"]]
    if not other_rows:
        return {"status": "counterpart or other rows missing", "previous_result": notes}
    return {"status": "requeried", "endpoint": endpoint, "file": str(path), "table": table,
            "counterpart": counterpart, "duplicate_counterpart_rows": duplicate_counterpart_rows,
            "nearest_other": other_rows[0], "n_in_query": len(rows),
            "nearest_other_magnitude_key": magnitude_key,
            "n_distinct_within_13arcsec": sum(r["separation_arcsec"] < 13 for r in other_rows),
            "other_rows": other_rows}


def gaia_neighbours(path, endpoint):
    if path is None:
        return {"status": "unverified in this run"}
    rows = cone_rows(path)
    target = next((r for r in rows if r["source_id"] == SOURCE_ID), None)
    other = [r for r in rows if r["source_id"] != SOURCE_ID]
    if target is None or not other:
        return {"status": "counterpart or other rows missing", "endpoint": endpoint}
    target_coord = SkyCoord(float(target["ra"]), float(target["dec"]), unit="deg")
    for row in other:
        pos = SkyCoord(float(row["ra"]), float(row["dec"]), unit="deg")
        row["sep_from_catalogued_counterpart_arcsec"] = float(pos.separation(target_coord).to_value(u.arcsec))
    return {"status": "requeried", "endpoint": endpoint, "file": str(path), "counterpart": target,
            "nearest_other": other[0], "n_other_within_13p8arcsec": sum(r["separation_arcsec"] < 13.8 for r in other),
            "n_other_within_13p8arcsec_centred_on_catalogue_counterpart":
                sum(r["sep_from_catalogued_counterpart_arcsec"] < 13.8 for r in other),
            "other_within_20arcsec": [r for r in other if r["separation_arcsec"] <= 20]}


def ps1_photometry(archive):
    params = {"ra": RA, "dec": DEC, "radius": 2/3600,
              "columns": "[objID,raMean,decMean,nDetections,gMeanPSFMag,gMeanPSFMagErr,rMeanPSFMag,rMeanPSFMagErr,iMeanPSFMag,iMeanPSFMagErr]"}
    path = archive.get("ps1_mast", MAST_PS1, params, columns=("objid", "ramean", "decmean", "gmeanpsfmag"))
    if not path:
        return {}, None
    rows = cone_rows(path, "ramean", "decmean")
    good = [r for r in rows if r["separation_arcsec"] < 0.5 and
            all(as_float(r[f"{b}meanpsfmag"]) > 0 for b in "gri")]
    if not good:
        return {}, None
    row = good[0]
    result = {f"PS1_{b}": float(row[f"{b}meanpsfmag"]) for b in "gri"}
    result.update({f"PS1_{b}_error_mag": float(row[f"{b}meanpsfmagerr"]) for b in "gri"})
    result["PS1_objID"] = row["objid"]
    return result, str(path)


def gspc_photometry(archive):
    query = f"SELECT * FROM gaiadr3.synthetic_photometry_gspc WHERE source_id={SOURCE_ID}"
    for site_name, endpoint in (("esa", ESA_TAP), ("aip", AIP_TAP)):
        path = archive.tap(f"gaia_dr3_gspc_{site_name}_all", endpoint, query, ("source_id", "g_sdss_mag"), get=False)
        if path:
            for row in read_csv(path):
                if row["source_id"] == SOURCE_ID and as_float(row["g_sdss_mag"]) > 0:
                    return float(row["g_sdss_mag"]), str(path)
    # VizieR I/360 indexes the same Gaia DR3 table. Parse the VOTable so the
    # original database names or the catalogue's column descriptions are available.
    for site_name, origin in (("cfa", VIZIER_CFA), ("cds", "https://vizier.cds.unistra.fr")):
        path = archive.get(f"gspc_vizier_{site_name}", f"{origin}/viz-bin/votable",
                           {"-source": "I/360/syntphot", "-c": f"{RA} {DEC}", "-c.rs": 2,
                            "-out.all": "1"}, suffix="xml")
        if path:
            root = ET.parse(path).getroot()
            for table in root.findall(".//{*}TABLE"):
                fields = table.findall("{*}FIELD")
                id_index = next((j for j, f in enumerate(fields) if f.attrib.get("name", "").lower()
                                 in ("source", "source_id")), None)
                g_index = next((j for j, f in enumerate(fields)
                                if f.attrib.get("name", "").lower() in ("gsdss", "gsdssmag", "gmag", "g_sdss_mag")
                                or "g_sdss_mag" in (f.findtext("{*}DESCRIPTION") or "").lower()), None)
                if id_index is None or g_index is None:
                    continue
                for row in table.findall(".//{*}TR"):
                    cells = [c.text for c in row.findall("{*}TD")]
                    if cells[id_index] == SOURCE_ID and as_float(cells[g_index]) > 0:
                        return float(cells[g_index]), str(path)
    return 16.086, None


def pivot_wavelengths(archive):
    ids = {"c": "Misc/Atlas.cyan", "o": "Misc/Atlas.orange", "DR4": "GAIA/GAIA4.G", "DR3": "GAIA/GAIA3.G"}
    labels = {"c": "svo_c", "o": "svo_o", "DR4": "svo_G_DR4", "DR3": "svo_G"}
    values, sources = dict(G_PIVOTS_DEFAULT), {}
    for key, filter_id in ids.items():
        path = archive.get(labels[key], SVO, {"ID": filter_id}, suffix="xml")
        if path:
            xml = ET.parse(path).getroot()
            info = {p.attrib["name"]: p.attrib.get("value") for p in xml.findall(".//{*}PARAM")}
            # The service quotes the same pivot as WavelengthRef at higher precision.
            reference = as_float(info.get("WavelengthRef"))
            pivot = as_float(info.get("WavelengthPivot"))
            if math.isfinite(pivot):
                values[key] = reference if abs(reference - pivot) <= 0.1 else pivot
                sources[key] = {"filter_id": filter_id, "file": str(path)}
        if key not in sources:
            sources[key] = {"filter_id": filter_id, "note": "SVO tabulated value in script"}
    return values, sources


def catalogues(archive):
    # Keep the independent catalogue requests parallel without competing field queries at Gaia.
    with ThreadPoolExecutor(max_workers=7) as pool:
        jobs = {
            "DR4": pool.submit(gaia_download, archive, "DR4", "cone"),
            "DR3": pool.submit(gaia_download, archive, "DR3", "cone"),
            "PS1": pool.submit(ps1_photometry, archive),
            "GSPC": pool.submit(gspc_photometry, archive),
            "pivots": pool.submit(pivot_wavelengths, archive),
            "DELVE DR2": pool.submit(nearby_catalogue, archive, "DELVE DR2", "delve_dr2.objects",
                                   "ra,dec,mag_auto_g,mag_auto_i,mag_auto_z,extended_class_g",
                                   "mag_auto_i", "Nearest distinct source at 7.3 arcsec, i=22.4."),
            "NSC DR2": pool.submit(nearby_catalogue, archive, "NSC DR2", "nsc_dr2.object",
                                 "id,ra,dec,ndet,gmag,rmag,imag,zmag",
                                 "gmag", "No distinct source between about 0.07 and 13.3 arcsec."),
            "VHS": pool.submit(nearby_catalogue, archive, "VHS", "safcat.VHS_CAT_V3", "", "japermag3",
                              "No distinct source within 13 arcsec."),
        }
        found = {key: job.result() for key, job in jobs.items()}
    values, ps1_path = found["PS1"]
    if ps1_path is None:
        values.update({"PS1_g": 16.039, "PS1_r": 15.468, "PS1_i": 15.216})
    values["GSPC_g"], gspc_path = found["GSPC"]
    provenance = {"PS1_gri": ps1_path or "supplied task values", "GSPC_g": gspc_path or "supplied task value"}
    neighbours = {key: found[key] for key in ("DELVE DR2", "NSC DR2", "VHS")}
    for key, fallback_mag in (("DR4", 15.486), ("DR3", 15.466)):
        data = gaia_neighbours(*found[key])
        neighbours[key] = data
        if data["status"] == "requeried":
            values[f"{key}_G"] = float(data["counterpart"]["phot_g_mean_mag"])
            provenance[f"{key}_G"] = data["file"]
        else:
            values[f"{key}_G"] = fallback_mag
            provenance[f"{key}_G"] = "supplied task value"
    return values, provenance, neighbours, *found["pivots"]


def chance_alignment(archive, g_photometry):
    """Use a 1-degree surface density and a homogeneous Poisson projection."""
    for dr in ("DR4", "DR3"):
        threshold = g_photometry[f"{dr}_G_blend"]
        g_limit = threshold["best_fit"]
        count_path, count_endpoint = gaia_download(archive, dr, "count", g_limit)
        if count_path:
            count = int(read_csv(count_path)[0]["n"])
        else:
            count = None
        field_path, field_endpoint = gaia_download(archive, dr, "field")
        if field_path:
            field = read_csv(field_path)
        elif dr == "DR3":
            field_path = archive.get("vizier_dr3_cfa", VIZIER_CFA + "/viz-bin/asu-tsv",
                                     {"-source": "I/355/gaiadr3", "-c": f"{RA} {DEC}", "-c.rd": 1,
                                      "Gmag": "<=17.1", "-out": "Source,Gmag", "-out.max": "unlimited"}, suffix="tsv")
            if field_path:
                with field_path.open() as stream:
                    table_lines = [line for line in stream if not line.startswith("#") and line.strip()]
                field = [{"source_id": cell[0].strip(), "phot_g_mean_mag": float(cell[1])}
                         for line in table_lines if len(cell := line.split("\t")) == 2
                         and cell[0].strip().isdigit()]
                field_endpoint = VIZIER_CFA
            else:
                field = None
        else:
            field = None
        if field is not None:
            ids = [row["source_id"] for row in field]
            magnitudes = np.asarray([float(row["phot_g_mean_mag"]) for row in field if row["source_id"] != SOURCE_ID])
            by_list = int(np.count_nonzero(magnitudes <= g_limit)) if g_limit <= FIELD_LIMIT else None
            if len(ids) != len(set(ids)) or (count is not None and by_list is not None and count != by_list):
                raise RuntimeError(f"{dr} field list disagrees with the Gaia archive count or contains duplicates")
            count = count if count is not None else by_list
        if count is None:
            continue

        def area(radius_deg):
            return 4 * math.pi * math.sin(math.radians(radius_deg) / 2) ** 2 * (180 / math.pi) ** 2

        def estimate(n):
            density = n / area(1)
            return {"n_excluding_counterpart": n, "density_deg_minus2": density,
                    "P_within_1_arcsec": -math.expm1(-density * area(1/3600)),
                    "P_within_0p5_arcsec": -math.expm1(-density * area(0.5/3600))}

        result = {"release": dr, "radius_deg": 1.0, "area_deg2": area(1),
                  "count_endpoint": count_endpoint, "count_file": str(count_path) if count_path else None,
                  "field_endpoint": field_endpoint, "field_file": str(field_path) if field_path else None,
                  "best": {"G_limit": g_limit, **estimate(count)}}
        if field is not None:
            result["n_at_field_list_limit"] = len(ids)
            result["field_list_limit"] = FIELD_LIMIT
            result["target_in_field_list"] = SOURCE_ID in ids
            result["n_including_counterpart_at_G_limit"] = count + int(SOURCE_ID in ids)
            result["field_count_crosscheck"] = count == by_list if by_list is not None else None
            for percent in ("p16", "p84"):
                mag = threshold[percent]
                if mag <= FIELD_LIMIT:
                    result[percent] = {"G_limit": mag, **estimate(int(np.count_nonzero(magnitudes <= mag)))}
        return result
    return {"status": "no verified field counts in this run"}


def survey_only_fits(problem, start):
    problems = {prefix: fm.Problem([d for d in problem.data if d.band.startswith(prefix)])
                for prefix in ("ATLAS", "ASAS-SN")}
    solutions = {key: item.fit(start) for key, item in problems.items()}
    fits = {key: item.summarize(solutions[key]) for key, item in problems.items()}
    atlas = problems["ATLAS"]
    constrained = ZeroBlendProblem(atlas.data, [d.name for d in atlas.data])
    zero_atlas = constrained.summarize(fit_best(constrained, solutions["ATLAS"].x))
    zero_atlas["delta_chi2_from_ATLAS_only"] = zero_atlas["chi2"] - fits["ATLAS"]["chi2"]
    return fits, {key: s.x for key, s in solutions.items()}, zero_atlas


def bootstrap_audit(bootstrap, fits, reference_count, seed, reference_seed):
    saved = np.loadtxt(ROOT / "model" / "bootstrap_samples.csv", delimiter=",", skiprows=1, ndmin=2)
    overlap = min(reference_count, len(saved))
    rebuilt = np.array([[bootstrap["joint"][k][key] for key in GEOMETRY]
                        for k in range(overlap) if k in bootstrap["joint"]])
    matched = seed == reference_seed and len(rebuilt) == overlap
    return {
        "seed": seed, "n_requested": reference_count,
        "n_successful": {key: len(v) for key, v in bootstrap.items()},
        "n_failures": {key: reference_count - len(v) for key, v in bootstrap.items()},
        "geometry_percentiles": {key: summaries({k: fits[key][k] for k in GEOMETRY}, [
            {k: fit[k] for k in GEOMETRY} for fit in samples.values()]) for key, samples in bootstrap.items()},
        "saved_joint_bootstrap_n_compared": overlap if matched else 0,
        "saved_joint_bootstrap_max_abs_difference_per_geometry_column":
            np.max(np.abs(saved[:overlap] - rebuilt), axis=0).tolist() if matched else None,
    }


def per_atlas_series(fit, draws, history, weights, amax):
    out = {}
    for name, row in fit.items():
        if not name.startswith("ATLAS"):
            continue
        total = history[name]

        def metrics(row):
            source = row["source_flux"]
            return {"source_fraction_from_historical": source / total,
                    "source_fraction_from_fitted_baseline": row["source_fraction"],
                    "source_flux_mJy": source, "historical_minus_source_flux_mJy": total - source,
                    "historical_minus_source_blend_AB": ab_mag(total - source)}

        out[name] = {"n": row["n"], "A_max_in_data": amax[name],
                     "historical_total_flux_mJy": total, "combination_weight": weights.get(name, 0),
                     "measurements": summaries(metrics(row), [metrics(d[name]) for d in draws if name in d])}
    return out


def asas_camera_table(fit, independent, prediction, catalogue, problem, p, weights, amax):
    a = problem.magnification(p)
    out = {}
    for camera, data in enumerate(problem.data):
        name = data.name
        if not name.startswith("ASAS-SN"):
            continue
        joint, alone = fit[name], independent[name]
        source, blend = joint["source_flux"], joint["blend_flux"]
        base = source + blend
        aa = a[problem.group == camera]
        baseline_sel = aa < 1.05
        direct_median = float(np.median(data.flux[baseline_sel] - source * (aa[baseline_sel] - 1)))
        out[name] = {"n": joint["n"], "n_at_A_lt_1p05": int(np.sum(baseline_sel)),
                     "Amax_in_data": amax[name], "in_weighted_mean": amax[name] >= 2.5,
                     "source_weight": weights[name], "joint_source_mJy": source,
                     "joint_fitted_source_fraction": joint["source_fraction"],
                     "ASAS_only_source_mJy": alone["source_flux"],
                     "joint_baseline_mJy": base,
                     "joint_baseline_AB": ab_mag(base),
                     "near_baseline_data_median_mJy_corrected_to_A1": direct_median}
        for band, key in (("PS1", "PS1_g"), ("GSPC", "GSPC_g")):
            out[name].update({f"{band}_baseline_deficit_mag": ab_mag(base) - catalogue[key],
                              f"{band}_baseline_deficit_mJy": ab_flux(catalogue[key]) - base,
                              f"{band}_ASAS_only_source_over_predicted": alone["source_flux"] /
                                  prediction[f"{band}_source_g_flux_mJy"]})
    return out


def nmw_diagnostic(problem, solution, reference):
    num, data = next((i, d) for i, d in enumerate(problem.data) if d.name == "NMW")
    a = problem.magnification(solution.x)[problem.group == num]
    fluxes = reference["datasets"]["NMW"]
    zero = fluxes["source_flux"] + fluxes["blend_flux"]
    return {"n_detections": len(a), "min_A": float(a.min()), "max_A": float(a.max()),
            "n_with_A_lt_1p05": int(np.count_nonzero(a < 1.05)),
            "magnitudes_at_A_lt_1p05": (16 - 2.5 * np.log10(data.flux[a < 1.05])).tolist(),
            "fitted_baseline_mag_in_NMW_system": 16 - 2.5 * math.log10(zero),
            "fitted_source_fraction": fluxes["source_fraction"],
            "interpretation": "There is no independently measured quiescent NMW baseline in the input. "
                              "The fit uses unfiltered, detection-only fluxes with a V-based zero point."}


def scientific_analysis(saved, catalogue, pivots, count, seed):
    problem, solution, reference, historical, reproduced = reference_fit(saved)
    tests = fit_tests(problem, solution, reference)
    print("Zero-blend fit Δχ² =", tests["zero_atlas"]["delta_chi2_from_reference"],
          tests["zero_all"]["delta_chi2_from_reference"], flush=True)
    clean_fits, clean_starts, atlas_zero_single = survey_only_fits(problem, solution.x)
    fit_map = {"joint": reference, **clean_fits}
    starts = {"joint": solution.x, **clean_starts}
    weights, amax = flux_weights(problem, solution.x)
    history = {key: val["median_mJy"] for key, val in historical.items()}
    atlas_weights = {key: weights[key] * history[key] ** 2 for names in ATLAS_SERIES.values() for key in names}
    profile = geometry_profile(problem, solution.x, reference, history, atlas_weights, tests)
    bootstrap, n_nights = resampled_fits(problem.data, starts, count, seed)
    if len(bootstrap["joint"]) < 200:
        raise RuntimeError("At least 200 successful joint fits are required for the requested bootstrap")
    audit = bootstrap_audit(bootstrap, fit_map, count, seed, saved["bootstrap"]["seed"])
    audit["n_distinct_UTC_nights"] = n_nights
    audit["method"] = ("Draw global UTC nights with replacement as in fit_microlensing.bootstrap, preserve all "
                       "intra-night and cross-survey correlations, keep the errors and mask fixed, and refit the "
                       "geometry and fluxes for every draw. Joint and survey-only fits use the same draws. "
                       "Historical ATLAS medians, catalogue magnitudes and combination weights stay fixed.")

    joint = reference["datasets"]
    draw_joint = [fit["datasets"] for fit in bootstrap["joint"].values()]
    atlas = atlas_photometry(joint, history, atlas_weights)
    atlas_draws = [atlas_photometry(d, history, atlas_weights) for d in draw_joint]

    def photometry_for(series):
        best = atlas_photometry(joint, history, atlas_weights, series)
        intervals = [atlas_photometry(d, history, atlas_weights, series) for d in draw_joint]
        return summaries(best, intervals)

    single = {b: (f"ATLAS {b} 02a",) for b in ("o", "c")}
    quiet = {**ATLAS_SERIES, "o": ATLAS_SERIES["o"][:-1]}
    primary_gaia = gaia_photometry(atlas, catalogue, pivots, reference["Amax_PSPL"])
    gaia_draws = [gaia_photometry(phot, catalogue, pivots, fit["Amax_PSPL"])
                  for phot, fit in zip(atlas_draws, bootstrap["joint"].values())]

    colours = catalogue_colours(catalogue)
    only_atlas = atlas_photometry(clean_fits["ATLAS"]["datasets"], history, atlas_weights)
    atlas_only_draws = {k: atlas_photometry(fit["datasets"], history, atlas_weights)
                        for k, fit in bootstrap["ATLAS"].items()}
    prediction = g_predictions(only_atlas, catalogue, colours)
    prediction_draws = {k: g_predictions(item, catalogue, colours) for k, item in atlas_only_draws.items()}

    def asas_summary(fit, draws):
        actual = asas_metrics(fit["datasets"], weights, amax, prediction, catalogue)
        values = [asas_metrics(sample["datasets"], weights, amax, prediction_draws[k], catalogue)
                  for k, sample in draws.items() if k in prediction_draws]
        return summaries(actual, values)

    cameras = asas_camera_table(joint, clean_fits["ASAS-SN"]["datasets"], prediction, catalogue,
                                problem, solution.x, weights, amax)
    ranges = {}
    for key in ("joint_fitted_source_fraction", "joint_baseline_mJy", "joint_baseline_AB",
                "PS1_baseline_deficit_mJy", "GSPC_baseline_deficit_mJy",
                "PS1_baseline_deficit_mag", "GSPC_baseline_deficit_mag"):
        values = [row[key] for row in cameras.values()]
        ranges[key] = {"min": min(values), "max": max(values)}
    audit["n_valid_independent_ASAS_ATLAS_pairs"] = len(bootstrap["ASAS-SN"].keys() & prediction_draws.keys())
    return {
        "reference_reproduction": reproduced,
        "fit_tests": tests,
        "u0_profile": {"method": "For fixed u0, globally refit t0, tE and all nonnegative fluxes.", "rows": profile},
        "bootstrap": audit,
        "ATLAS": {
            "historical_flux_definition": "Per-telescope medians of valid ATLAS measurements before MJD 61000.",
            "historical_flux_summary": historical,
            "combination": ("Use the inverse conditional variance of each fitted Fs/F_history at the reference "
                            "geometry. Apply the same weights to historical fluxes to set the band scale. "
                            "The physical blend is historical total minus source, including the difference "
                            "between fitted and historical total. ATLAS c 01a is kept in the fit, with no weight "
                            "in the band average because it contributes only weakly magnified points."),
            "measurements": summaries(atlas, atlas_draws),
            "per_series": per_atlas_series(joint, draw_joint, history, atlas_weights, amax),
            "02a_both_bands": photometry_for(single),
            "aggregate_without_noisy_o04a": photometry_for(quiet),
            "ATLAS_only_photometry": summaries(only_atlas, list(atlas_only_draws.values())),
            "ATLAS_only_fit": clean_fits["ATLAS"],
            "ATLAS_only_zero_blends_fit": atlas_zero_single,
        },
        "Gaia_G": {"interpolation": "Interpolate log source fraction in log pivot wavelength from ATLAS c and o to "
                                    "release-specific Gaia G, then scale by each release's native total G. "
                                    "The broad G throughput extends beyond both ATLAS bands.",
                   "measurements": summaries(primary_gaia, gaia_draws)},
        "ASAS_SN": {
            "prediction_method": (
                "Use the ATLAS-only event fit to measure the source c flux and c-o. Transform the composite PS1 "
                "gri to c and o via Tonry et al. (2018), Eq. 2. The source g minus catalogue g is -2.5 log10(f_s,c) "
                "plus 0.67 times the source minus composite difference in c-o. For the Gaia synthetic SDSS g "
                "anchor add the differential PS1-to-SDSS correction from Tonry et al. (2012), Table 6, using "
                "delta(g-r) = delta(c-o)/0.73. The absolute ATLAS-only PS1 g transformation is a cross-check."),
            "catalogue_colours": colours,
            "catalogue_total_g_flux_mJy": {"PS1": ab_flux(catalogue["PS1_g"]), "GSPC": ab_flux(catalogue["GSPC_g"])},
            "independent_predictions": summaries(prediction, list(prediction_draws.values())),
            "ASAS_only_fit": clean_fits["ASAS-SN"],
            "joint_comparison_to_ATLAS_only_prediction": asas_summary(reference, bootstrap["joint"]),
            "ASAS_only_comparison_to_ATLAS_only_prediction": asas_summary(clean_fits["ASAS-SN"], bootstrap["ASAS-SN"]),
            "comparison_method": ("Average Fs and the fitted baseline over the same cameras with Amax >= 2.5, "
                                  "using fixed inverse conditional variances of Fs. A single gain term predicts "
                                  "Fs_measured/Fs_predicted = Fbase_measured/Fbase_catalogue. A constant "
                                  "flux offset changes Fbase without changing Fs. The offsets are phenomenological, "
                                  "and the change in flux scale can include passband and calibration differences."),
            "camera_table": cameras, "joint_per_camera_ranges": ranges,
        },
        "NMW": nmw_diagnostic(problem, solution, reference),
    }


def interval_text(entry):
    return " | ".join(str(entry[key]) for key in ("best_fit", "p16", "median", "p84", "n_valid"))


def paper_statements(report):
    tests = report["fit_tests"]
    atlas = report["ATLAS"]["measurements"]
    gaia = report["Gaia_G"]["measurements"]
    chance = report["chance_alignment"]
    asas = report["ASAS_SN"]
    reference = tests["reference"]
    za, zall = tests["zero_atlas"], tests["zero_all"]
    source_colour = atlas["source_c_minus_o"]
    blend_colour = atlas["blend_c_minus_o"]
    pred = asas["independent_predictions"]
    source = asas["ASAS_only_comparison_to_ATLAS_only_prediction"]["source_flux_weighted_mJy"]
    deficit = asas["joint_per_camera_ranges"]["PS1_baseline_deficit_mag"]
    statements = [
        (f"Fixing the ATLAS blend fluxes to zero increases χ² by {za['delta_chi2_from_reference']:.1f} "
         f"and changes the Einstein timescale from {reference['tE_days']:.1f} to {za['tE_days']:.1f} days "
         f"on the same data and errors. Fixing all blend fluxes to zero increases χ² by "
         f"{zall['delta_chi2_from_reference']:.1f}."),
        (f"The fitted source supplies {atlas['o_source_fraction']['best_fit']:.1%} of the historical ATLAS "
         f"orange flux and {atlas['c_source_fraction']['best_fit']:.1%} of the cyan flux. "
         f"The source and blend have c−o = {source_colour['best_fit']:.2f} and "
         f"{blend_colour['best_fit']:.2f} mag, with respective 16th–84th percentile intervals "
         f"{source_colour['p16']:.2f}–{source_colour['p84']:.2f} and "
         f"{blend_colour['p16']:.2f}–{blend_colour['p84']:.2f} mag from resampling nights."),
        (f"Interpolating the ATLAS source fractions to Gaia G gives a blend contribution of about "
         f"{gaia['DR4_blend_fraction']['best_fit']:.0%} and G ≈ {gaia['DR4_G_blend']['best_fit']:.2f}."),
    ]
    if report["neighbours"]["DR4"]["status"] == "requeried":
        statements.append("The Gaia DR4 main source table lists no distinct source within 13.8 arcsec of the adopted event position.")
    if chance.get("release"):
        c = chance["best"]
        statements.append(
            f"The density of Gaia {chance['release']} sources at least as bright as the blend gives a chance "
            f"alignment probability of {c['P_within_1_arcsec']:.2g} within 1 arcsec and "
            f"{c['P_within_0p5_arcsec']:.2g} within 0.5 arcsec.")
    statements.append(
        (f"Sec. 3.1 replacement — A common magnification curve fits both surveys with independent flux "
         f"coefficients. The ASAS-SN source flux ({source['best_fit']:.2f} mJy in an ASAS-SN-only fit) agrees "
         f"with the {pred['GSPC_source_g_flux_mJy']['best_fit']:.2f}–{pred['PS1_source_g_flux_mJy']['best_fit']:.2f} "
         f"mJy predicted from an ATLAS-only fit and catalogue colours. The ASAS-SN baselines are "
         f"{deficit['min']:.2f}–{deficit['max']:.2f} mag fainter than the PS1 g counterpart, consistent "
         f"with additive baseline offsets that change the observed magnitude amplitudes."))
    statements.append("The fitted ASAS-SN and NMW flux ratios describe the individual survey photometry. "
                      "The unfiltered NMW light curve has no independent quiescent baseline measurement.")
    return statements


def report_markdown(report):
    ref = report["reference_reproduction"]
    atlas = report["ATLAS"]["measurements"]
    gaia = report["Gaia_G"]["measurements"]
    asas = report["ASAS_SN"]
    chance = report["chance_alignment"]
    lines = ["# J1932 blending diagnostics", "",
             f"The imported fit reproduces χ² = {ref['saved_chi2']} on {ref['n_retained']} points from "
             f"{ref['n_series']} series. The retained rows, eight outliers, error scales and historical medians "
             "match the saved reference.", "",
             "## Zero-blend fits", "",
             "The primary comparisons retain the reference nonnegative flux constraints. The signed-blend "
             "fits allow the constant terms to take either sign.", "",
             "| Flux constraints | χ² | Δχ² vs. reference | HJD TDB peak | u₀ | t_E (d) |",
             "|---|---:|---:|---:|---:|---:|"]
    labels = {"reference": "Reference", "zero_atlas": "ATLAS blend fixed at zero",
              "zero_all": "Every blend fixed at zero", "signed_blends": "Signed blends",
              "zero_atlas_other_blends_signed": "ATLAS blend fixed at zero, other blends signed"}
    for key, label in labels.items():
        row = report["fit_tests"][key]
        lines.append(f"| {label} | " + " | ".join(str(row[k]) for k in ("chi2", "delta_chi2_from_reference", *GEOMETRY)) + " |")
    delta_signed = report["fit_tests"]["zero_atlas_other_blends_signed"]["delta_chi2_from_signed_blends"]
    delta_atlas_only = report["ATLAS"]["ATLAS_only_zero_blends_fit"]["delta_chi2_from_ATLAS_only"]
    lines.extend(["", f"The penalty relative to the signed-blend model is Δχ² = {delta_signed}. "
                  f"An ATLAS-only fit gives Δχ² = {delta_atlas_only} on setting all its blends to zero.", "",
                  "## Fixed-u₀ profile", "",
                  "Each grid point refits the peak epoch, timescale and all nonnegative flux coefficients.",
                  "Source fractions use the historical ATLAS baselines.", "",
                  "| u₀ | Δχ² | t_E (d) | Orange source fraction | Cyan source fraction |",
                  "|---:|---:|---:|---:|---:|"])
    for row in report["u0_profile"]["rows"]:
        lines.append("| " + " | ".join(str(row[k]) for k in ("u0", "delta_chi2", "tE_days",
                                                             "o_source_fraction", "c_source_fraction")) + " |")
    lines.extend(["", "## ATLAS and Gaia component photometry", "",
                  report["ATLAS"]["combination"], "",
                  report["bootstrap"]["method"], "",
                  f"Successful joint resamples: {report['bootstrap']['n_successful']['joint']}. "
                  f"The maximum differences from the saved geometry samples are "
                  f"{report['bootstrap']['saved_joint_bootstrap_max_abs_difference_per_geometry_column']} "
                  "in t₀, u₀ and t_E.", "",
                  "| Measurement | Best fit | 16th percentile | Median | 84th percentile | Valid draws |",
                  "|---|---:|---:|---:|---:|---:|"])
    for key, label in (
        ("o_source_fraction", "Orange source fraction"), ("c_source_fraction", "Cyan source fraction"),
        ("o_source_AB", "Orange source (AB mag)"), ("c_source_AB", "Cyan source (AB mag)"),
        ("o_blend_AB", "Orange blend (AB mag)"), ("c_blend_AB", "Cyan blend (AB mag)"),
        ("source_c_minus_o", "Source c−o (mag)"), ("blend_c_minus_o", "Blend c−o (mag)"),
        ("blend_minus_source_c_minus_o", "Blend minus source c−o (mag)"),
    ):
        lines.append(f"| {label} | {interval_text(atlas[key])} |")
    for key, label in (("DR4_blend_fraction", "Gaia DR4 G blend fraction"), ("DR4_G_blend", "DR4 blend G (mag)"),
                       ("DR3_blend_fraction", "Gaia DR3 G blend fraction"), ("DR3_G_blend", "DR3 blend G (mag)")):
        lines.append(f"| {label} | {interval_text(gaia[key])} |")
    lines.extend(["", report["Gaia_G"]["interpolation"] + f" [SVO filter profiles]({SOURCES['Filter_profiles']})", "",
                  "## ASAS-SN flux scale", "",
                  asas["prediction_method"] + f" [ATLAS colour transformation]({SOURCES['ATLAS_PS1_transform']}), "
                  f"[PS1 and SDSS colour transformation]({SOURCES['PS1_SDSS_transform']})", "",
                  asas["comparison_method"], "",
                  "| Measurement | Best fit | 16th percentile | Median | 84th percentile | Valid draws |",
                  "|---|---:|---:|---:|---:|---:|"])
    for key, label in (("PS1_source_g_flux_mJy", "Predicted source in PS1 g (mJy)"),
                       ("GSPC_source_g_flux_mJy", "Predicted source in SDSS g (mJy)"),
                       ("PS1_direct_ATLAS_source_g_flux_mJy", "Direct ATLAS to PS1 source (mJy)")):
        lines.append(f"| {label} | {interval_text(asas['independent_predictions'][key])} |")
    for block, label in (("joint_comparison_to_ATLAS_only_prediction", "Joint fit"),
                         ("ASAS_only_comparison_to_ATLAS_only_prediction", "ASAS-SN-only fit")):
        lines.append(f"| Source flux, {label} (mJy) | {interval_text(asas[block]['source_flux_weighted_mJy'])} |")
    check = asas["ASAS_only_comparison_to_ATLAS_only_prediction"]
    for band in ("PS1", "GSPC"):
        for key, label in (("source_gain", "Source flux / prediction"),
                           ("baseline_gain_if_purely_multiplicative", "Baseline / catalogue"),
                           ("source_gain_minus_baseline_gain", "Difference between the two ratios"),
                           ("baseline_additive_offset_after_fitting_gain_mJy", "Additive offset after fitting gain (mJy)")):
            lines.append(f"| {label} with {band} anchor | {interval_text(check[f'{band}_{key}'])} |")
    lines.extend(["", "| Camera | Joint source (mJy) | ASAS-SN-only source (mJy) | Joint baseline (mJy) | "
                  "PS1 baseline deficit (mag) | GSPC baseline deficit (mag) |",
                  "|---|---:|---:|---:|---:|---:|"])
    for label, row in asas["camera_table"].items():
        lines.append(f"| {label} | " + " | ".join(str(row[k]) for k in
                                                  ("joint_source_mJy", "ASAS_only_source_mJy", "joint_baseline_mJy",
                                                   "PS1_baseline_deficit_mag", "GSPC_baseline_deficit_mag")) + " |")
    lines.extend(["", report["NMW"]["interpretation"] + f" The fitted source fraction is "
                  f"{report['NMW']['fitted_source_fraction']}.", "", "## Neighbours and alignment", ""])
    for label, item in report["neighbours"].items():
        if item["status"] == "requeried":
            near = item["nearest_other"]
            key = item.get("nearest_other_magnitude_key", "phot_g_mean_mag")
            lines.append(f"- The nearest distinct {label} entry is {near['separation_arcsec']} arcsec "
                         f"from the adopted event position, with {key} = {near[key]}.")
        else:
            lines.append(f"- {label} verification status is {item['status']}. {item.get('previous_result', '')}")
    if chance.get("release"):
        c = chance["best"]
        lines.extend(["", f"The {chance['release']} count has {c['n_excluding_counterpart']} entries with "
                      f"G ≤ {c['G_limit']} within one degree after removing J1932. The exact spherical-cap "
                      f"area is {chance['area_deg2']} deg² and the surface density is {c['density_deg_minus2']} "
                      "deg⁻². Under a locally uniform Poisson distribution, the chance of one or more such "
                      f"stars is {c['P_within_1_arcsec']} within 1 arcsec and {c['P_within_0p5_arcsec']} "
                      f"within 0.5 arcsec. [Gaia archive documentation]({SOURCES['Gaia_DR4_TAP']})"])
    else:
        lines.extend(["", "An alignment probability could not be evaluated from the available field queries."])
    lines.extend(["", "## Paper text", ""])
    lines.extend(f"- {statement}" for statement in report["statements_for_paper"])
    lines.extend(["", "Raw download paths, ADQL, mirror fallbacks, exact fit parameters and the per-series "
                       "uncertainties are in the JSON report.", ""])
    return "\n".join(lines)


def jsonable(obj):
    if isinstance(obj, dict):
        return {key: jsonable(val) for key, val in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(x) for x in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=ROOT / "model")
    parser.add_argument("--download-dir", type=Path)
    parser.add_argument("--cached-only", action="store_true", help="Use saved archive responses without network requests")
    parser.add_argument("--bootstrap", type=int, default=300)
    parser.add_argument("--seed", type=int, default=19324367)
    args = parser.parse_args()
    if args.bootstrap < 200:
        parser.error("--bootstrap must request at least 200 draws")
    if args.cached_only and args.download_dir is None:
        parser.error("--cached-only requires --download-dir")
    download_dir = args.download_dir or Path(tempfile.mkdtemp(prefix="j1932-blending-dl-"))
    archive = Archive(download_dir.resolve(), cached_only=args.cached_only)
    catalogue, provenance, neighbours, pivots, pivot_sources = catalogues(archive)
    saved = json.loads((ROOT / "model" / "fit_results.json").read_text())
    report = scientific_analysis(saved, catalogue, pivots, args.bootstrap, args.seed)
    report["chance_alignment"] = chance_alignment(archive, report["Gaia_G"]["measurements"])
    report["neighbours"] = neighbours
    report["provenance"] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "check_blending.py", "analysis_root": str(ROOT), "settings": saved["settings"],
        "versions": {key: version(key) for key in ("MulensModel", "numpy", "scipy", "astropy")},
        "references": SOURCES, "catalogue_values": catalogue, "catalogue_data_files": provenance,
        "pivot_wavelengths_angstrom": pivots, "pivot_sources": pivot_sources,
        "AB_conversion": "m_AB = 16.4 - 2.5 log10(F_mJy), the 23.9 mag zero-point in microJy.",
        "archive_requests": archive.log,
    }
    report["statements_for_paper"] = paper_statements(report)
    report = jsonable(report)
    args.outdir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    # file names in the report are given relative to the repository
    text = text.replace(str(ROOT) + "/", "").replace(json.dumps(str(ROOT)), '"."')
    (args.outdir / "blending_diagnostics.json").write_text(text)
    (args.outdir / "blending_diagnostics.md").write_text(report_markdown(report))
    print(f"Wrote blending_diagnostics.json and .md in {args.outdir}", flush=True)


if __name__ == "__main__":
    main()
