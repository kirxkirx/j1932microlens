#!/usr/bin/env python3
"""Compare the J1932 Goodman extraction with resolution-matched MILES v9.1.

Use the microlens virtual environment with -I. Inputs are read from the project
and from --download-dir. Missing library files are fetched from IAC or VizieR.
An ADS lookup uses ADS_API_TOKEN if a cached response is unavailable.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import astropy
import matplotlib
import numpy as np
import scipy
from astropy.io import fits
from numpy.polynomial.legendre import legvander
from scipy.optimize import brentq, curve_fit
from scipy.sparse import csr_matrix

ANALYSIS = Path(__file__).resolve().parent
OUTPUT = ANALYSIS / "model" / "spectral_classification"
FIT_RANGE = (4000., 7150.)
DEGREE = 10
N_BLOCK = 20
C_KMS = 299792.458
FWHM_MILES = 2.50
SIGMA_TO_FWHM = np.sqrt(8 * np.log(2))
RED_BAND = (5600., 7150.)
BLEND = 0.26
MAX_DT = 500.
TIGHT_DT = 300.
MASKS = (
    (5570., 5586., "Residual [O I] 5577 sky line"),
    (5878., 5906., "Na I D, including interstellar absorption and possible sky residuals"),
    (6270., 6320., "Telluric O2, [O I] 6300 sky line, and the 6284 DIB"),
    (6358., 6370., "Residual [O I] 6364 sky line"),
    (6855., 6940., "Telluric O2 B band"),
)
DIB_MASKS = (
    (4415., 4445., "4428 DIB"), (5774., 5786., "5780 DIB"),
    (5794., 5800., "5797 DIB"), (6610., 6618., "6614 DIB"),
)
CLASSES = {
    "dwarf": "log g ≥ 4.0",
    "subgiant": "3.5 ≤ log g < 4.0",
    "giant": "log g ≤ 3.0",
    "intermediate": "3.0 < log g < 3.5",
}
COMPARISONS = (
    ("giant", "dwarf"), ("subgiant", "dwarf"), ("giant", "subgiant"),
    ("intermediate", "dwarf"),
)
WINDOWS = {
    "Sr II 4077 and Fe I": (4029., 4090.),
    "CN 4216 and Ca I 4227": (4185., 4255.),
    "MgH and Mg I b": (5050., 5215.),
    "Fe and Ca blends": (5233., 5425.),
    "Na I D": (5860., 5949.),
    "Ca I 6162 blend": (6138., 6186.),
}
# Blue and red sidebands bracket the central feature band. Standard Lick
# bandpasses are evaluated at the Goodman resolution, without a Lick correction.
INDICES = {
    "Ca4227": (4211., 4219.75, 4222.25, 4234.75, 4241., 4251., "Å"),
    "CN4216_blend": (4185., 4198., 4206., 4221., 4241., 4255., "Å"),
    "Ca4455": (4445.875, 4454.625, 4452.125, 4474.625, 4477.125, 4492.125, "Å"),
    "Hbeta": (4827.875, 4847.875, 4847.875, 4876.625, 4876.625, 4891.625, "Å"),
    "Mg1": (4895.125, 4957.625, 5069.125, 5134.125, 5301.125, 5366.125, "mag"),
    "Mg2": (4895.125, 4957.625, 5154.125, 5196.625, 5301.125, 5366.125, "mag"),
    "Mgb": (5142.625, 5161.375, 5160.125, 5192.625, 5191.375, 5206.375, "Å"),
    "Fe5270": (5233.15, 5248.15, 5245.65, 5285.65, 5285.65, 5318.15, "Å"),
    "Fe5335": (5304.625, 5315.875, 5312.125, 5352.125, 5353.375, 5363.375, "Å"),
    "Fe5406": (5376.25, 5387.5, 5387.5, 5415., 5415., 5425., "Å"),
    "NaD": (5860.625, 5875.625, 5876.875, 5909.375, 5922.125, 5948.125, "Å"),
    "Ca6162_blend": (6140., 6150., 6155., 6170., 6175., 6185., "Å"),
    "Halpha": (6515., 6540., 6553., 6573., 6585., 6610., "Å"),
}
CITATIONS = {
    "classification_book": "2009ssc..book.....G",
    "low_resolution_atlas": "1984ApJS...56..257J",
    "miles": "2006MNRAS.371..703S",
    "miles_v91_resolution": "2011A&A...532A..95F",
    "v91_parameters": "2007MNRAS.374..664C",
    "P11_parameters": "2011A&A...531A.165P",
    "GP21_parameters": "2021MNRAS.505.4496G",
    "lick_indices": "1994ApJS...94..687W",
    "lick_definitions": "1998ApJS..116....1T",
    "der_snr": "2008ASPC..394..505S",
    "superseded_classification_reference": "1998A&AS..128..485M",
}
IAC = "https://research.iac.es/proyecto/miles/media/tarfiles/Stellar_Libraries/"
VIZIER = (
    "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
    "https://vizier.cds.unistra.fr/viz-bin/asu-tsv",
)


def vizier_urls(catalog):
    query = urlencode({"-source": catalog, "-out.max": "unlimited", "-out.all": ""})
    return tuple(f"{server}?{query}" for server in VIZIER)


REMOTE = {
    "miles_tar": ("MILES_library_v9.1_FITS.tar.gz", (IAC + "MILES_library_v9.1_FITS.tar.gz",)),
    "miles_parameters": ("paramsMILES_v9.1.txt", (IAC + "paramsMILES_v9.1.txt",)),
    "P11": ("p11.tsv", vizier_urls("J/A+A/531/A165/param")),
    "GP21_field": ("gp21-field.tsv", vizier_urls("J/MNRAS/505/4496/table6")),
    "GP21_cluster": ("gp21-cluster.tsv", vizier_urls("J/MNRAS/505/4496/table8")),
}
CACHE_HASHES = {
    "miles_tar": "26d3744e09e0d034006f4ea92ba1a373bde97ef0b3ea20885787c1ef1eddbf17",
    "miles_parameters": "04d49b07b4cca6a321559747c0c728ce3ea2e29610ab011df6e2950528b5c35f",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cached_files(root, name):
    return sorted(root.glob(f"*/{name}"), key=lambda path: path.stat().st_mtime, reverse=True)


def input_valid(key, path):
    if key in CACHE_HASHES:
        return sha256(path) == CACHE_HASHES[key]
    return path.stat().st_size > 10000 and "\tTeff\t" in path.read_text(errors="replace")


def fetch_input(key, root):
    file_name, urls = REMOTE[key]
    for path in cached_files(root, file_name):
        if input_valid(key, path):
            return path
    errors = []
    for url in urls:
        for _ in range(2):
            folder = Path(tempfile.mkdtemp(prefix=f"{key}-", dir=root))
            path = folder / file_name
            try:
                with urlopen(url, timeout=30) as response, path.open("wb") as output:
                    shutil.copyfileobj(response, output)
                if input_valid(key, path):
                    return path
                errors.append(f"{url} returned unexpected content")
            except (URLError, OSError) as exc:
                errors.append(f"{url} failed ({exc})")
            path.unlink(missing_ok=True)
    raise RuntimeError(f"Could not retrieve {key}. " + ". ".join(errors))


def verified_ads(root, explicit, token):
    candidates = [explicit] if explicit else cached_files(root, "records.json")
    failures = []
    if not candidates and token:
        q = "bibcode:(" + " OR ".join(f'"{b}"' for b in CITATIONS.values()) + ")"
        query = urlencode({"q": q, "fl": "bibcode,title,author,year,doi,pub,doctype", "rows": 50})
        endpoint = "https://api.adsabs.harvard.edu/v1/search/query"
        for _ in range(2):
            folder = Path(tempfile.mkdtemp(prefix="ads-", dir=root))
            path = folder / "records.json"
            try:
                request = Request(f"{endpoint}?{query}", headers={"Authorization": f"Bearer {token}"})
                with urlopen(request, timeout=25) as response:
                    path.write_bytes(response.read())
                candidates = [path]
                break
            except (URLError, OSError) as exc:
                failures.append(f"ADS API request failed ({exc})")
    for path in candidates:
        try:
            response = json.loads(path.read_text())
            records = {doc["bibcode"]: doc for doc in response["response"]["docs"]}
            if set(CITATIONS.values()) <= records.keys():
                return {
                    "source": "NASA ADS search API",
                    "input": {"path": str(path), "sha256": sha256(path)},
                    "records": {role: records[code] for role, code in CITATIONS.items()},
                }
            failures.append(f"Missing requested bibcodes in {path}")
        except (OSError, ValueError, KeyError) as exc:
            failures.append(f"Could not read ADS response {path} ({exc})")
    return {"records": {}, "failures": failures or ["No ADS API response or token was available"]}


def load_goodman(path):
    with fits.open(path) as archive:
        header = archive[0].header.copy()
        spectrum = np.asarray(archive[0].data, dtype=float)
    if spectrum.ndim != 3 or spectrum.shape[:2] != (4, 1) or header.get("DC-FLAG") != 0:
        raise ValueError("Expected four IRAF bands and a linear wavelength solution")
    pixels = np.arange(spectrum.shape[-1]) + 1 - header["CRPIX1"]
    w = header["CRVAL1"] + header["CD1_1"] * pixels
    return w, spectrum[:, 0], header


def load_miles(path):
    spectra = {}
    wave = None
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            match = re.fullmatch(r"s(\d{4})\.fits", Path(member.name).name)
            if not member.isfile() or not match:
                continue
            file_stream = archive.extractfile(member)
            with fits.open(io.BytesIO(file_stream.read())) as sample:
                h = sample[0].header
                flux = np.asarray(sample[0].data, dtype=float).ravel()
                grid = h["CRVAL1"] + h["CDELT1"] * (np.arange(flux.size) + 1 - h["CRPIX1"])
            if wave is None:
                wave = grid
            if grid.shape != wave.shape or not np.allclose(grid, wave, rtol=0, atol=1e-6):
                raise ValueError(f"MILES wavelength grid differs in {member.name}")
            ident = int(match[1])
            if ident in spectra:
                raise ValueError(f"Duplicate MILES number {ident}")
            spectra[ident] = flux
    if len(spectra) != 985:
        raise ValueError(f"Expected 985 MILES spectra and found {len(spectra)}")
    ids = np.array(sorted(spectra))
    return wave, ids, np.stack([spectra[ident] for ident in ids])


def clean_library(w, ids, spectra):
    keep, repaired, excluded = [], {}, {}
    lo, hi = FIT_RANGE[0] - 30, FIT_RANGE[1] + 50
    inside = (w >= lo) & (w <= hi)
    for ident, flux in zip(ids, spectra, strict=True):
        good = np.isfinite(flux) & (flux > 0)
        idx = np.flatnonzero(good)
        if idx.size < 11 or not (w[idx[5]] <= lo and w[idx[-6]] >= hi):
            excluded[int(ident)] = "Positive, padded wavelength range does not span the fitting window"
            continue
        bad = np.flatnonzero(inside & ~good)
        if bad.size:
            runs = np.split(bad, np.flatnonzero(np.diff(bad) > 1) + 1)
            if max(run.size for run in runs) > 3:
                excluded[int(ident)] = "Gap of more than three bad samples in the padded fitting window"
                continue
            repaired[int(ident)] = int(bad.size)
        flux[~good] = np.interp(w[~good], w[good], flux[good])
        keep.append(ident)
    good_rows = np.isin(ids, keep)
    return ids[good_rows], spectra[good_rows], excluded, repaired


def as_float(value):
    try:
        return float(value)
    except ValueError:
        return np.nan


def miles_parameters(path):
    entries = {}
    for line in path.read_text().splitlines()[3:]:
        match = re.match(r"^(.{22})\s*(\d{4})\s", line)
        if match:
            entries[int(match[2])] = (
                match[1].strip(), line[36:51].strip(),
                [as_float(value) for value in line[51:].split()[:3]],
            )
    if len(entries) != 985 or any(len(entry[2]) != 3 for entry in entries.values()):
        raise ValueError("Unexpected MILES v9.1 parameter table")
    return entries


def vizier_parameters(path, id_column):
    lines = [line for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]
    rows = csv.DictReader([lines[0], *lines[3:]], delimiter="\t")
    entries = {}
    for row in rows:
        ident = row[id_column].strip()
        if ident.isdigit():
            values = [as_float(row[key].strip()) for key in ("Teff", "logg", "[Fe/H]")]
            entries[int(ident)] = (values, row.get("Flag", "").strip())
    if not entries:
        raise ValueError(f"Missing parameter data in {path}")
    return entries


def classes(parameters):
    g = parameters[:, 1]
    good = np.all(np.isfinite(parameters), axis=1)
    return {
        "dwarf": good & (g >= 4.),
        "subgiant": good & (g >= 3.5) & (g < 4.),
        "giant": good & (g <= 3.),
        "intermediate": good & (g > 3.) & (g < 3.5),
    }


def class_labels(parameters):
    labels = np.full(len(parameters), "", dtype="U12")
    for label, select in classes(parameters).items():
        labels[select] = label
    return labels


def band_mask(w, band):
    return (w >= band[0]) & (w <= band[1])


def fit_mask(w, flux, sigma, limits=FIT_RANGE, extra=()):
    good = band_mask(w, limits) & np.isfinite(flux) & (flux > 0) & np.isfinite(sigma) & (sigma > 0)
    for mask in (*MASKS, *extra):
        good &= ~band_mask(w, mask)
    return good


def broaden(w, data, fwhm_5500, slope, pixel_step):
    # The fitted target FWHM is an effective sampled width. Remove the MILES
    # FWHM and the variance of the output top-hat before adding a Gaussian.
    fwhm = fwhm_5500 + slope * (w - 5500.) / 1000.
    variance = (fwhm**2 - FWHM_MILES**2) / SIGMA_TO_FWHM**2 - pixel_step**2 / 12
    if np.any(variance <= 0):
        raise ValueError("Target line width must exceed the library and output pixel widths")
    sigma = np.sqrt(variance) / (w[1] - w[0])
    half = int(np.ceil(5 * sigma.max()))
    offsets = np.arange(-half, half + 1)
    rows = np.arange(w.size)
    kernel = np.exp(-0.5 * (offsets[np.newaxis, :] / sigma[:, np.newaxis])**2)
    kernel /= kernel.sum(axis=1, keepdims=True)
    matrix = csr_matrix((
        kernel.ravel(), (np.repeat(rows, offsets.size),
                         np.clip(rows[:, np.newaxis] + offsets, 0, w.size - 1).ravel()),
    ), shape=(w.size, w.size))
    return (matrix @ data.T).T


def integrals(w, spectra):
    area = np.diff(w) * (spectra[:, 1:] + spectra[:, :-1]) * 0.5
    return np.column_stack([np.zeros(len(spectra)), np.cumsum(area, axis=1)])


def rebin(w, spectra, integral, centers, width, velocity):
    """Average the piecewise-linear spectrum over each shifted output pixel."""
    scale = 1. + velocity / C_KMS
    edges = np.array([centers - width / 2, centers + width / 2]) / scale
    i = np.clip(np.searchsorted(w, edges) - 1, 0, w.size - 2)
    offset = edges - w[i]
    ramp = offset / (w[i + 1] - w[i])
    values = integral[:, i] + offset * (
        spectra[:, i] + (spectra[:, i + 1] - spectra[:, i]) * ramp / 2
    )
    return (values[:, 1, :] - values[:, 0, :]) / (width / scale)


def degrade_to_pixels(lib_w, lib, w, step, width, slope, velocity):
    smeared = broaden(lib_w, lib, width, slope, step)
    return rebin(lib_w, smeared, integrals(lib_w, smeared), w, step, velocity)


def basis(w, limits, degree):
    lo, hi = limits
    return legvander(2 * (w - lo) / (hi - lo) - 1, degree)


class BlockFit:
    """Profile f(lambda) = T(lambda) * P(lambda) by weighted least squares."""

    def __init__(self, wave, flux, noise, limits, degree, n_blocks):
        self.design = basis(wave, limits, degree)
        self.blocks = np.array_split(np.arange(wave.size), n_blocks)
        self.ranges = [[float(wave[block[0]]), float(wave[block[-1]])] for block in self.blocks]
        weight = 1 / noise**2
        self.power = np.array([np.sum(weight[i] * flux[i]**2) for i in self.blocks])
        self.linear, self.quadratic = [], []
        for i in self.blocks:
            x = self.design[i]
            self.linear.append(x * (weight[i] * flux[i])[:, None])
            self.quadratic.append((x[:, :, None] * x[:, None, :] * weight[i, None, None]).reshape(len(i), -1))

    def batch(self, templates, drop=False):
        count, n_blocks, p = len(templates), len(self.blocks), self.design.shape[1]
        gram = np.empty((count, n_blocks, p, p))
        rhs = np.empty((count, n_blocks, p))
        for k, i in enumerate(self.blocks):
            t = templates[:, i]
            gram[:, k] = ((t * t) @ self.quadratic[k]).reshape(count, p, p)
            rhs[:, k] = t @ self.linear[k]
        g_all, h_all = gram.sum(axis=1), rhs.sum(axis=1)
        coefficients = np.linalg.solve(g_all, h_all[..., None])[..., 0]
        chi2 = self.power.sum() - np.einsum("na,na->n", h_all, coefficients)
        result = {"loss": chi2, "coefficients": coefficients}
        if drop:
            g_train = g_all[:, None] - gram
            h_train = h_all[:, None] - rhs
            train_coeff = np.linalg.solve(g_train, h_train[..., None])[..., 0]
            result["train"] = (self.power.sum() - self.power)[None, :] - np.einsum(
                "nka,nka->nk", h_train, train_coeff
            )
            result["test"] = self.power[None, :] - 2 * np.einsum("nka,nka->nk", rhs, train_coeff)
            result["test"] += np.einsum("nka,nkab,nkb->nk", train_coeff, gram, train_coeff)
        return result

    def fit(self, templates, drop=False):
        chunks = [self.batch(templates[i:i + 256], drop) for i in range(0, len(templates), 256)]
        return {key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]}


def sky_widths(w, sky):
    def model(x, amplitude, center, sigma, level, slope):
        return amplitude * np.exp(-0.5 * ((x - center) / sigma)**2) + level + slope * (x - center)

    results = {}
    for label, center in (("OI_5577", 5577.338), ("OI_6300", 6300.304), ("OI_6364", 6363.776)):
        region = np.abs(w - center) <= 14
        x, y = w[region], sky[region]
        baseline = np.median(y)
        bounds = ([0, center - 3, 0.4, -np.inf, -np.inf], [np.inf, center + 3, 8, np.inf, np.inf])
        try:
            p, cov = curve_fit(model, x, y, p0=[y.max() - baseline, center, 3, baseline, 0], bounds=bounds)
            fwhm = SIGMA_TO_FWHM * p[2]
            results[label] = {"nominal_A": center, "center_offset_A": p[1] - center, "fwhm_A": fwhm,
                              "fwhm_fit_error_A": SIGMA_TO_FWHM * np.sqrt(cov[2, 2]), "R": center / fwhm}
        except (RuntimeError, ValueError) as exc:
            results[label] = {"fit_failure": str(exc)}
    return results


def calibrate_resolution(lib_w, spectra, w, flux, sigma, step):
    fitter = BlockFit(w, flux, sigma, FIT_RANGE, DEGREE, 1)
    preliminary = degrade_to_pixels(lib_w, spectra, w, step, 6.5, 0., -20.)
    top = np.argsort(fitter.fit(preliminary)["loss"])[:30]
    lib = spectra[top]
    w_grid = np.round(np.arange(5.8, 7.21, .1), 1)
    slope_grid = np.round(np.arange(-.4, 1.01, .1), 1)
    vel_grid = np.arange(-50., 15.1, 2.5)
    score = np.empty((w_grid.size, slope_grid.size, vel_grid.size))
    for i, width in enumerate(w_grid):
        for j, slope in enumerate(slope_grid):
            smeared = broaden(lib_w, lib, width, slope, step)
            integral = integrals(lib_w, smeared)
            for k, velocity in enumerate(vel_grid):
                pixels = rebin(lib_w, smeared, integral, w, step, velocity)
                chi2 = fitter.batch(pixels)["loss"]
                score[i, j, k] = np.partition(chi2, 9)[:10].sum()
    i, j, k = np.unravel_index(score.argmin(), score.shape)
    return w_grid[i], slope_grid[j], vel_grid[k], {
        "width_A": w_grid.tolist(), "width_slope_per_1000_A": slope_grid.tolist(),
        "shift_kms": vel_grid.tolist(),
        "minimum_at_grid_edge": any(i in (0, n - 1) for i, n in zip((i, j, k), score.shape, strict=True)),
        "objective": "Sum of the ten smallest profiled IRAF-weighted losses among 30 shortlisted spectra",
    }


def run_fit(w, flux, sigma, templates, limits=FIT_RANGE, degree=DEGREE, n_blocks=N_BLOCK, extra=(), use_floor=True):
    good = fit_mask(w, flux, sigma, limits, extra)
    x, y, stat = w[good], flux[good], sigma[good]
    t = templates[:, good]
    ndof = x.size - degree - 1
    original_fit = BlockFit(x, y, stat, limits, degree, n_blocks)
    raw = original_fit.fit(t)
    best = int(raw["loss"].argmin())
    m = t[best] * (original_fit.design @ raw["coefficients"][best])
    r = y - m

    def excess(floor):
        return np.sum(r**2 / (stat**2 + (floor * m)**2)) - ndof

    floor = brentq(excess, 0, 1, xtol=1e-13) if use_floor and excess(0) > 0 else 0.
    effective = np.hypot(stat, floor * m)
    fitter = BlockFit(x, y, effective, limits, degree, n_blocks) if floor else original_fit
    scores = fitter.fit(t, drop=True)
    return {"good": good, "w": x, "fitter": fitter, "scores": scores, "floor": floor,
            "raw_best_chi2": raw["loss"][best], "ndof": ndof, "effective": effective,
            "degree": degree, "limits": limits}


def jackknife_sigma(samples):
    k = samples.shape[-1]
    adjusted = samples - samples.mean(axis=-1, keepdims=True)
    return np.sqrt(k / (k - 1) * np.sum(adjusted**2, axis=-1))


def cross_validation(differences):
    k = len(differences)
    err = np.sqrt(k * np.var(differences, ddof=1))
    delta = differences.sum()
    return {"delta_chi2": delta, "block_scatter_se": err, "ratio": delta / err if err else None,
            "blocks_favoring_second": int((differences > 0).sum()), "n_blocks": k,
            "per_block_delta_chi2": differences.tolist()}


def compare_classes(scores, memberships):
    minima, details = {}, {}
    block = np.arange(scores["train"].shape[1])
    for group, select in memberships.items():
        eligible = np.flatnonzero(select)
        if not eligible.size:
            continue
        i = int(eligible[scores["loss"][eligible].argmin()])
        j = eligible[scores["train"][eligible].argmin(axis=0)]
        minima[group] = i
        details[group] = {"n": eligible.size, "j": j, "train": scores["train"][j, block],
                          "test": scores["test"][j, block]}
    pairs = {}
    for a, b in COMPARISONS:
        if a not in minima or b not in minima:
            continue
        A, B = details[a], details[b]
        delta = scores["loss"][minima[a]] - scores["loss"][minima[b]]
        deletes = A["train"] - B["train"]
        se = jackknife_sigma(deletes)
        test = A["test"] - B["test"]
        pairs[f"{a}-{b}"] = {
            "delta_chi2": delta, "jackknife_se": se, "jackknife_ratio": delta / se if se else None,
            "delete_block_delta_chi2": deletes.tolist(),
            "cross_validation_all": cross_validation(test),
            "cross_validation_interior": cross_validation(test[1:-1]),
        }
    return minima, details, pairs


def normalizations(w, step, pixels):
    weights = overlap_weights(w, step, RED_BAND)
    return pixels / (pixels @ weights / weights.sum())[:, None]


def overlap_weights(w, step, window):
    low, high = window
    return np.maximum(0., np.minimum(w + step / 2, high) - np.maximum(w - step / 2, low))


def scan_composites(w, step, templates, parameters, base):
    labels = class_labels(parameters)
    temperature = parameters[:, 0]
    good = base["good"]
    fitter = base["fitter"]
    known = np.flatnonzero(labels != "")
    source_cells, blend_cells = np.where(
        np.abs(temperature[known, None] - temperature[None, known]) <= MAX_DT
    )
    source, blend = known[source_cells], known[blend_cells]
    # Permit the same shape twice. These diagonal pairs encode the limiting case
    # of indistinguishable components and recover the single-template models.
    normalized = normalizations(w, step, templates)
    t = normalized[:, good]
    loss, train, test = [], [], []
    for start in range(0, source.size, 256):
        sl = slice(start, start + 256)
        mix = (1 - BLEND) * t[source[sl]] + BLEND * t[blend[sl]]
        scores = fitter.batch(mix, drop=True)
        loss.append(scores["loss"])
        train.append(scores["train"])
        test.append(scores["test"])
    scores = {"loss": np.concatenate(loss), "train": np.concatenate(train), "test": np.concatenate(test)}
    return source, blend, labels, normalized, scores


def allowable_temperature(values, scores, best, selection):
    delta = scores["loss"] - scores["loss"][best]
    se = jackknife_sigma(scores["train"] - scores["train"][best])
    ratio = np.full(delta.shape, np.inf)
    np.divide(delta, se, where=se > 0, out=ratio)
    ratio[(se == 0) & (delta <= 1e-8)] = 0
    accepted = selection & (ratio < 2.)
    return {
        "n_pairs": int(accepted.sum()),
        **{f"{key}_range_K": [values[key][accepted].min(), values[key][accepted].max()] for key in values},
    }, ratio


def temperature_profile(values, scores, selected, bin_step=100):
    # For a descriptive temperature profile, refit class and blend selection
    # in each deletion at each temperature. Use the same bins for every fold.
    y = values["light_weighted"]
    full, train = scores["loss"][selected], scores["train"][selected]
    optimum = full.min()
    optimum_delete = np.min(train, axis=0)
    x = y[selected]
    lo = int(np.floor(x.min() / bin_step) * bin_step)
    hi = int(np.ceil(x.max() / bin_step) * bin_step) + bin_step
    rows = []
    for lower in range(lo, hi, bin_step):
        inside = (x >= lower) & (x < lower + bin_step)
        if not inside.any():
            continue
        delta = full[inside].min() - optimum
        se = jackknife_sigma(np.min(train[inside], axis=0) - optimum_delete)
        rows.append({"bin_low_K": lower, "bin_high_K": lower + bin_step,
                     "n_pairs": int(inside.sum()), "delta_chi2": delta,
                     "jackknife_se": se, "jackknife_ratio": delta / se if se else (0. if delta <= 1e-8 else None)})
    return rows


def template_info(i, ids, catalog, parameters, pset="v91"):
    ident = int(ids[i])
    t, g, z = parameters[pset][i]
    label = class_labels(parameters[pset][i:i + 1])[0]
    return {
        "miles_id": f"s{ident:04d}", "star": catalog[ident][0],
        "catalog_spectral_type": catalog[ident][1], "gravity_bin": str(label),
        "teff_K": float(t), "logg_cgs": float(g), "feh_dex": float(z),
    }


def single_result(scores, fit_groups, get_template):
    rows = {}
    for pset, membership in fit_groups.items():
        minima, details, pairs = compare_classes(scores, membership)
        fits = {}
        for label, j in minima.items():
            record = details[label]
            fits[label] = {
                **get_template(j, pset), "gravity_bin_definition": CLASSES[label],
                "n_templates": record["n"], "chi2": scores["loss"][j],
                "train_selected_ids": [get_template(i, pset)["miles_id"] for i in record["j"]],
            }
        rows[pset] = {"best": fits, "pairwise": pairs}
    return rows


def composite_result(w, step, templates, params, base, get_template):
    source, blend, labels, normalized, scores = scan_composites(w, step, templates, params, base)
    good = base["good"]
    t1, t2 = params[source, 0], params[blend, 0]
    weighted_temperature = (74 * t1 + 26 * t2) / 100
    temp = {"source": t1, "blend": t2, "light_weighted": weighted_temperature}
    source_cls = labels[source]
    blend_cls = labels[blend]

    def best_pair(row):
        return {
            "source": get_template(source[row]), "blend": get_template(blend[row]),
            "light_weighted_template_temperature_K": temp["light_weighted"][row],
            "chi2": scores["loss"][row],
        }

    results = {
        "red_normalization_band_A": list(RED_BAND), "source_fraction": 1 - BLEND, "blend_fraction": BLEND,
        "parameter_catalog": "v91", "common_shift": True, "n_pairs": source.size,
        "temperature_definition": "0.74 × catalog source Teff + 0.26 × catalog blend Teff",
        "acceptance_definition": "For each pair, full Δχ² relative to the best allowed pair divided by the block-jackknife SE, with each pair's continuum refitted. Retain values below 2.",
    }

    for dt in (MAX_DT, TIGHT_DT):
        selected = np.abs(t1 - t2) <= dt
        best = int(np.flatnonzero(selected)[scores["loss"][selected].argmin()])
        groups = {label: (source_cls == label) & selected for label in CLASSES}
        minima, selections, comparisons = compare_classes(scores, groups)
        temperature_range, ratios = allowable_temperature(temp, scores, best, selected)
        accepted = selected & (ratios < 2)
        candidates = np.flatnonzero(accepted)
        endpoints = [candidates[temp["light_weighted"][accepted].argmin()],
                     candidates[temp["light_weighted"][accepted].argmax()]]
        temperature_range["endpoint_pairs"] = [
            best_pair(i) | {"delta_chi2": scores["loss"][i] - scores["loss"][best], "jackknife_ratio": ratios[i]}
            for i in endpoints
        ]
        temperature_range["by_source_class"] = {
            label: {
                "n_pairs": int(accept.sum()),
                **{f"{key}_range_K": [v[accept].min(), v[accept].max()] for key, v in temp.items()},
            }
            for label, group in groups.items() if (accept := (group & (ratios < 2.))).any()
        }
        pair_types = {}
        for s in CLASSES:
            for b in CLASSES:
                ix = np.flatnonzero(groups[s] & (blend_cls == b))
                if ix.size:
                    j = int(ix[scores["loss"][ix].argmin()])
                    pair_types[f"{s}+{b}"] = best_pair(j)
        single = base["scores"]
        delta_single = single["loss"].min() - scores["loss"][best]
        delta_se = jackknife_sigma(single["train"].min(axis=0) - scores["train"][selected].min(axis=0))
        best_class_temperatures = [temp["light_weighted"][j] for j in minima.values()]
        delete_class_temperatures = {
            label: {f"{key}_range_K": [v[rows["j"]].min(), v[rows["j"]].max()] for key, v in temp.items()}
            for label, rows in selections.items()
        }
        results[str(int(dt))] = {
            "max_component_delta_teff_K": dt, "n_pairs": int(selected.sum()), "best": best_pair(best),
            "best_by_source_class": {label: best_pair(j) for label, j in minima.items()},
            "best_by_class_pair": pair_types, "source_class_pairwise": comparisons,
            "best_per_class_light_weighted_range_K": [min(best_class_temperatures), max(best_class_temperatures)],
            "delete_block_best_by_source_class": delete_class_temperatures,
            "delete_block_best_per_class_light_weighted_range_K": [
                min(rows["light_weighted_range_K"][0] for rows in delete_class_temperatures.values()),
                max(rows["light_weighted_range_K"][1] for rows in delete_class_temperatures.values()),
            ],
            "compatible_pairs": temperature_range,
            "improvement_over_single": {"delta_chi2": delta_single, "jackknife_se": delta_se,
                                       "jackknife_ratio": delta_single / delta_se if delta_se else None},
            "light_weighted_profile_100K_bins": temperature_profile(temp, scores, selected),
        }
        print(f"Composite |ΔTeff| ≤ {dt:g} K. {int(selected.sum())} pairs. "
              f"Best {results[str(int(dt))]['best']['source']['miles_id']} + "
              f"{results[str(int(dt))]['best']['blend']['miles_id']}. "
              f"Compatible weighted temperatures {temperature_range['light_weighted_range_K']}.", flush=True)

    best = int(scores["loss"].argmin())
    models = {}
    minima, _, _ = compare_classes(scores, {label: source_cls == label for label in CLASSES})
    for label, row in minima.items():
        t = (1 - BLEND) * normalized[source[row]] + BLEND * normalized[blend[row]]
        full = base["fitter"].batch(t[good][None, :])
        models[label] = t * (basis(w, base["limits"], base["degree"]) @ full["coefficients"][0])
    plot_data = {"light_weighted": temp["light_weighted"], "loss": scores["loss"] - scores["loss"][best],
                 "source_class": source_cls, "models": models}
    return results, plot_data


def difference_noise(x):
    return 0.6052697 * np.median(np.abs(2 * x[2:-2] - x[:-4] - x[4:]))


def residual_noise(w, f, sig, model, base):
    out = {}
    for center in (5500., 6500.):
        use = band_mask(w, (center - 50, center + 50)) & base["good"]
        f0 = f[use]
        resid = f0 - model[use]
        out[str(int(center))] = {
            "window_A": [center - 50, center + 50], "n_native_pixels": int(use.sum()),
            "median_f_over_iraf_sigma": np.median(f0 / sig[use]),
            "median_f_over_residual_der_sigma": np.median(f0) / difference_noise(resid),
            "median_f_over_residual_rms": np.median(f0) / np.std(resid, ddof=1),
            "residual_rms_over_median_flux": np.std(resid, ddof=1) / np.median(f0),
        }
    good = base["good"]
    resid = np.full(w.shape, np.nan)
    r0 = (f[good] - model[good]) / base["effective"]
    resid[good] = r0 - r0.mean()
    acf = [1.]
    for lag in range(1, 26):
        valid = good[lag:] & good[:-lag]
        a, b = resid[lag:][valid], resid[:-lag][valid]
        acf.append((a @ b) / np.sqrt((a @ a) * (b @ b)))
    fractional = (f[good] - model[good]) / model[good]
    scatter = {
        "fractional_residual_rms": np.sqrt(np.mean(fractional**2)),
        "fractional_residual_scaled_mad": 1.4826 * np.median(np.abs(fractional - np.median(fractional))),
        "native_pixel_residual_acf_lags_0_to_25": acf,
    }
    return out, scatter


def line_index(w, width, data, d):
    b0, b1, l0, l1, r0, r1, unit = d
    blue = overlap_weights(w, width, (b0, b1))
    red = overlap_weights(w, width, (r0, r1))
    core = overlap_weights(w, width, (l0, l1))
    xb, xr = (b0 + b1) / 2, (r0 + r1) / 2
    fb, fr = (data @ blue) / blue.sum(), (data @ red) / red.sum()
    use = core > 0
    cont = fb[..., None] + (fr - fb)[..., None] * (w[use] - xb) / (xr - xb)
    weighted = (data[..., use] / cont) @ core[use]
    if unit == "Å":
        return core.sum() - weighted
    return -2.5 * np.log10(weighted / core.sum())


def sr_ratio(w, width, data):
    # Ratio of mean residual intensities near the line cores. At this resolution
    # the measured bands are blends, including those centered on the Fe lines.
    core_flux = []
    for center in (4045.81, 4063.59, 4077.71):
        overlap = overlap_weights(w, width, (center - 2.5, center + 2.5))
        core_flux.append((data @ overlap) / overlap.sum())
    return core_flux[2] / ((core_flux[0] + core_flux[1]) / 2)


def line_results(w, step, f, sigma, templates, opt, params, minima, responses, models, base, shift):
    factor = 1 + shift / C_KMS
    use = band_mask(w, FIT_RANGE)
    wr = w[use] / factor
    fr = f[use] / responses[opt][use]
    sr = sigma[use] / responses[opt][use]
    tr = templates[:, use]
    width = step / factor
    rng = np.random.default_rng(1932)
    draws = fr + rng.standard_normal((1000, wr.size)) * sr
    labels = class_labels(params)
    t, _, feh = params.T
    local = (t >= 4800) & (t <= 5600) & (feh >= -1) & (feh <= 0.2)
    indices = {}
    for name in ["Sr4077_Fe_cores", *INDICES]:
        if name in INDICES:
            d = INDICES[name]
            def measure(x):
                return line_index(wr, width, x, d)
            unit = d[-1]
        else:
            def measure(x):
                return sr_ratio(wr, width, x)
            unit = "ratio"
        values = measure(tr)
        obs = measure(fr)
        per_response = [measure(f[use] / r[use]) for r in responses.values()]
        indices[name] = {
            "measured": obs, "unit": unit, "iraf_noise_only_mc_sigma": np.std(measure(draws), ddof=1),
            "observed_range_over_class_continua": [min(per_response), max(per_response)],
            "best_single_by_class": {label: values[j] for label, j in minima.items()},
            "local_library_percentiles_16_50_84": {
                label: {"n": int(m.sum()), "values": np.percentile(values[m], [16, 50, 84]).tolist()}
                for label in CLASSES if (m := (local & (labels == label))).any()
            },
        }
        if name in INDICES:
            indices[name]["bandpass_A"] = list(INDICES[name][:6])
    indices["NaD"]["used_for_classification"] = False
    indices["Sr4077_Fe_cores"]["core_centers_rest_A"] = [4045.81, 4063.59, 4077.71]
    indices["Sr4077_Fe_cores"]["half_width_A"] = 2.5
    resids = {label: (f[base["good"]] - model[base["good"]]) / base["effective"] for label, model in models.items()}
    windows = {}
    for label, band in WINDOWS.items():
        fit_pixels = band_mask(w[base["good"]], band)
        band_loss = {group: (diff[fit_pixels]**2).sum() for group, diff in resids.items()}
        windows[label] = {
            "window_observed_A": list(band),
            "included_pixels": int(fit_pixels.sum()),
            "partial_chi2_at_full_fit": band_loss,
            "partial_delta_chi2_giant_minus_dwarf": band_loss["giant"] - band_loss["dwarf"],
            "NaD_core_masked": label == "Na I D",
        }
    return {"line_indices": indices, "feature_windows": windows,
            "index_reference_sample": {"teff_K": [4800, 5600], "feh_dex": [-1, 0.2]}}


def sensitivity(w, flux, raw, sig, templates, lib_w, lib, step, width, slope, shift, baseline, fit_groups, get_template):
    blue_gravity = ((4030., 4260., "Sr II, CN and Ca I blue interval"),)
    mg_gravity = ((5050., 5220., "MgH and Mg I b interval"),)
    balmer = tuple((lo, hi, "Balmer interval") for lo, hi in (
        (4085., 4120.), (4325., 4355.), (4840., 4885.), (6540., 6590.)
    ))
    configurations = [
        ("baseline", {}, None, None, None),
        ("IRAF noise only", {"use_floor": False}, None, None, None),
        ("6th-degree continuum", {"degree": 6}, None, None, None),
        ("8th-degree continuum", {"degree": 8}, None, None, None),
        ("12th-degree continuum", {"degree": 12}, None, None, None),
        ("15th-degree continuum", {"degree": 15}, None, None, None),
        ("10 blocks", {"n_blocks": 10}, None, None, None),
        ("30 blocks", {"n_blocks": 30}, None, None, None),
        ("40 blocks", {"n_blocks": 40}, None, None, None),
        ("4000–5600 Å", {"limits": (4000., 5600.), "degree": 6, "n_blocks": 10}, None, None, None),
        ("5600–7150 Å", {"limits": (5600., 7150.), "degree": 6, "n_blocks": 10}, None, None, None),
        ("4300–7150 Å", {"limits": (4300., 7150.)}, None, None, None),
        ("omit blue gravity features", {"extra": blue_gravity}, None, None, None),
        ("omit MgH and Mg I b", {"extra": mg_gravity}, None, None, None),
        ("omit Balmer cores", {"extra": balmer}, None, None, None),
        ("mask possible DIBs", {"extra": DIB_MASKS}, None, None, None),
        ("mask H-alpha and adjacent weak H2O", {"extra": ((6450., 6650., "H-alpha and weak H2O"),)}, None, None, None),
        ("unweighted extraction", {}, None, None, raw),
        ("shift -10 km/s", {}, None, shift - 10, None),
        ("shift +10 km/s", {}, None, shift + 10, None),
        ("FWHM -0.5 Å", {}, width - 0.5, None, None),
        ("FWHM +0.5 Å", {}, width + 0.5, None, None),
    ]
    variants = []
    for name, options, new_width, new_shift, new_flux in configurations:
        data = flux if new_flux is None else new_flux
        t = templates
        if new_width is not None or new_shift is not None:
            t = degrade_to_pixels(lib_w, lib, w, step, width if new_width is None else new_width,
                                  slope, shift if new_shift is None else new_shift)
        res = baseline if name == "baseline" else run_fit(w, data, sig, t, **options)
        rows = single_result(res["scores"], fit_groups, get_template)
        compact = {}
        for key, item in rows.items():
            compact[key] = {
                "best": {label: fit["miles_id"] for label, fit in item["best"].items()},
                "pairs": {
                    pair: {p: row[p] for p in ("delta_chi2", "jackknife_se", "jackknife_ratio")}
                    | {"cv_all_ratio": row["cross_validation_all"]["ratio"],
                       "cv_interior_ratio": row["cross_validation_interior"]["ratio"]}
                    for pair, row in item["pairwise"].items()
                },
            }
        variants.append({"variant": name, "pixel_count": int(res["good"].sum()),
                         "n_blocks": len(res["fitter"].blocks), "mismatch_floor": res["floor"],
                         "parameter_catalogs": compact})
    return variants


def json_ready(obj):
    if isinstance(obj, dict):
        return {str(key): json_ready(value) for key, value in obj.items()}
    if isinstance(obj, (tuple, list, np.ndarray)):
        return [json_ready(value) for value in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def main():
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spectrum", type=Path, default=ANALYSIS / "image_and_spectrum" / "tcpj1932.fits")
    parser.add_argument("--outdir", type=Path, default=OUTPUT)
    parser.add_argument("--download-dir", type=Path, default=OUTPUT / "downloads")
    parser.add_argument("--ads-json", type=Path, help="Use an existing raw ADS API response")
    args = parser.parse_args()
    args.download_dir.mkdir(parents=True, exist_ok=True)
    args.outdir.mkdir(parents=True, exist_ok=True)
    fetched = {key: fetch_input(key, args.download_dir) for key in REMOTE}
    ads = verified_ads(args.download_dir, args.ads_json, os.environ.get("ADS_API_TOKEN"))
    w, (f, raw, sky, sig), header = load_goodman(args.spectrum)
    step = float(header["CD1_1"])
    lib_w, ids, lib = load_miles(fetched["miles_tar"])
    ids, lib, excluded, repaired = clean_library(lib_w, ids, lib)
    catalog = miles_parameters(fetched["miles_parameters"])
    p11 = vizier_parameters(fetched["P11"], "Miles")
    gp_field = vizier_parameters(fetched["GP21_field"], "MILES")
    gp_cluster = vizier_parameters(fetched["GP21_cluster"], "MILES")
    if gp_field.keys() & gp_cluster.keys():
        raise ValueError("Unexpected overlap between GP21 field and cluster tables")
    gp21 = gp_field | gp_cluster
    missing = [np.nan, np.nan, np.nan]
    params = {
        "v91": np.array([catalog[i][2] for i in ids]),
        "P11": np.array([p11.get(i, (missing, ""))[0] for i in ids]),
        "GP21": np.array([gp21.get(i, (missing, ""))[0] for i in ids]),
    }
    all_groups = {source: classes(table) for source, table in params.items()}
    good_gp21 = np.array([gp21.get(i, (missing, ""))[1] in ("1", "11", "2", "22", "3", "33") for i in ids])
    all_groups["GP21"] = {key: mask & good_gp21 for key, mask in all_groups["GP21"].items()}

    def get_template(i, pset="v91"):
        return template_info(i, ids, catalog, params, pset)

    good = fit_mask(w, f, sig)
    print(f"Loaded {ids.size} usable MILES spectra and {good.sum()} Goodman fit pixels", flush=True)
    width, slope, shift, lsf_grid = calibrate_resolution(lib_w, lib, w[good], f[good], sig[good], step)
    print(f"Stellar FWHM {width} Å, slope {slope} Å/1000 Å, common shift {shift} km/s", flush=True)
    templates = degrade_to_pixels(lib_w, lib, w, step, width, slope, shift)
    base = run_fit(w, f, sig, templates)
    scores = base["scores"]
    singles = single_result(scores, all_groups, get_template)
    print("Single-template jackknife ratios",
          {key: row["jackknife_ratio"] for key, row in singles["v91"]["pairwise"].items()}, flush=True)
    minima, _, _ = compare_classes(scores, all_groups["v91"])
    opt = int(scores["loss"].argmin())
    full_basis = basis(w, FIT_RANGE, DEGREE)
    responses = {opt: full_basis @ scores["coefficients"][opt]}
    for j in minima.values():
        responses[j] = full_basis @ scores["coefficients"][j]
    models = {label: templates[j] * responses[j] for label, j in minima.items()}
    best_model = templates[opt] * responses[opt]
    print("Scanning all eligible v9.1 source–blend pairs", flush=True)
    composite, comp_plot = composite_result(w, step, templates, params["v91"], base, get_template)
    print("Running wavelength, continuum, extraction and line-spread sensitivity checks", flush=True)
    variants = sensitivity(w, f, raw, sig, templates, lib_w, lib, step, width, slope, shift,
                           base, all_groups, get_template)
    noise, scatter = residual_noise(w, f, sig, best_model, base)
    feature_results = line_results(w, step, f, sig, templates, opt, params["v91"], minima,
                                   responses, models, base, shift)
    result = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "packages": {"astropy": astropy.__version__, "numpy": np.__version__,
                     "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
        "script_sha256": sha256(Path(__file__)),
        "inputs": {
            "spectrum": {"path": str(args.spectrum), "sha256": sha256(args.spectrum)},
            **{key: {"path": str(path), "retrieval_urls": list(REMOTE[key][1]), "sha256": sha256(path)}
               for key, path in fetched.items()},
        },
        "ads_verification": ads,
        "observation": {
            "date_obs_utc": header.get("DATE-OBS"), "exposure_s": header.get("EXPTIME"),
            "airmass": header.get("AIRMASS"), "seeing_dimm_arcsec": header.get("SEEING"),
            "slit": header.get("SLIT"), "grating": header.get("GRATING"), "filter2": header.get("FILTER2"),
            "dispersion_A_per_native_pixel": step, "range_A": [w[0], w[-1]],
            "iraf_bands": [header.get(f"BANDID{i}") for i in range(1, 5)],
        },
        "library": {
            "release": "MILES v9.1", "native_fwhm_A": FWHM_MILES, "n_original": 985, "n_usable": ids.size,
            "native_grid_limits_A": [lib_w[0], lib_w[-1]], "native_step_A": lib_w[1] - lib_w[0],
            "excluded_miles_ids": excluded, "interpolated_samples_by_miles_id": repaired,
            "parameter_sets": {
                "v91": "IAC v9.1 table on the Cenarro et al. scale",
                "P11": "Prugniel et al. 2011 VizieR param table",
                "GP21": "García Pérez et al. 2021 VizieR tables 6 and 8, quality flags 1–3 and duplicates",
            },
        },
        "resolution": {
            "stellar_fwhm_A_at_5500": width, "stellar_fwhm_slope_A_per_1000_A": slope,
            "stellar_R_at_5500": 5500 / width, "common_wavelength_shift_kms": shift,
            "shift_interpretation": "Nuisance Doppler-scale alignment including wavelength zero point",
            "grid": lsf_grid, "sky_lines": sky_widths(w, sky),
        },
        "fit_window_and_masks": {
            "limits_observed_A": list(FIT_RANGE), "masked_intervals": [
                {"low_A": lo, "high_A": hi, "reason": why} for lo, hi, why in MASKS
            ],
            "outside_window": "Blue filter roll-off, far-red atmospheric absorption, and library coverage",
            "n_fit_native_pixels": int(good.sum()),
            "n_nonfinite_or_nonpositive_pixels_in_fit_interval": int(
                (band_mask(w, FIT_RANGE) & ~(np.isfinite(f) & (f > 0) & np.isfinite(sig) & (sig > 0))).sum()
            ),
        },
        "snr_per_native_pixel": noise,
        "noise_and_resampling": {
            "continuum": "Profile a multiplicative Legendre polynomial for each model on the same wavelength grid",
            "continuum_degree": DEGREE, "n_blocks": N_BLOCK, "blocks_observed_A": base["fitter"].ranges,
            "effective_sigma_formula": "sqrt(IRAF_sigma**2 + (mismatch_floor * best_IRAF_fit_model)**2)",
            "mismatch_floor": base["floor"], "nominal_nu": base["ndof"],
            "iraf_best_reduced_chi2": base["raw_best_chi2"] / base["ndof"],
            "effective_best_reduced_chi2": scores["loss"][opt] / base["ndof"], **scatter,
            "interpretation": "Differences are divided by the delete-block jackknife SE. The ratios are empirical.",
            "cv": "Continuum and template trained on the retained pixels. Common LSF, shift and pixel weights are held fixed. Interior CV omits the extrapolated edge folds.",
        },
        "single_template": singles,
        "sensitivity": variants,
        "composite": composite,
        **feature_results,
    }
    final = json_ready(result)
    text = json.dumps(final, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    # file names in the report are given relative to the repository
    (args.outdir / "results.json").write_text(text.replace(str(ANALYSIS) + "/", ""))
    write_scores(args.outdir, ids, catalog, params, scores, base)
    write_figures(args.outdir, w, f, sig, base, models, comp_plot, final)
    write_summary(args.outdir, final)
    print(f"Wrote spectrum classification to {args.outdir}", flush=True)


def write_scores(outdir, ids, catalog, params, scores, base):
    baseline = scores["loss"].min()
    with (outdir / "single_template_scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["miles_id", "star", "catalog_spectral_type", "chi2", "delta_chi2",
                         "n_pixels", *[f"{parameter}_{pset}" for pset in params
                                       for parameter in ("teff_K", "logg_cgs", "feh_dex")]])
        for j in np.argsort(scores["loss"]):
            ident = ids[j]
            values = [value if np.isfinite(value) else "" for table in params.values() for value in table[j]]
            writer.writerow([f"s{ident:04d}", *catalog[ident][:2], scores["loss"][j],
                             scores["loss"][j] - baseline, int(base["good"].sum()), *values])


def write_figures(outdir, w, f, sig, base, models, composite, results):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    colors = {"dwarf": "#266bae", "subgiant": "#008575", "giant": "#c44b32", "intermediate": "#77579b"}
    shown_classes = ("dwarf", "subgiant", "giant")
    ink = "#1a2837"
    plt.rcParams.update({
        "axes.grid": False, "font.size": 10, "axes.labelcolor": ink, "text.color": ink,
        "xtick.color": ink, "ytick.color": ink, "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 140, "savefig.dpi": 175,
    })
    plt.switch_backend("Agg")
    g = base["good"]
    # One display continuum for the data and all fitted models. The inference
    # uses the response fit and uncertainties at the native pixels.
    display = np.full(len(w), np.nan)
    for i in np.flatnonzero(band_mask(w, FIT_RANGE)):
        group = (np.abs(w - w[i]) <= 60.) & g
        display[i] = np.percentile(f[group], 90)
    fits = results["single_template"]["v91"]["best"]

    def shading(ax):
        for lo, hi, _ in MASKS:
            ax.axvspan(lo, hi, color="#e6e9ed", lw=0, zorder=0)

    def save(fig, name):
        fig.savefig(outdir / name, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    fig, (ax, axr) = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True, layout="constrained",
                                 gridspec_kw={"height_ratios": [2.25, 1]})
    ax.plot(w, f / display, color=ink, lw=0.85, label="SOAR")
    for label in shown_classes:
        j = fits[label]
        ax.plot(w, models[label] / display, lw=0.85, color=colors[label],
                label=f"{label.capitalize()} {j['miles_id']}  |  {j['teff_K']:.0f} K")
        residual = 100 * (f - models[label]) / display
        axr.plot(w, np.where(g, residual, np.nan), color=colors[label], lw=0.6, alpha=0.85)
    axr.axhline(0, color="#8c99a4", lw=0.65)
    for axis in (ax, axr):
        shading(axis)
    ax.set(title="J1932 and the best single-star MILES fits", ylabel="Relative flux")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, ncol=2, fontsize=8)
    axr.set(xlim=FIT_RANGE, xlabel="Observed air wavelength (Å)", ylabel="Residual (%)")
    save(fig, "best_class_fits.png")

    marks = {
        "Sr II 4077 and Fe I": [(4045.81, "Fe"), (4063.59, "Fe"), (4077.71, "Sr")],
        "CN 4216 and Ca I 4227": [(4216., "CN/Sr"), (4226.73, "Ca")],
        "MgH and Mg I b": [(5100., "MgH"), (5174., "Mg b")],
        "Fe and Ca blends": [(5270., "Fe"), (5335., "Fe"), (5406., "Fe")],
        "Na I D": [(5892., "Na D")],
        "Ca I 6162 blend": [(6162.17, "Ca")],
    }
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.8), layout="constrained")
    shift_factor = 1 + results["resolution"]["common_wavelength_shift_kms"] / C_KMS
    for (title, interval), axis in zip(WINDOWS.items(), axes.flat, strict=True):
        region = band_mask(w, interval)
        axis.errorbar(w[region], (f / display)[region], yerr=(sig / display)[region], fmt=".",
                      ms=2.2, color=ink, ecolor="#b0b8c2", elinewidth=0.45, label="SOAR", zorder=6)
        for label in shown_classes:
            axis.plot(w[region], (models[label] / display)[region], color=colors[label], lw=1.05,
                      label=label.capitalize())
        shading(axis)
        axis.set(xlim=interval, title=title)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
        for line, note in marks[title]:
            axis.text(line * shift_factor, 0.05, note, ha="center", va="bottom", fontsize=7,
                      transform=axis.get_xaxis_transform(), color="#3F4F5E")
            axis.plot([line * shift_factor] * 2, [0.105, 0.15], transform=axis.get_xaxis_transform(),
                      color="#687b89", lw=0.6)
    axes[0, 0].legend(loc="best", fontsize=7, frameon=True)
    for axis in axes[:, 0]:
        axis.set_ylabel("Relative flux")
    for axis in axes[1]:
        axis.set_xlabel("Observed air wavelength (Å)")
    save(fig, "gravity_features.png")

    fig, (axis, cv) = plt.subplots(2, 1, figsize=(10.5, 6.2), sharex=True, layout="constrained")
    comparisons = results["single_template"]["v91"]["pairwise"]
    ranges = np.asarray(base["fitter"].ranges)
    mid = ranges.mean(axis=1)
    bar_width = 0.36 * (ranges[:, 1] - ranges[:, 0])
    dwarf_chi2 = ((f[g] - models["dwarf"][g]) / base["effective"])**2
    for j, label in enumerate(("subgiant", "giant")):
        test = comparisons[f"{label}-dwarf"]["cross_validation_all"]["per_block_delta_chi2"]
        descript = ((f[g] - models[label][g]) / base["effective"])**2 - dwarf_chi2
        contributions = [descript[block].sum() for block in base["fitter"].blocks]
        color = colors[label]
        axis.bar(mid + (j - 0.5) * bar_width, contributions, width=bar_width, color=color,
                 label=f"{label.capitalize()} − dwarf", alpha=0.85)
        cv.bar(mid + (j - 0.5) * bar_width, test, width=bar_width, color=color, alpha=0.85)
    for a in (axis, cv):
        a.axhline(0., color="#81909c", lw=0.65)
    axis.set(title="Wavelength dependence of the class comparison", ylabel="Full-fit Δχ² in block")
    axis.legend(frameon=False)
    cv.set(xlim=FIT_RANGE, ylabel="Held-out Δχ² in block", xlabel="Observed air wavelength (Å)")
    cv.text(0.99, 0.93, "Outer folds extrapolate the fitted response", transform=cv.transAxes,
            ha="right", va="top", fontsize=8)
    save(fig, "wavelength_blocks.png")

    fig, (axis, ax_model) = plt.subplots(2, 1, figsize=(10.5, 6.5), layout="constrained")
    best = results["composite"]["500"]["best_by_source_class"]
    accepted = results["composite"]["500"]["compatible_pairs"]["light_weighted_range_K"]
    z = composite["loss"]
    temp = composite["light_weighted"]
    for label in shown_classes:
        visible = ((composite["source_class"] == label) & (temp >= accepted[0] - 300)
                   & (temp <= accepted[1] + 300) & (z < 2500))
        b = best[label]
        axis.scatter(temp[visible], z[visible], s=4, lw=0, color=colors[label], alpha=0.12, rasterized=True)
        axis.scatter(b["light_weighted_template_temperature_K"],
                     b["chi2"] - results["composite"]["500"]["best"]["chi2"], s=35,
                     marker="D", color=colors[label], label=f"{label.capitalize()} source")
        ax_model.plot(w, composite["models"][label] / display, color=colors[label], lw=0.9)
    axis.axvspan(*accepted, facecolor="#8394a8", alpha=0.12, lw=0, zorder=0)
    axis.set(xlim=(accepted[0] - 300, accepted[1] + 300), xlabel="Red-light-weighted template temperature (K)",
             ylabel="Composite Δχ²", title="74% source + 26% blend | component temperatures within 500 K")
    axis.legend(frameon=False, ncol=3, fontsize=8)
    ax_model.plot(w, f / display, lw=0.65, color=ink, alpha=0.85, label="SOAR")
    shading(ax_model)
    ax_model.set(xlim=FIT_RANGE, xlabel="Observed air wavelength (Å)", ylabel="Relative flux")
    save(fig, "composite_fits.png")


def write_summary(outdir, d):
    lines = [
        "# J1932 SOAR/Goodman spectral classification",
        "",
        "The normalized Goodman spectrum is consistent with a G/K photosphere. "
        "A dwarf gives the lowest template loss. The block comparisons give no robust "
        "two-standard-error separation of dwarf, subgiant, and giant templates.",
        "",
        "## Single-template fits",
        "",
        "| v9.1 gravity bin | MILES | Teff (K) | log g | [Fe/H] | χ² |",
        "|---|---|---:|---:|---:|---:|",
    ]
    singles = d["single_template"]["v91"]
    for label, fit in singles["best"].items():
        lines.append(f"| {label} ({CLASSES[label]}) | {fit['miles_id']} ({fit['star']}) | {fit['teff_K']} "
                     f"| {fit['logg_cgs']} | {fit['feh_dex']} | {fit['chi2']} |")
    lines.extend(["", "| First minus second | Δχ² | Jackknife SE | Δχ² / SE | Interior CV ratio |",
                  "|---|---:|---:|---:|---:|"])
    for pair, fit in singles["pairwise"].items():
        lines.append(f"| {pair} | {fit['delta_chi2']} | {fit['jackknife_se']} | {fit['jackknife_ratio']} "
                     f"| {fit['cross_validation_interior']['ratio']} |")
    lines.extend([
        "",
        "In each delete-one-block trial the continuum and best template are refitted within each gravity bin. "
        "The folds have equal numbers of retained pixels to within one pixel. For cross-validation the held-out "
        "region is scored with the training-only coefficients and template choice. The interior folds avoid "
        "extrapolating the response at the wavelength limits. The common LSF, shift, and pixel weights are held "
        "fixed during the resampling. The ratios describe empirical variation over wavelength, and their maximum "
        "values across sensitivity checks do not constitute calibrated Gaussian significances.",
        "",
    ])
    for catalog in ("P11", "GP21"):
        fit = d["single_template"][catalog]
        compare = fit["pairwise"]["giant-dwarf"]
        lines.append(f"The {catalog} relabeling chooses {fit['best']['giant']['miles_id']} as the best giant "
                     f"and gives a giant–dwarf jackknife ratio of {compare['jackknife_ratio']}.")
    lines.extend(["", "## 74% source + 26% blend", ""])
    for label in ("500", "300"):
        comp = d["composite"][label]
        best = comp["best"]
        fit = comp["compatible_pairs"]
        lines.extend([
            f"With |ΔTeff| ≤ {label} K, the minimum-loss pair among {comp['n_pairs']} ordered pairs is "
            f"{best['source']['miles_id']} + {best['blend']['miles_id']}. Their catalog temperatures are "
            f"{best['source']['teff_K']} K and {best['blend']['teff_K']} K. The red-light-weighted "
            f"template temperature is {best['light_weighted_template_temperature_K']} K.",
            f"The {fit['n_pairs']} compatible pairs span {fit['light_weighted_range_K'][0]}–"
            f"{fit['light_weighted_range_K'][1]} K in red-light-weighted template temperature and "
            f"{fit['source_range_K'][0]}–{fit['source_range_K'][1]} K in the source template temperature. "
            f"The giant–dwarf source comparison has a jackknife ratio of "
            f"{comp['source_class_pairwise']['giant-dwarf']['jackknife_ratio']}.",
            "",
        ])
    lines.extend([
        "Each pair is a sum of two resolution-matched MILES spectra with the same wavelength alignment. "
        "Each component is scaled by its mean flux over 5600–7150 Å before mixing. The 26% value and band are "
        "an approximation for the unresolved blend in the optical red. The two temperature cuts bracket choices "
        "for similar stellar colors. The intervals are descriptive library coverage under the 2-SE deletion "
        "criterion. The composite temperature is a red-light-weighted mean of template labels. The component "
        "temperatures, gravities and abundances depend on the library sampling, temperature cut, adopted light "
        "ratio, and the use of a common response and shift.",
        "",
        "## Extraction, normalization, and features",
        "",
        f"The template grid gives FWHM {d['resolution']['stellar_fwhm_A_at_5500']} Å at 5500 Å "
        f"and R = {d['resolution']['stellar_R_at_5500']}. Use this stellar LSF for the template comparison. "
        "The separate sky-line fits describe slit illumination and include the weak 6364 Å diagnostic.",
        "",
        "The templates were convolved from their native 2.50 Å FWHM and integrated over the Goodman wavelength "
        "bins. The per-template multiplicative degree-10 Legendre fit accounts for the unknown response, "
        "reddening, and continuum shape. The fit uses 4000–7150 Å with the recorded atmospheric, sky-line, "
        "and Na D masks. The blue filter edge and far-red bands are outside the fit window. "
        f"The fractional residual floor is {d['noise_and_resampling']['mismatch_floor']}, fitted from the "
        f"residuals and added in quadrature to the extraction errors. The residual lag-one correlation is "
        f"{d['noise_and_resampling']['native_pixel_residual_acf_lags_0_to_25'][1]}. "
        "The wavelength-block results account for variation over much larger scales than one pixel.",
        "",
        "| Window center (Å) | IRAF S/N per pixel | S/N from differentiated template residuals |",
        "|---|---:|---:|",
    ])
    for center, rec in d["snr_per_native_pixel"].items():
        lines.append(f"| {center} | {rec['median_f_over_iraf_sigma']} | {rec['median_f_over_residual_der_sigma']} |")
    lines.extend([
        "",
        "Each S/N is measured in a ±50 Å window. The first column uses the median ratio of the optimal flux "
        "to IRAF sigma. The second divides the median flux by the robust second-difference noise estimate "
        "from residuals of the best fit. The residual RMS estimate is tabulated in the JSON.",
        "",
        "| Diagnostic window | Giant minus dwarf contribution to χ² at the full fit |",
        "|---|---:|",
    ])
    for feature, row in d["feature_windows"].items():
        if feature != "Na I D":
            lines.append(f"| {feature} | {row['partial_delta_chi2_giant_minus_dwarf']} |")
    mb = d["line_indices"]["Mgb"]["measured"]
    nd = d["line_indices"]["NaD"]["measured"]
    lines.extend([
        "",
        f"Mg b has a pseudo-equivalent width of {mb} Å. Na D has a measured blended width of {nd} Å. Its "
        "interstellar contribution is unresolved, so the Na D cores were masked for all fits. The Sr II core "
        "ratio and CN 4216 and Ca I indices sample blends at Goodman resolution. results.json provides "
        "per-class index predictions, the spread among nearby library stars, and the shifts when the continuum "
        "is estimated from different best class templates. Index Monte Carlo dispersions use the IRAF sigma "
        "band and describe measurement noise only.",
        "",
        "## Suggested citations and wording",
        "",
        "Moderate Balmer absorption together with strong Mg I b indicates a G- or K-type photosphere "
        "in the unresolved light. Cite the G- and K-type chapter of Gray & Corbally "
        "(2009, `2009ssc..book.....G`) and the empirical low-resolution sequence of Jacoby, Hunter & Christian "
        "(1984, `1984ApJS...56..257J`). [Stellar Spectral Classification](https://doi.org/10.1515/9781400833368) "
        "[A Library of Stellar Spectra, Figure 2](https://adsabs.harvard.edu/pdf/1984ApJS...56..257J#page=3)",
        "",
        "The single-template minimum favors a dwarf, but the spectrum does not distinguish dwarf, subgiant, "
        "and giant templates at the 2σ level once residuals are compared by wavelength block and unresolved "
        "blending is considered. Cite Sánchez-Blázquez et al. (2006, `2006MNRAS.371..703S`) and Falcón-Barroso "
        "et al. (2011, `2011A&A...532A..95F`) for the fits. "
        "[MILES library](https://academic.oup.com/mnras/article/371/2/703/1031506) "
        "[MILES v9.1](https://doi.org/10.1051/0004-6361/201116842)",
        "",
        "The exact atmospheric labels and test statistics are diagnostics. The empirical fits do not determine "
        "a source-only MK subtype, calibrated gravity error, or a physical radial velocity.",
        "",
        "## Reproduction",
        "",
        "Run `python classify_soar_spectrum.py` with `MPLBACKEND=Agg` set if no display is available. "
        "Point `--download-dir` to a writable cache and `--outdir` to the desired output directory. "
        "The script fetches missing library files into separate cache subdirectories. Set `ADS_API_TOKEN` "
        "or pass a previously downloaded raw response with `--ads-json`. The recorded hashes identify all inputs.",
        "",
    ])
    (outdir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
