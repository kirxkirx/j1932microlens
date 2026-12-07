#!/usr/bin/env python3
"""Reproduce the legacy inference and model J1932 with Gaia field analogues.

Run with the analysis project's Python and -I. Local inputs come from the
absolute project path, except for the staged archival inputs supplied by
--inputs. The script makes no network calls.
"""

import argparse
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord, get_body_barycentric_posvel
from astropy.time import Time
from scipy.special import logsumexp, ndtr

import estimate_lens_mass as legacy
import fit_microlensing as fit_code

OUTPUT = ROOT / "model" / "mass_estimate_v2"
TARGET = 6771631226280730240
COORDS = (293.18203794792, -22.65921630953)
FIXED_SOURCES = (1., 2., 3.4, 5., 8.)
Q = (.16, .50, .84)
SIGMA_V = 40.
SIGMA_TE = 2.
DUST_SCALE_KPC = .125
YEAR_DAYS = 365.25
EPOCHS = np.array([2027., 2030., 2031.5])
EPOCH_OFFSETS = EPOCHS - 2026.26
C_TOL = .15
MODEL_CITATIONS = {
    "gaia_astrometry": (
        "https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/"
        "chap_datamodel/sec_dm_main_source_catalogue/ssec_dm_gaia_source.html"
        "#gaia_source-tentative_parallax_bias"
    ),
    "gaia_extinction_law": "https://www.cosmos.esa.int/web/gaia/dr4-extinction-law",
    "gaia_extinction_table": (
        "https://anonftp.cosmos.esa.int/pub/GAIA_PUBLIC_DATA/Gaia_DR4/"
        "gaia-dr4-extinction-law.zip"
    ),
    "dust_scale": "https://arxiv.org/abs/astro-ph/0604427",
    "irsa_sf11": "https://irsa.ipac.caltech.edu/applications/DUST/",
    "sf11": "https://doi.org/10.1088/0004-637X/737/2/103",
    "dwarf_table": "https://www.pas.rochester.edu/~emamajek/EEM_dwarf_UBVIJHK_colors_Teff.txt",
    "dwarf_citation": "https://doi.org/10.1088/0067-0049/208/1/9",
}


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def numeric(rows, name):
    return np.array([float(row[name]) if row[name] not in ("", "null") else np.nan
                     for row in rows])


def summarize(values):
    return np.quantile(values, Q).tolist()


def grid_edges(scale):
    return np.unique(np.r_[np.geomspace(.01, 15, 641 * scale),
                            np.geomspace(15, 100, 101 * scale), .08, .5, 1., 1.4, 7.])


def distance_modulus(kpc):
    return 10. + 5. * np.log10(kpc)


def deblend_g(total, source_fraction):
    return total - 2.5 * np.log10(source_fraction), total - 2.5 * np.log10(1 - source_fraction)


def fit_photometry(target):
    """Keep the photometric deblend on the same fit as the manuscript."""
    recorded = json.loads((ROOT / "model/fit_results.json").read_text())["fit"]
    data, _, history = fit_code.load_data(ROOT / "lightcurves", 61000., .01)
    clean, _, _, start = fit_code.robust_prepare(data)
    problem = fit_code.Problem(clean)
    solution = problem.fit(start)
    fresh = problem.summarize(solution)

    channels = {"o": ("ATLAS o 01a", "ATLAS o 02a", "ATLAS o 03a"),
                "c": ("ATLAS c 02a", "ATLAS c 04a")}

    def flux_fractions(problem, parameters):
        fs, fb = problem.flux_fit(problem.magnification(parameters))
        fluxes = {d.name: (s, b) for d, s, b in zip(problem.data, fs, fb)}
        ratios = {}
        for band, names in channels.items():
            source, blend = np.sum([fluxes[name] for name in names], axis=0)
            baseline = sum(history[name]["median_mJy"] for name in names)
            ratios[band] = source / baseline
            ratios[f"{band}_relative_to_fitted_baseline"] = source / (source + blend)
        return ratios

    nominal = flux_fractions(problem, solution.x)
    utc_day = [np.floor(d.mjd).astype(int) for d in clean]
    nights = np.unique(np.concatenate(utc_day))
    day_indices = [{night: np.flatnonzero(day == night) for night in nights} for day in utc_day]
    rng = np.random.default_rng(19324367)
    draws, geometry = [], []
    for _ in range(300):
        sample = rng.choice(nights, len(nights), replace=True)
        blocks = []
        for dataset, index_by_day in zip(clean, day_indices):
            indices = np.concatenate([index_by_day[day] for day in sample])
            if len(indices):
                blocks.append(dataset.subset(indices))
        sample_problem = fit_code.Problem(blocks)
        sample_fit = sample_problem.fit(solution.x, multistart=False)
        ratios = flux_fractions(sample_problem, sample_fit.x)
        draws.append([ratios["c"], ratios["o"]])
        geometry.append([fit_code.REFERENCE_HJD + sample_fit.x[0], *np.exp(sample_fit.x[1:])])

    stored = np.loadtxt(ROOT / "model/bootstrap_samples.csv", delimiter=",", skiprows=1)
    boot_delta = np.max(abs(np.asarray(geometry) - stored), axis=0)
    if np.any(boot_delta > [2e-5, 2e-6, 2e-4]):
        raise ValueError(f"Night-block bootstrap differs from saved fit by {boot_delta}")
    draws = np.asarray(draws)
    fs_nominal = (nominal["c"] + nominal["o"]) / 2
    fs_draws = draws.mean(axis=1)
    if np.any((fs_draws <= 0) | (fs_draws >= 1)):
        raise ValueError("ATLAS source fraction outside the physical interval")
    total = float(target["phot_g_mean_mag"])
    total_sigma = 2.5 / np.log(10.) / float(target["phot_g_mean_flux_over_error"])
    gs_nominal, gb_nominal = deblend_g(total, fs_nominal)
    gs_draws, gb_draws = deblend_g(total, fs_draws)
    photometry = {
        "gaia_dr4_G_total": total,
        "gaia_dr4_G_total_formal_sigma": total_sigma,
        "gaia_dr4_BP_RP_total": float(target["bp_rp"]),
        "fs_G_method": "Mean of ATLAS c and o fractions against historical camera baselines as a proxy for Gaia G.",
        "ATLAS_cameras": channels,
        "best_ATLAS_source_fractions": nominal,
        "best_fs_G": fs_nominal,
        "best_G_source": gs_nominal,
        "best_G_blend": gb_nominal,
        "bootstrap_fs_G_q16_q50_q84": summarize(fs_draws),
        "bootstrap_G_source_q16_q50_q84": summarize(gs_draws),
        "bootstrap_G_blend_q16_q50_q84": summarize(gb_draws),
        "bootstrap_tE_days_q16_q50_q84": summarize(np.asarray(geometry)[:, 2]),
        "bootstrap_count": len(geometry),
        "refit_tE_days": fresh["tE_days"],
        "saved_tE_days_used_in_population_model": recorded["tE_days"],
        "max_bootstrap_difference_vs_saved_columns_t0_u0_tE": boot_delta.tolist(),
    }
    return recorded, photometry, gb_draws, np.asarray(geometry)[:, 2]


class DwarfSequence:
    """Piecewise linear interpolation of the empirical Gaia dwarf sequence."""

    def __init__(self, path):
        lines = path.read_text().splitlines()
        header_idx = next(i for i, line in enumerate(lines) if line.startswith("#SpT"))
        columns = lines[header_idx].split()
        indexes = [columns.index(key) for key in ("Msun", "Bp-Rp", "G-Rp", "M_G")]
        rows = []
        for line in lines[header_idx + 1:]:
            if line.startswith("#"):
                break
            tokens = line.split()
            if not tokens or any(tokens[i] == "..." for i in indexes):
                continue
            rows.append([float(tokens[i]) for i in indexes])
        self.sequence = np.asarray(rows)
        self.by_mass = self.sequence[np.argsort(self.sequence[:, 0])]
        # Only the monotone strip needed for the observed G/K-star colours.
        selected = (self.sequence[:, 1] >= .3) & (self.sequence[:, 1] <= 2.4)
        self.by_color = self.sequence[selected]
        if np.any(np.diff(self.by_color[:, 1]) <= 0) or np.any(np.diff(self.by_mass[:, 0]) <= 0):
            raise ValueError("Dwarf table has duplicate masses or nonmonotone G/K colours")

    def lookup(self, values, by, columns):
        table = self.by_mass if by == 0 else self.by_color
        return [np.interp(values, table[:, by], table[:, column]) for column in columns]


class Dust:
    """Exponential vertical layer and Gaia DR4 broad-band extinction law."""

    def __init__(self, path, a0, height=DUST_SCALE_KPC):
        self.total = a0
        self.height = height
        columns = ("Intercept", "X", "X2", "X3", "A", "A2", "A3", "XA", "AX2", "XA2")
        self.coeff = {
            row["Kname"][1:]: [float(row[name]) for name in columns]
            for row in read_csv(path) if row["Xname"] == "BPRP"
        }

    def column(self, distance):
        z = legacy.Z0 + np.sin(legacy.LAT) * np.asarray(distance)
        near_integral = -np.expm1(-legacy.Z0 / self.height)
        middle_to_star = -np.expm1(-abs(z) / self.height)
        return self.total * (near_integral - np.sign(z) * middle_to_star) / (1. + near_integral)

    def band(self, a0, color, band):
        x = np.clip(color, -.04, 2.4)
        a, b, c, d, e, f, g, h, i, j = self.coeff[band]
        return a0 * (a + x*(b + x*(c + x*d)) + a0*(e + a0*(f + a0*g) + x*(h + x*i + a0*j)))

    def intrinsic_color(self, a0, observed):
        x = observed
        for _ in range(6):
            x = observed - self.band(a0, x, "BP") + self.band(a0, x, "RP")
        return x


def analogue_models(rows, photometry, sequence, dust, fine_distances, widths):
    g = numeric(rows, "phot_g_mean_mag")
    color = numeric(rows, "bp_rp")
    parallax = numeric(rows, "parallax")
    bias = numeric(rows, "tentative_parallax_bias")
    err = numeric(rows, "parallax_error")
    ruwe = numeric(rows, "ruwe")
    ordinary = np.array([row["astrometry_origin"] == "all_source_astrometry"
                         and row["unreliable_astrometry"].lower() == "false"
                         and int(row["source_id"]) != TARGET for row in rows])
    quality = ordinary & (ruwe < 1.4) & np.isfinite(parallax - bias + err) & (err > 0)
    corrected = parallax - bias
    shape = {"fiducial": (.25, .15, 0., None),
             "narrow_photometry": (.15, .10, 0., None),
             "wide_photometry": (.40, .20, 0., None),
             "parallax_plus_0p02_mas": (.25, .15, .02, None),
             "parallax_minus_0p02_mas": (.25, .15, -.02, None),
             "exponential_distance_scale_1p35_kpc": (.25, .15, 0., 1.35)}
    abs_base = distance_modulus(fine_distances)
    a0 = dust.column(fine_distances)
    results = {}
    xp_logg = numeric(rows, "logg_gspphot")
    xp_dist = numeric(rows, "distance_gspphot")
    for case, (dg, dc, parallax_shift, exp_length) in shape.items():
        closest = ((abs(g - photometry["best_G_source"]) <= dg)
                   & (abs(color - photometry["gaia_dr4_BP_RP_total"]) <= dc))
        idx = np.flatnonzero(quality & closest)
        # The integration weights here are dD, not dln(D).
        rho = (legacy.disk_density(fine_distances) if exp_length is None
               else np.exp(-fine_distances / exp_length))
        log_prior = np.log(fine_distances**2 * rho * widths)
        all_weights = np.zeros(len(fine_distances))
        dwarf_weights = np.zeros_like(all_weights)
        xp_denominator, xp_dwarf = np.zeros((2, len(fine_distances)))
        for batch in np.array_split(idx, (len(idx) + 127) // 128):
            log_likelihood = -.5 * (
                (corrected[batch, None] + parallax_shift - 1. / fine_distances) / err[batch, None]
            )**2
            log_post = log_likelihood + log_prior
            weights = np.exp(log_post - logsumexp(log_post, axis=1, keepdims=True))
            color_0 = dust.intrinsic_color(a0, color[batch, None])
            g_abs = g[batch, None] - abs_base - dust.band(a0, color_0, "G")
            ms_g, = sequence.lookup(color_0, 1, (3,))
            dwarf_like = g_abs >= ms_g - 2.5 * np.log10(2.)
            all_weights += weights.sum(axis=0)
            dwarf_weights += (weights * dwarf_like).sum(axis=0)
            good_logg = np.isfinite(xp_logg[batch])
            xp_denominator += weights[good_logg].sum(axis=0)
            xp_dwarf += weights[good_logg & (xp_logg[batch] >= 4.)].sum(axis=0)
        xp_available = np.isfinite(xp_dist[idx])
        snr = (corrected[idx] + parallax_shift) / err[idx]
        results[case] = {
            "selection": {
                "n_quality_and_photometric_match": len(idx),
                "G_half_width_mag": dg,
                "BP_RP_half_width_mag": dc,
                "coherent_corrected_parallax_shift_mas": parallax_shift,
                "median_tentative_parallax_bias_mas": float(np.median(bias[idx])),
                "median_parallax_error_mas": float(np.median(err[idx])),
                "median_corrected_parallax_snr": float(np.median(snr)),
                "n_corrected_parallax_snr_below_5": int(np.count_nonzero(snr < 5)),
                "n_corrected_parallax_nonpositive": int(np.count_nonzero(snr <= 0)),
                "n_XP_distances": int(np.count_nonzero(xp_available)),
                "XP_distance_medians_across_stars_kpc_q16_q50_q84": summarize(
                    xp_dist[idx][xp_available] / 1000.
                ),
                "n_XP_gravities": int(np.isfinite(xp_logg[idx]).sum()),
                "distance_prior": "D^2 times thin+thick disk density" if exp_length is None
                else f"D^2 exp(-D/{exp_length} kpc)",
            },
            "field": all_weights / len(idx),
            "dwarf": dwarf_weights / len(idx),
            "xp_total": xp_denominator / len(idx),
            "xp_dwarf": xp_dwarf / len(idx),
        }
    return results


class LensCalculation:
    """Integrate the legacy population and the normalized Rayleigh speed law."""

    def __init__(self, edges, distance_order, te, population, sequence, dust, blend_mags, g_error):
        self.mass = np.sqrt(edges[:-1] * edges[1:])
        number, components = legacy.mass_population(edges, population)
        self.active = number > 0
        self.population = population
        self.labels = list(components)
        self.components = np.stack(list(components.values()))[:, self.active]
        self.number = number[self.active]
        self.luminous_number = components["surviving_stars"][self.active]
        self.dark_number = self.components[1:].sum(axis=0)
        self.sqrt_m = np.sqrt(self.mass[self.active, None])
        node, weight = np.polynomial.legendre.leggauss(distance_order)
        self.x, self.dx = (1. + node) / 2., weight / 2.
        node, weight = np.polynomial.hermite.hermgauss(9)
        self.seconds = (te + np.sqrt(2.) * SIGMA_TE * node) * 86400.
        self.time_weights = weight / np.sqrt(np.pi)
        self.dust = dust
        # Convolve the empirical blend-magnitude distribution with the small
        # Gaia G measurement error, then tabulate its CDF for interpolation.
        gb = np.sort(blend_mags)
        self.blend_cdf_x = np.unique((gb[:, None] + g_error*np.linspace(-8., 8., 33)).ravel())
        self.blend_cdf_y = ndtr((self.blend_cdf_x[:, None] - gb) / g_error).mean(axis=1)
        self.lens_color, self.lens_abs_mag = sequence.lookup(self.mass[self.active], 0, (1, 3))

    def light_probability(self, dl, dust=None):
        dust = self.dust if dust is None else dust
        apparent = (self.lens_abs_mag[:, None] + distance_modulus(dl)
                    + dust.band(dust.column(dl), self.lens_color[:, None], "G"))
        return np.interp(apparent, self.blend_cdf_x, self.blend_cdf_y)

    def reduce_joint(self, kernel, passing=None):
        component_rates = self.components @ kernel.sum(axis=1)
        if passing is None:
            joint = kernel * self.number[:, None]
        else:
            weights = kernel * passing
            component_rates[0] = weights.sum(axis=1) @ self.luminous_number
            joint = weights * self.luminous_number[:, None] + kernel * self.dark_number[:, None]
        return joint.sum(axis=1), joint.sum(axis=0), component_rates

    def evaluate(self, ds, light_cases):
        dl = self.x * ds
        d_column = legacy.disk_density(dl) * ds * self.dx
        re2 = legacy.RE_KM2_PER_MSUN_KPC * self.sqrt_m**2 * (dl * (1. - self.x))
        # Rate divided by 2, with the factor of 2 common to all cases.
        rate = np.sqrt(re2) * (SIGMA_V * np.sqrt(np.pi / 2.)) * d_column
        # At fixed tE the speed is R_E/tE. The Jacobian contributes R_E/tE^2
        # to the Rayleigh speed density times the geometric event-rate factor.
        timed = np.zeros_like(re2)
        exponent = -.5 * re2 / SIGMA_V**2
        for seconds, weight in zip(self.seconds, self.time_weights):
            timed += (weight / seconds**4) * np.exp(exponent / seconds**2)
        timed *= (re2**2 / SIGMA_V**2) * d_column
        metrics = {"prior": self.reduce_joint(rate), "timescale": self.reduce_joint(timed)}
        for name, dust in light_cases.items():
            metrics[name] = self.reduce_joint(timed, self.light_probability(dl, dust))
        return dl, metrics

    def population_summary(self, mass_vector, lens_distances, distance_vector, component_vector):
        p = mass_vector / mass_vector.sum()
        return {
            "M_sun_q16_q50_q84": legacy.quantiles(self.mass[self.active], p),
            "DL_kpc_q16_q50_q84": legacy.quantiles(lens_distances, distance_vector),
            "component_fractions": dict(zip(self.labels, (component_vector / component_vector.sum()).tolist())),
            "P_M_gt_1": float(p[self.mass[self.active] > 1.].sum()),
        }

    def distribution(self, sources, weights, light_cases):
        all_metrics = {}
        lens_distances = (sources[:, None] * self.x).ravel()
        for ds in sources:
            _, metrics = self.evaluate(ds, light_cases)
            for key, summary in metrics.items():
                all_metrics.setdefault(key, []).append(summary)
        summaries, curves, rates = {}, {}, {}
        for case, values in all_metrics.items():
            mass_rows, dl_rows, component_rows = map(np.stack, zip(*values))
            rates[case] = component_rows.sum(axis=1)
            summaries[case], curves[case] = {}, {}
            for name, p in weights.items():
                total_mass = p @ mass_rows
                summaries[case][name] = self.population_summary(
                    total_mass, lens_distances, (p[:, None] * dl_rows).ravel(), p @ component_rows
                )
                curves[case][name] = np.zeros_like(self.mass)
                curves[case][name][self.active] = total_mass / total_mass.sum()
        return summaries, curves, rates


def source_summary(distances, weights, field):
    w = weights * field["field"]
    dwarf = float(np.sum(weights * field["dwarf"]) / w.sum())
    xp = float(np.sum(weights * field["xp_dwarf"]) / np.sum(weights * field["xp_total"]))
    return {
        "DS_kpc_q16_q50_q84": legacy.quantiles(distances, w),
        "CMD_dwarf_like_fraction": dwarf,
        "CMD_evolved_candidate_fraction": 1. - dwarf,
        "XP_logg_ge_4_fraction_among_stars_with_logg": xp,
        "XP_logg_lt_4_fraction_among_stars_with_logg": 1. - xp,
        "P_DS_gt_15_kpc": float(w[distances > 15.].sum() / w.sum()),
    }


def mass_kl_bits(posterior, prior):
    good = posterior > 0
    return float(np.sum(posterior[good] * np.log2(posterior[good] / prior[good])))


def reproduce_old(fit, sequence, dust, blend_mags, g_error):
    table = json.loads((ROOT / "model/mass_estimate/mass_results.json").read_text())
    edges = grid_edges(1)
    old_prior, old_curves, results = {}, {}, {}
    for label in ("reference", "evolved_population"):
        recorded = table["cases"][label]
        case = recorded["assumptions"]
        res, post, prior = legacy.calculate(case, edges, fit["tE_days"], fit["t0_HJD_TDB"])
        differences = {}
        for key in ("M_sun_q16_q50_q84", "DL_kpc_q16_q50_q84", "event_prior_M_q16_q50_q84"):
            differences[key] = float(np.max(abs(np.array(res[key]) - recorded[key])))
        sources, p = legacy.source_grid(case["source"], 31)
        lens = LensCalculation(edges, 180, fit["tE_days"], case.get("population", "low_mass_stars"),
                               sequence, dust, blend_mags, g_error)
        updated, curves, rates = lens.distribution(sources, {label: p}, {})
        for quantity in ("M_sun_q16_q50_q84", "DL_kpc_q16_q50_q84"):
            np.testing.assert_allclose(updated["timescale"][label][quantity], res[quantity], rtol=1e-12)
        np.testing.assert_allclose(prior, curves["prior"][label], rtol=1e-12, atol=1e-17)
        np.testing.assert_allclose(post, curves["timescale"][label], rtol=1e-12, atol=1e-17)
        old_prior[label], old_curves[label] = prior, post
        results[label] = {
            "population": lens.population,
            "prior_only": {
                **updated["prior"][label],
                "M_sun_q16_q50_q84": res["event_prior_M_q16_q50_q84"],
                "DS_kpc_q16_q50_q84": legacy.quantiles(sources, p*rates["prior"]),
            },
            "timescale_posterior": {
                **updated["timescale"][label],
                "M_sun_q16_q50_q84": res["M_sun_q16_q50_q84"],
                "DL_kpc_q16_q50_q84": res["DL_kpc_q16_q50_q84"],
                "DS_kpc_q16_q50_q84": legacy.quantiles(sources, p*rates["timescale"]),
            },
            "mass_KL_bits_tE_posterior_to_prior": mass_kl_bits(post, prior),
            "reproduction_max_abs_difference_from_saved": differences,
        }
    return results, old_prior, old_curves


def solve_dwarf(g, color, sequence, dust, magnitude_offset=0.):
    """Solve two broad-band photometry constraints on a dwarf and distance."""
    lo, hi = np.full(np.broadcast(g, color).shape, .02), np.full(np.broadcast(g, color).shape, 30.)
    for _ in range(39):
        d = (lo + hi) / 2.
        a0 = dust.column(d)
        color_0 = dust.intrinsic_color(a0, color)
        absolute_g, = sequence.lookup(color_0, 1, (3,))
        residual = absolute_g + magnitude_offset + distance_modulus(d) + dust.band(a0, color_0, "G") - g
        lo = np.where(residual < 0, d, lo)
        hi = np.where(residual >= 0, d, hi)
    d = (lo + hi) / 2.
    color_0 = dust.intrinsic_color(dust.column(d), color)
    mass, g_rp, absolute_g = sequence.lookup(color_0, 1, (0, 2, 3))
    if np.max(abs(absolute_g + magnitude_offset + distance_modulus(d)
                  + dust.band(dust.column(d), color_0, "G") - g)) > 1e-7:
        raise ValueError("Dwarf photometry has no root in the distance interval")
    return mass, d, color_0, g_rp, absolute_g + magnitude_offset


def subtract_mag(total, blend):
    relative_flux = 10.**(-.4 * (blend - total))
    return total - 2.5 * np.log10(1. - relative_flux)


def blend_photometry(gb, cb, target, sequence, dust):
    mass, dl, c0, g_rp0, abs_g = solve_dwarf(gb, cb, sequence, dust)
    a0 = dust.column(dl)
    g_rp = g_rp0 + dust.band(a0, c0, "G") - dust.band(a0, c0, "RP")
    rp = gb - g_rp
    bp = rp + cb
    gs = np.broadcast_to(subtract_mag(float(target["phot_g_mean_mag"]), gb), dl.shape)
    rp_s = subtract_mag(float(target["phot_rp_mean_mag"]), rp)
    bp_s = subtract_mag(float(target["phot_bp_mean_mag"]), bp)
    return {"M_L_sun": mass, "D_L_kpc": dl, "lens_BP_RP_dereddened": c0,
            "lens_M_G": abs_g, "lens_AG": dust.band(a0, c0, "G"),
            "G_source": gs, "BP_RP_source": bp_s - rp_s}


def earth_projection(t0):
    """Magnitude of the unknown-PA apparent correction in mas per mas of pi_rel."""
    coord = SkyCoord(*COORDS, unit=u.deg)
    direction = coord.cartesian.xyz.value
    time = Time(t0, format="jd", scale="tdb")
    epochs = time + EPOCH_OFFSETS * YEAR_DAYS * u.day
    r0, v0 = get_body_barycentric_posvel("earth", time)
    sun_r, sun_v = get_body_barycentric_posvel("sun", time)
    earth_epoch = get_body_barycentric_posvel("earth", epochs)[0]
    sun_epoch = get_body_barycentric_posvel("sun", epochs)[0]
    # The same subtraction also removes the Sun's reflex displacement.
    residual = ((v0 - sun_v).xyz.to_value(u.au/u.day)[:, None] * EPOCH_OFFSETS * YEAR_DAYS
                - (earth_epoch - sun_epoch).xyz.to_value(u.au)
                + (r0 - sun_r).xyz.to_value(u.au)[:, None])
    perpendicular = residual - direction[:, None] * (direction @ residual)[None, :]
    return np.linalg.norm(perpendicular, axis=0)


def predict_geometry(mass, dl, ds, te, u0, earth):
    pi_rel = 1. / dl - 1. / ds
    theta = np.sqrt(legacy.KAPPA * mass * pi_rel)
    mu = theta * YEAR_DAYS / te
    rectilinear = theta[..., None] * np.hypot(u0, EPOCH_OFFSETS * YEAR_DAYS / te[..., None])
    annual = pi_rel[..., None] * earth
    return {"pi_rel_mas": pi_rel, "theta_E_mas": theta, "mu_rel_geo_mas_per_yr": mu,
            "separation_rectilinear_mas": rectilinear,
            "separation_sky_min_unknown_PA_mas": abs(rectilinear - annual),
            "separation_sky_max_unknown_PA_mas": rectilinear + annual}


def light_excess_over_source_dwarf(ds, gs, cs, sequence, dust):
    a0 = dust.column(ds)
    c0 = dust.intrinsic_color(a0, cs)
    absolute_source = gs - distance_modulus(ds) - dust.band(a0, c0, "G")
    dwarf_absolute, = sequence.lookup(c0, 1, (3,))
    return absolute_source, dwarf_absolute - absolute_source


def minmax(values):
    return np.stack([np.min(values, axis=0), np.max(values, axis=0)], axis=-1).tolist()


def blend_as_lens(target, photometry, gb_draws, te_draws, fit, sequence, dust):
    nominal_color = photometry["gaia_dr4_BP_RP_total"]
    gc = photometry["best_G_blend"]
    nominal = blend_photometry(gc, nominal_color, target, sequence, dust)
    source_nominal = solve_dwarf(nominal["G_source"], nominal["BP_RP_source"], sequence, dust)[1]
    # Uniform colour grid models the stated bounded uncertainty. Pair G_b with
    # its same-night-bootstrap tE, which keeps their photometric covariance.
    colors = np.linspace(nominal_color - C_TOL, nominal_color + C_TOL, 61)
    sample = blend_photometry(gb_draws[:, None], colors[None, :], target, sequence, dust)
    source_dist = solve_dwarf(sample["G_source"], sample["BP_RP_source"], sequence, dust)[1]
    source_pair_dist = solve_dwarf(sample["G_source"], sample["BP_RP_source"], sequence, dust,
                                   magnitude_offset=-2.5*np.log10(2.))[1]
    te = np.broadcast_to(te_draws[:, None], sample["D_L_kpc"].shape)
    earth = earth_projection(fit["t0_HJD_TDB"])

    # A rectangular photometric envelope answers what the colour range allows
    # without assigning a probability to its endpoints. tE uses its best fit
    # here, with the paired bootstrap used for the per-distance quantiles below.
    low, _, high = photometry["bootstrap_G_blend_q16_q50_q84"]
    gb_box = np.linspace(low, high, 41)[:, None]
    box = blend_photometry(gb_box, colors[None, :], target, sequence, dust)
    box_by_distance = {}
    by_distance = {}
    for ds in FIXED_SOURCES:
        valid = sample["D_L_kpc"] < ds
        item = {"photometric_sample_fraction_lens_in_front": float(valid.mean())}
        if np.any(valid):
            geometry = predict_geometry(sample["M_L_sun"][valid], sample["D_L_kpc"][valid], ds,
                                        te[valid], fit["u0"], earth)
            abs_g, offset = light_excess_over_source_dwarf(
                ds, sample["G_source"][valid], sample["BP_RP_source"][valid], sequence, dust
            )
            item.update({f"{key}_q16_q50_q84": np.quantile(value, Q, axis=0).tolist()
                         for key, value in geometry.items()})
            item.update({"source_M_G_q16_q50_q84": summarize(abs_g),
                         "source_mag_brighter_than_single_dwarf_q16_q50_q84": summarize(offset)})
        if nominal["D_L_kpc"] < ds:
            geometry = predict_geometry(nominal["M_L_sun"], nominal["D_L_kpc"], ds,
                                        np.asarray(fit["tE_days"]), fit["u0"], earth)
            abs_g, offset = light_excess_over_source_dwarf(ds, nominal["G_source"],
                                                          nominal["BP_RP_source"], sequence, dust)
            item["nominal"] = {key: value.tolist() for key, value in geometry.items()}
            item["nominal"].update({"source_M_G": float(abs_g),
                                    "source_mag_brighter_than_single_dwarf": float(offset)})
        valid_box = box["D_L_kpc"] < ds
        if np.any(valid_box):
            box_geometry = predict_geometry(box["M_L_sun"][valid_box], box["D_L_kpc"][valid_box],
                                            ds, np.asarray(fit["tE_days"]), fit["u0"], earth)
            box_by_distance[f"{ds:g}"] = {key: minmax(value) for key, value in box_geometry.items()}
        by_distance[f"{ds:g}"] = item

    # On 2–8 kpc the predicted thetaE and rectilinear separation increase
    # with D_S at fixed lens, so the two endpoints bound the whole interval.
    wide = {}
    for key in ("theta_E_mas", "mu_rel_geo_mas_per_yr", "separation_rectilinear_mas"):
        low_bound = np.asarray(box_by_distance["2"][key])[..., 0]
        high_bound = np.asarray(box_by_distance["8"][key])[..., 1]
        # If the photometric box overlaps D_S=2, the infimum is zero.
        if box["D_L_kpc"].max() >= 2.:
            low_bound = np.zeros_like(low_bound)
        wide[key] = np.stack([low_bound, high_bound], axis=-1).tolist()

    # For fixed lens photometry and tE, the minimum over position angle is
    # |a sqrt(pi_rel) - b pi_rel|. On the distance interval its minimum is
    # at an endpoint or at a zero, and the maximum is monotone in pi_rel.
    valid_high = box["D_L_kpc"] < 8.
    mass_at_high = box["M_L_sun"][valid_high]
    d_at_high = box["D_L_kpc"][valid_high]
    p_low = np.maximum(0., 1. / d_at_high - 1. / 2.)
    p_high = 1. / d_at_high - 1. / 8.
    te_best = fit["tE_days"]
    a = np.sqrt(legacy.KAPPA * mass_at_high[:, None]) * np.hypot(
        fit["u0"], EPOCH_OFFSETS * YEAR_DAYS / te_best
    )
    apparent_min_low = abs(a*np.sqrt(p_low[:, None]) - earth*p_low[:, None])
    apparent_min_high = abs(a*np.sqrt(p_high[:, None]) - earth*p_high[:, None])
    zero = (a / earth)**2
    minimum = np.minimum(apparent_min_low, apparent_min_high)
    minimum[(p_low[:, None] <= zero) & (zero <= p_high[:, None])] = 0.
    maximum = a*np.sqrt(p_high[:, None]) + earth*p_high[:, None]
    wide_sky = np.stack([minimum.min(axis=0), maximum.max(axis=0)], axis=-1)

    return {
        "assumption": "All G, BP, and RP blend light is supplied by one mean-sequence dwarf.",
        "color_search_interval_BP_RP": [float(colors[0]), float(colors[-1])],
        "quantile_method": "Equal weights across the bounded colour grid and paired (G_blend,tE) bootstrap draws, conditional on D_L < D_S at each D_S. These are scenario predictions.",
        "epoch_julian_years": EPOCHS.tolist(),
        "elapsed_julian_yr_after_2026p26": EPOCH_OFFSETS.tolist(),
        "earth_apparent_correction_mas_per_mas_of_pi_rel": earth.tolist(),
        "nominal": {key: float(value) for key, value in nominal.items()},
        "nominal_source_distance_if_single_dwarf_kpc": float(source_nominal),
        "nominal_source_distance_if_equal_brightness_dwarf_pair_kpc": float(
            solve_dwarf(nominal["G_source"], nominal["BP_RP_source"], sequence, dust,
                        magnitude_offset=-2.5*np.log10(2.))[1]
        ),
        "photometric_ensemble_q16_q50_q84": {key: summarize(value) for key, value in sample.items()},
        "source_distance_if_single_dwarf_kpc_q16_q50_q84": summarize(source_dist),
        "photometric_draw_fraction_with_compatible_background_single_dwarf": float(
            np.mean(source_dist > sample["D_L_kpc"])
        ),
        "photometric_draw_fraction_with_compatible_background_equal_dwarf_pair": float(
            np.mean(source_pair_dist > sample["D_L_kpc"])
        ),
        "conditional_on_DS_kpc": by_distance,
        "photometric_box": {
            "G_blend_bounds_mag": [low, high],
            "tE_days": fit["tE_days"],
            "lens_and_source_photometry_min_max": {key: minmax(value.ravel()) for key, value in box.items()},
            "conditional_on_DS_kpc": box_by_distance,
            "rectilinear_envelope_over_DS_2_to_8_kpc": wide,
            "apparent_sky_separation_envelope_unknown_PA_over_DS_2_to_8_kpc_mas": wide_sky.tolist(),
        },
    }


def save_plot(outdir, edges, values, source_d, source_weights, d_widths):
    plt.style.use("default")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    ax = axes[0]
    mass = np.sqrt(edges[:-1] * edges[1:])
    for label, color, style, p in values:
        good = p > 0
        ax.plot(mass[good], (p / np.diff(np.log10(edges)))[good], style, color=color, label=label)
    ax.set(xscale="log", xlim=(.08, 8.), xlabel=r"Lens mass ($M_\odot$)",
           ylabel="Probability density per dex")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax = axes[1]
    for label, color, style, p in source_weights:
        ax.plot(source_d, p / p.sum() / d_widths, style, color=color, label=label)
    ax.set(xscale="log", xlim=(.55, 17.), xlabel=r"Source distance $D_\mathrm{S}$ (kpc)",
           ylabel="Probability density per dex")
    ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(False, which="both")
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(outdir / "mass_population_comparison.pdf")
    fig.savefig(outdir / "mass_population_comparison.png", dpi=200)
    plt.close(fig)


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_table(path, columns):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=OUTPUT)
    parser.add_argument("--inputs", type=Path, default=OUTPUT / "inputs",
                        help="directory with Gaia and calibration inputs")
    parser.add_argument("--grid-scale", type=int, default=1)
    args = parser.parse_args()
    if args.grid_scale < 1:
        parser.error("--grid-scale must be positive")
    args.outdir.mkdir(parents=True, exist_ok=True)
    primary = args.inputs
    dr3, = read_csv(primary / "gaia_dr3_target.csv")
    dr4, = read_csv(primary / "gaia_dr4_target.csv")
    field_rows = read_csv(primary / "gaia_dr4_field.csv.gz")
    if len({row["source_id"] for row in field_rows}) != len(field_rows):
        raise ValueError("Gaia field query has duplicate source IDs")
    extinction, = (row for row in read_csv(primary / "gaia_dr4_tge.csv")
                   if row["optimum_hpx_flag"].lower() == "true" and int(row["status"]) == 0)
    a0 = float(extinction["a0_median"])
    sf11 = float(ElementTree.parse(primary / "irsa_dust_sfd_sf11.xml")
                 .findtext(".//refPixelValueSandF").split()[0])
    sequence = DwarfSequence(primary / "EEM_dwarf_UBVIJHK_colors_Teff.txt")
    coeffs = primary / "Fitz19_DR4_MainSequence.csv"
    dust = Dust(coeffs, a0)
    fit, photometry, gb_draws, te_draws = fit_photometry(dr4)
    gerr = photometry["gaia_dr4_G_total_formal_sigma"]
    print("Reproducing both legacy calculations", flush=True)
    legacy_cases, old_prior, old_post = reproduce_old(fit, sequence, dust, gb_draws, gerr)

    scale = args.grid_scale
    n_source = 240 * scale
    n_sub = 8
    log_edges = np.linspace(np.log(.02), np.log(30.), n_source*n_sub + 1)
    fine_edges = np.exp(log_edges)
    distances = np.sqrt(fine_edges[:-1] * fine_edges[1:])
    coarse_edges = fine_edges[::n_sub]
    model_distances = np.sqrt(coarse_edges[:-1] * coarse_edges[1:])
    models = analogue_models(field_rows, photometry, sequence, dust, distances, np.diff(fine_edges))
    coarse_weights = {name: model["field"].reshape(n_source, n_sub).sum(axis=1)
                      for name, model in models.items()}
    active = np.any(np.stack(list(coarse_weights.values())) > 1e-15, axis=0)
    edges = grid_edges(scale)
    model = LensCalculation(edges, 180*scale, fit["tE_days"], "evolved_Kroupa", sequence, dust, gb_draws, gerr)
    print(f"Integrating the evolved population at {active.sum()} field distance nodes", flush=True)
    light_cases = {
        "timescale_blend_limit": dust,
        "timescale_blend_limit_h100pc": Dust(coeffs, a0, height=.100),
        "timescale_blend_limit_h150pc": Dust(coeffs, a0, height=.150),
        "timescale_blend_limit_SF11_RV3p1": Dust(coeffs, 3.1*sf11),
    }
    pop, curves, rates = model.distribution(
        model_distances[active], {name: p[active] for name, p in coarse_weights.items()}, light_cases
    )
    sources, rate_columns = {}, {}
    for case, rate in rates.items():
        all_rates = np.zeros(n_source)
        all_rates[active] = rate / np.max(rate)
        rate_columns[case] = np.repeat(all_rates, n_sub)
    for key, field in models.items():
        sources[key] = {"selection": field["selection"],
                        "field_only": source_summary(distances, np.ones_like(distances), field)}
        for case, rate in rate_columns.items():
            sources[key][case] = source_summary(distances, rate, field)

    conditional = {}
    condition_sources = np.asarray(FIXED_SOURCES)
    fixed, _, fixed_rates = model.distribution(
        condition_sources, {f"{d:g}": p for d, p in zip(condition_sources, np.eye(len(FIXED_SOURCES)))},
        {"timescale_blend_limit": dust}
    )
    for i, ds in enumerate(condition_sources):
        key = f"{ds:g}"
        conditional[key] = {case: values[key] for case, values in fixed.items()}
        conditional[key]["event_rate_relative_to_DS3p4"] = float(fixed_rates["prior"][i] / fixed_rates["prior"][2])

    print("Solving the blend-as-lens photometry and geometry", flush=True)
    scenario = blend_as_lens(dr4, photometry, gb_draws, te_draws, fit, sequence, dust)
    pm_shift = np.hypot(float(dr4["pmra"]) - float(dr3["pmra"]),
                        float(dr4["pmdec"]) - float(dr3["pmdec"]))
    fg = models["fiducial"]["field"]
    fiducial_source_pdf = {case: fg * rate for case, rate in rate_columns.items()}
    record = {
        "quantile_order": ["q16", "q50_median", "q84"],
        "method": {
            "population": "The original evolved Kroupa population and thin+thick lenses, with common Rayleigh relative transverse speed (sigma = 40 km/s per component) and no target Gaia astrometric inputs.",
            "rate": "The field probabilities multiply dGamma integrated over lens mass, distance and speed. dGamma is proportional to lens number density times 2 R_E v. The timescale kernel Gaussian-smooths dGamma/dtE around the saved fit. Each source is rate weighted once.",
            "sigma_velocity_component_km_s": SIGMA_V,
            "tE_likelihood_mean_days": fit["tE_days"],
            "tE_likelihood_sigma_days": SIGMA_TE,
            "mass_velocity_scaling": "M is proportional to v^2 at fixed D_L, D_S and t_E.",
            "field": "One degree around J1932. Use RUWE < 1.4, reliable ordinary all_source_astrometry solutions, and match observed deblended G and BP-RP. A normalized parallax likelihood per analogue uses the formal uncertainty and subtracts tentative_parallax_bias. Include negative and low-S/N parallaxes. Average the per-star distance probabilities with equal star weights before event weighting.",
            "field_distance_grid_kpc": [float(fine_edges[0]), float(fine_edges[-1])],
            "field_evolution": "Dwarf-like means within the single-dwarf sequence or fainter than its equal-brightness binary envelope at dereddened BP-RP. Brighter objects are evolved candidates. The separate XP diagnostic counts log g >= 4 as dwarf-like among analogues with catalog gravities, using the parallax distance probabilities for event reweighting.",
            "lens_light": "For each surviving star, require G_lens >= G_blend. Marginalize over the blend-magnitude bootstrap and the Gaia G flux error independently of the Gaussian timescale likelihood. Remnants are dark.",
            "lens_mass_to_absolute_G": "Pecaut & Mamajek mean dwarf sequence (online 2022-04-16 edition); interpolate linearly in mass. Evaluate the Gaia DR4 extinction law at the tabulated intrinsic colour clipped to its calibrated range (-0.04 to 2.4).",
            "dust": "Exponential vertical density, Sun 25 pc above the plane. Integrate along the sightline and normalize to the optimum Gaia DR4 total A0 pixel. Use official Gaia DR4 main-sequence coefficients with intrinsic BP-RP.",
            "dust_scale_height_pc": 1000*dust.height,
            "heliocentric_forecast": "For each epoch the apparent parallax correction is the projected Earth displacement from rectilinear motion at peak times pi_rel. Its vector sum with rectilinear separation is bounded over unknown sky position angle.",
        },
        "inputs": {
            path.name: {"sha256": file_sha256(path)}
            for path in sorted(primary.iterdir()) if path.is_file()
        },
        "provenance": {
            "tap_endpoint": "https://gea.esac.esa.int/tap-server/tap/async",
            "tap_retrieval_date_UTC": "2026-12-06",
            "field_query_count": len(field_rows),
            "citations": MODEL_CITATIONS,
        },
        "Gaia_target_astrometry": {
            "DR3": {key: float(dr3[key]) for key in ("parallax", "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error", "ruwe")},
            "DR4": {key: float(dr4[key]) for key in ("parallax", "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error", "ruwe")},
            "proper_motion_vector_difference_mas_per_yr": float(pm_shift),
        },
        "dust_column": {
            "DR4_total_A0_median_mag": a0,
            "DR4_total_A0_uncertainty_mag": float(extinction["a0_uncertainty"]),
            "DR4_optimal_HEALPix_level": int(extinction["healpix_level"]),
            "DR4_optimal_HEALPix_id": int(extinction["healpix_id"]),
            "n_tracers": int(extinction["num_tracers_used"]),
            "IRSA_SF11_E_BminusV_at_target_mag": sf11,
        },
        "photometry": photometry,
        "legacy": legacy_cases,
        "empirical_source_distances": sources,
        "empirical_population": pop,
        "empirical_mass_KL_bits_tE_posterior_to_prior": mass_kl_bits(curves["timescale"]["fiducial"], curves["prior"]["fiducial"]),
        "conditional_lens_population_by_DS_kpc": conditional,
        "blend_as_lens": scenario,
        "quadrature": {
            "mass_bins": len(edges) - 1,
            "fine_field_distance_bins": len(distances),
            "lens_integration_source_nodes": int(active.sum()),
            "lens_distance_order": 180*scale,
            "timescale_order": 9,
            "largest_discarded_field_probability": max(float(p[~active].sum()) for p in coarse_weights.values()),
        },
    }
    (args.outdir / "mass_results.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
    write_table(args.outdir / "mass_distributions.csv", {
        "mass_Msun": model.mass, "bin_lower": edges[:-1], "bin_upper": edges[1:],
        **{f"empirical_{name}": pmf["fiducial"] for name, pmf in curves.items()},
    })
    legacy_edges = grid_edges(1)
    write_table(args.outdir / "legacy_mass_distributions.csv", {
        "mass_Msun": np.sqrt(legacy_edges[:-1]*legacy_edges[1:]),
        "bin_lower": legacy_edges[:-1], "bin_upper": legacy_edges[1:],
        **{f"{case}_prior": p for case, p in old_prior.items()},
        **{f"{case}_timescale": p for case, p in old_post.items()},
    })
    write_table(args.outdir / "source_distributions.csv", {
        "DS_kpc": distances,
        "bin_lower_kpc": fine_edges[:-1], "bin_upper_kpc": fine_edges[1:],
        "field_probability": fg,
        "CMD_dwarf_like_joint_field_probability": models["fiducial"]["dwarf"],
        **{f"{case}_probability": p/p.sum() for case, p in fiducial_source_pdf.items()},
    })
    if scale == 1:
        save_plot(args.outdir, edges,
                  [("Legacy rate prior", ".4", "--", old_prior["evolved_population"]),
                   ("Legacy with timescale", ".4", "-", old_post["evolved_population"]),
                   ("Gaia analogues with timescale", "#326da8", "-", curves["timescale"]["fiducial"]),
                   ("Gaia analogues with timescale and light limit", "#a64b28", "-", curves["timescale_blend_limit"]["fiducial"])],
                  distances,
                  [("Gaia analogues", ".4", "--", fg),
                   ("Event-rate weighted", "#326da8", "-", fiducial_source_pdf["prior"]),
                   ("Timescale and light limit", "#a64b28", "-", fiducial_source_pdf["timescale_blend_limit"])],
                  np.diff(np.log10(fine_edges)))
    print(f"Saved results in {args.outdir.absolute()}", flush=True)


if __name__ == "__main__":
    main()
