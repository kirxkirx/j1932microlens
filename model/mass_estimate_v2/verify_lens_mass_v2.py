"""Independently check the J1932 field selection and integrate the lens rate in speed."""
import argparse
import csv
import gzip
import json
import site
from pathlib import Path

# Isolated mode omits the trusted local NumPy/Astropy installation.
import sys
sys.path.append(site.getusersitepackages())

import numpy as np
from numpy.polynomial.polynomial import polyval2d
from scipy.optimize import root
from scipy.special import logsumexp, ndtri
from scipy.stats import qmc


def disk_density(distance):
    """Relative local thin+thick disk space density on the J1932 sightline."""
    lon, lat = np.deg2rad([16.516591, -18.834425])
    projected = distance * np.cos(lat)
    radius = np.hypot(8.2 - projected * np.cos(lon), projected * np.sin(lon))
    height_difference = .025 - np.abs(.025 + distance * np.sin(lat))
    return np.exp((8.2 - radius) / 2.6 + height_difference / .3) + .12 * np.exp(
        (8.2 - radius) / 3.6 + height_difference / .9
    )


def categorical_quantiles(values, weights, quantiles=(.16, .50, .84)):
    order = np.argsort(values)
    cdf = np.cumsum(weights[order])
    return np.interp(np.asarray(quantiles) * cdf[-1], cdf, values[order]).tolist()


def field_distance(data_file, photometry):
    with gzip.open(data_file, 'rt') as source:
        field = np.genfromtxt(source, delimiter=',', names=True, dtype=None, encoding=None)
    center = np.deg2rad([293.18203794792, -22.65921630953])
    ra, dec = np.deg2rad([field["ra"], field["dec"]])
    chord2 = (np.sin((dec - center[1])/2)**2
              + np.cos(dec)*np.cos(center[1])*np.sin((ra-center[0])/2)**2)
    assert np.max(chord2) <= np.sin(np.deg2rad(.5))**2
    assert len(np.unique(field["source_id"])) == len(field)
    matches = (
        (field["ruwe"] < 1.4) &
        ~field["unreliable_astrometry"] &
        (field["astrometry_origin"] == 'all_source_astrometry') &
        (field["source_id"] != 6771631226280730240) &
        (np.abs(field["phot_g_mean_mag"] - photometry["best_G_source"]) <= .25) &
        (np.abs(field["bp_rp"] - photometry["gaia_dr4_BP_RP_total"]) <= .15)
    )
    parallax = (field["parallax"] - field["tentative_parallax_bias"])[matches]
    uncertainty = field["parallax_error"][matches]
    valid = np.isfinite(parallax) & np.isfinite(uncertainty) & (uncertainty > 0)
    parallax, uncertainty = parallax[valid], uncertainty[valid]
    distances = np.geomspace(.02, 30, 3000)
    weights = disk_density(distances) * distances**2 * np.gradient(distances)
    description = {"raw_rows": int(len(field)), "quality_and_color_matches": int(len(parallax))}
    for factor in (1., 1.2, 1.3):
        likelihood = -.5 * ((parallax[:, None] - 1./distances) / (uncertainty[:, None] * factor))**2
        log_weight = likelihood + np.log(weights)
        star_pdf = np.exp(log_weight - logsumexp(log_weight, axis=1, keepdims=True))
        pdf = star_pdf.mean(axis=0)
        if factor == 1.:
            fiducial = pdf
        description[f"DS_q16_q50_q84_with_parallax_error_scale_{factor:.1f}"] = categorical_quantiles(
            distances, pdf
        )
    return distances, fiducial, description


def power_integral(lower, upper, exponent):
    return (upper**exponent - lower**exponent) / exponent


def draw_lens_mass(uniform, survival):
    low = power_integral(.08, .5, -.3)
    high = .5 * power_integral(.5, 100., -1.3)
    is_low = uniform < low / (low + high)
    t = uniform * (low + high)
    birth_mass = np.empty_like(t)
    birth_mass[is_low] = (.08 ** -.3 - .3 * t[is_low]) ** (-1/.3)
    birth_mass[~is_low] = (.5 ** -1.3 - 2.6*(t[~is_low]-low)) ** (-1/1.3)
    luminous = survival < np.minimum(1., birth_mass**-2.5)
    remnant = np.select([birth_mass < 8, birth_mass < 20], [.109*birth_mass+.394, 1.4], default=7.)
    return np.where(luminous, birth_mass, remnant), luminous


def read_dwarf_table(path):
    lines = path.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('#SpT'))
    ix = [lines[start].split().index(s) for s in ('Msun', 'M_G', 'Bp-Rp')]
    values = []
    for line in lines[start+1:]:
        if line.startswith('#'):
            break
        fields = line.split()
        if fields and all(fields[i] != '...' for i in ix):
            values.append([float(fields[i]) for i in ix])
    return np.array(values)[::-1].T


def model_dust(distance, total_column):
    """Integrate vertical exponential, splitting at the plane when needed."""
    height_scale = .125
    slope = abs(np.sin(np.deg2rad(-18.834425)))
    plane_crossing = .025 / slope
    column_to_plane = height_scale * (1 - np.exp(-.025 / height_scale)) / slope
    column = np.where(
        distance <= plane_crossing,
        height_scale * (np.exp((slope*distance - .025)/height_scale) - np.exp(-.025/height_scale)) / slope,
        column_to_plane + height_scale * (1 - np.exp((.025 - slope*distance)/height_scale)) / slope,
    )
    return total_column * column / (column_to_plane + height_scale / slope)


def extinction_coefficient(input_dir, band):
    with (input_dir/"Fitz19_DR4_MainSequence.csv").open(newline="") as stream:
        ext, = (row for row in csv.DictReader(stream)
                if row["Kname"] == f"k{band}" and row["Xname"] == "BPRP")
    poly = np.zeros((4, 4))
    for name, (c_power, a_power) in {
        "Intercept": (0, 0), "X": (1, 0), "X2": (2, 0), "X3": (3, 0), "A": (0, 1),
        "A2": (0, 2), "A3": (0, 3), "XA": (1, 1), "AX2": (2, 1), "XA2": (1, 2)
    }.items():
        poly[c_power, a_power] = ext[name]
    return poly


def apparent_g(mass, distance, input_dir, total_column):
    sequence_mass, sequence_mag, sequence_color = read_dwarf_table(input_dir/"EEM_dwarf_UBVIJHK_colors_Teff.txt")
    absolute = np.interp(mass, sequence_mass, sequence_mag)
    color = np.clip(np.interp(mass, sequence_mass, sequence_color), -.04, 2.4)
    dust = model_dust(distance, total_column)
    return absolute + 10. + 5.*np.log10(distance) + dust*polyval2d(
        color, dust, extinction_coefficient(input_dir, "G")
    )


def nominal_blend_check(input_dir, rec):
    """Solve directly for dwarf mass and distance from G and BP-RP."""
    phot = rec["photometry"]
    blend_g = phot["gaia_dr4_G_total"] - 2.5*np.log10(1.-phot["best_fs_G"])
    bp_rp = phot["gaia_dr4_BP_RP_total"]
    total_dust = rec["dust_column"]["DR4_total_A0_median_mag"]
    seq_m, seq_g, seq_c = read_dwarf_table(input_dir/"EEM_dwarf_UBVIJHK_colors_Teff.txt")
    ext_g = extinction_coefficient(input_dir, "G")
    ext_color = extinction_coefficient(input_dir, "BP") - extinction_coefficient(input_dir, "RP")

    def residual(params):
        log_d, mass = params
        distance = np.exp(log_d)
        absolute_g = np.interp(mass, seq_m, seq_g)
        color = np.interp(mass, seq_m, seq_c)
        a0 = model_dust(distance, total_dust)
        return (absolute_g + 10 + 5*np.log10(distance) + a0*polyval2d(color, a0, ext_g) - blend_g,
                color + a0*polyval2d(color, a0, ext_color) - bp_rp)

    solution = root(residual, [np.log(1.5), .9])
    if not solution.success:
        raise ValueError(solution.message)
    log_dl, mass = solution.x
    dl = np.exp(log_dl)
    nominal = rec["blend_as_lens"]["nominal"]
    np.testing.assert_allclose([mass, dl], [nominal["M_L_sun"], nominal["D_L_kpc"]], rtol=1e-9)
    result = {"M_L_sun": float(mass), "D_L_kpc": float(dl), "predictions": {}}
    for ds in (2., 3.4, 5., 8.):
        theta = np.sqrt(8.144 * mass * (1./dl-1./ds))
        mu = theta * 365.25 / rec["method"]["tE_likelihood_mean_days"]
        comparison = rec["blend_as_lens"]["conditional_on_DS_kpc"][f"{ds:g}"]["nominal"]
        np.testing.assert_allclose([theta, mu],
                                   [comparison["theta_E_mas"], comparison["mu_rel_geo_mas_per_yr"]],
                                   rtol=1e-9)
        result["predictions"][f"{ds:g}"] = {
            "theta_E_mas": float(theta), "mu_rel_geo_mas_per_yr": float(mu)}
    return result


def population_check(input_dir, rec, draws_power, seed):
    # Direct draws over D_S, foreground lens distance, birth mass, lifetime,
    # speed, and bootstrap index for the upper limit on luminous-lens flux.
    draws = qmc.Sobol(d=6, scramble=True, seed=seed).random_base2(draws_power).T
    ds_grid, ds_weights, field = field_distance(input_dir/"gaia_dr4_field.csv.gz", rec["photometry"])
    ds = np.interp(draws[0], np.cumsum(ds_weights) - .5*ds_weights, ds_grid)
    dl = ds * draws[1]
    mass, luminous = draw_lens_mass(draws[2], draws[3])
    unit_speed = np.sqrt(-2. * np.log1p(-draws[4]))
    re = np.sqrt(8.144 * mass * (1./dl - 1./ds)) * dl * 149597870.7
    rate_per_unit_speed = disk_density(dl) * ds * re * unit_speed
    scaled_timescale = re / unit_speed / 86400.
    event_weight = rate_per_unit_speed * 40.
    timescale = scaled_timescale / 40.
    t_mean = rec["method"]["tE_likelihood_mean_days"]
    time_weight = event_weight * np.exp(-.5*((timescale-t_mean)/2.)**2)

    # Independent check of the absolute G threshold with moderate Gaussian
    # approximation to the saved night-block bootstrap magnitude interval.
    g_low, g_peak, g_high = rec["photometry"]["bootstrap_G_blend_q16_q50_q84"]
    g_blend = g_peak + (g_high-g_low)/2. * ndtri(draws[5])
    g_lens = apparent_g(mass, dl, input_dir, rec["dust_column"]["DR4_total_A0_median_mag"])
    passes_light_limit = (g_lens >= g_blend) | ~luminous
    light_weight = time_weight * passes_light_limit

    output = {"draws": int(len(ds)), "field": field, "seed": seed,
              "light_limit": "Gaussian approximation to the blend bootstrap, sigma = (q84-q16)/2"}
    for label, weights in [("prior", event_weight), ("timescale", time_weight),
                            ("timescale_blend_limit", light_weight)]:
        output[label] = {
            "M_sun_q16_q50_q84": categorical_quantiles(mass, weights),
            "DL_kpc_q16_q50_q84": categorical_quantiles(dl, weights),
            "DS_kpc_q16_q50_q84": categorical_quantiles(ds, weights),
            "P_M_gt_1": float(weights[mass > 1].sum() / weights.sum()),
            "effective_samples": float(weights.sum()**2 / np.sum(weights**2)),
        }
    output["velocity_assumption_sensitivity"] = {}
    for sigma in (25., 40., 60., 80.):
        t_weights = rate_per_unit_speed * np.exp(-.5*((scaled_timescale/sigma-t_mean)/2.)**2)
        output["velocity_assumption_sensitivity"][f"{sigma:g}"] = {
            "M_sun_with_timescale_q16_q50_q84": categorical_quantiles(mass, t_weights),
            "M_sun_with_timescale_and_light_cap_q16_q50_q84": categorical_quantiles(
                mass, t_weights*passes_light_limit
            ),
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--reference-results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws-power", type=int, default=20)
    parser.add_argument("--seed", type=int, default=51)
    args = parser.parse_args()
    reference = json.loads(args.reference_results.read_text())
    record = population_check(args.inputs, reference, args.draws_power, args.seed)
    record["nominal_blend_as_lens"] = nominal_blend_check(args.inputs, reference)
    for key in ("prior", "timescale", "timescale_blend_limit"):
        for quantity in ("M_sun_q16_q50_q84", "DL_kpc_q16_q50_q84"):
            np.testing.assert_allclose(record[key][quantity],
                                       reference["empirical_population"][key]["fiducial"][quantity],
                                       rtol=0.035, atol=0.002)
    args.out.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
