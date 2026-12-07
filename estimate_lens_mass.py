#!/usr/bin/env python3
"""Event-rate-weighted statistical lens masses under explicit population scenarios.

This is a conditional population calculation, not a lens-mass measurement.
See PHYSICAL_INTERPRETATION.md for assumptions and limitations. No live queries.
"""
import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/microlens-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import astropy.units as u
from astropy.constants import G, M_sun, c, au, kpc
from astropy.coordinates import SkyCoord, CartesianRepresentation, get_body_barycentric_posvel
from astropy.time import Time
from scipy.special import i0e
from scipy.stats import norm

from plot_lightcurve import PUBLICATION_STYLE

ROOT = Path(__file__).resolve().parent
LON, LAT = np.deg2rad([16.516591, -18.834425])
R0, Z0 = 8.2, .025
RE_KM2_PER_MSUN_KPC = (4*G*M_sun*kpc/c**2).to_value(u.km**2)
KAPPA = 8.144  # mas / solar mass


def disk_density(dl):
    radius = np.hypot(R0-dl*np.cos(LAT)*np.cos(LON), dl*np.cos(LAT)*np.sin(LON))
    height = Z0+dl*np.sin(LAT)
    thin = np.exp((R0-radius)/2.6+(abs(Z0)-abs(height))/.3)
    thick = .12*np.exp((R0-radius)/3.6+(abs(Z0)-abs(height))/.9)
    return thin+thick


def source_grid(kind, count):
    if isinstance(kind, (float, int)):
        return np.array([kind]), np.ones(1)
    # Quantile approximation to a lognormal, not a new parallax likelihood.
    median, low, high = ((3.428, 2.326, 5.271) if kind == "photogeometric"
                         else (5.607, 3.465, 8.327))
    z = norm.ppf((np.arange(count)+.5)/count)
    sigma = .5*np.log(high/low)
    distance = median*np.exp(sigma*z)
    good = (distance >= .3) & (distance <= 15)
    return distance[good], np.ones(np.count_nonzero(good))/np.count_nonzero(good)


def kroupa(m):
    return np.where(m < .08, 12.5*m**-.3, np.where(m < .5, m**-1.3, .5*m**-2.3))


def mass_population(edges, population):
    mid = np.sqrt(edges[:-1]*edges[1:])
    width = np.diff(edges)
    if population == "low_mass_stars":
        weight = kroupa(mid)*width*((mid >= .08) & (mid <= 1))
        components = {"surviving_stars": weight}
    elif population in ("evolved_Kroupa", "substellar_evolved"):
        # Deliberately simple present-day model: constant births over 10 Gyr.
        birth_edges = np.geomspace(.01 if population == "substellar_evolved" else .08, 100, 100001)
        birth = np.sqrt(birth_edges[:-1]*birth_edges[1:])
        number = kroupa(birth)*np.diff(birth_edges)
        alive = np.minimum(1., birth**-2.5)
        hist = lambda m, w: np.histogram(m, bins=edges, weights=w)[0]
        components = {"surviving_stars": hist(birth[birth >= .08], (number*alive)[birth >= .08])}
        if population == "substellar_evolved":
            components["brown_dwarfs"] = hist(birth[birth < .08], number[birth < .08])
        for label, selected, final in [
            ("white_dwarfs", (birth >= 1) & (birth < 8), .109*birth+.394),
            ("neutron_stars", (birth >= 8) & (birth < 20), np.full_like(birth, 1.4)),
            ("black_holes", birth >= 20, np.full_like(birth, 7.))]:
            components[label] = hist(final[selected], number[selected]*(1-alive[selected]))
        weight = sum(components.values())
    else:
        raise ValueError(population)
    total = weight.sum()
    return weight/total, {name: weights/total for name, weights in components.items()}


def gaia_drift(dl, ds, reference_jd):
    """Sensitivity only: trust catalog source PM, circular lens rotation, solar/Earth reflex."""
    coord = SkyCoord(293.18203794792*u.deg, -22.65921630953*u.deg,
                     pm_ra_cosdec=-7.777*u.mas/u.yr, pm_dec=-16.168*u.mas/u.yr)
    gal = coord.galactic
    mu = np.array([gal.pm_l_cosb.value, gal.pm_b.value])
    el = np.array([np.sin(LON), np.cos(LON), 0.])
    eb = np.array([np.sin(LAT)*np.cos(LON), -np.sin(LAT)*np.sin(LON), np.cos(LAT)])
    x, y = R0-dl*np.cos(LAT)*np.cos(LON), dl*np.cos(LAT)*np.sin(LON)
    phi = np.arctan2(y, x)
    lens = np.array([-232*np.sin(phi), 232*np.cos(phi), np.zeros_like(dl)])
    sun = np.array([-11.1, 232+12.24, 7.25])
    helio_lens = np.array([el@(lens-sun[:, None]), eb@(lens-sun[:, None])])
    earth = get_body_barycentric_posvel("earth", Time(reference_jd, format="jd", scale="tdb"))[1]
    eg = SkyCoord(CartesianRepresentation(earth.xyz.to_value(u.km/u.s)*u.kpc), frame="icrs").galactic.cartesian.xyz.value
    physical_earth = eg*np.array([-1, 1, 1])
    earth_tan = np.array([el@physical_earth, eb@physical_earth])
    drift = helio_lens - 4.74047*dl[None, :]*mu[:, None] - (1-dl/ds)[None, :]*earth_tan[:, None]
    return np.hypot(*drift)


def quantiles(values, weights, q=(.16, .5, .84)):
    order = np.argsort(values)
    values, weights = np.asarray(values)[order], np.asarray(weights)[order]
    good = weights > 0
    values, weights = values[good], weights[good]
    cumulative = np.cumsum(weights)-.5*weights
    return np.interp(np.array(q)*weights.sum(), cumulative, values).tolist()


def calculate(case, mass_edges, te, reference_jd, n_distance=180, n_source=31, n_time=9):
    mass = np.sqrt(mass_edges[:-1]*mass_edges[1:])
    number, components = mass_population(mass_edges, case.get("population", "low_mass_stars"))
    ds_grid, ds_weights = source_grid(case["source"], n_source)
    node, weight = np.polynomial.legendre.leggauss(n_distance)
    x, dx = (node+1)/2, weight/2
    tn, tw = np.polynomial.hermite.hermgauss(n_time)
    times = (te+np.sqrt(2)*2.0*tn)*86400
    tw = tw/np.sqrt(np.pi)
    likelihood_mass = np.zeros_like(mass)
    dl_values, dl_weights, theta_values, theta_weights = [], [], [], []
    source_evidence = []
    for ds, source_weight in zip(ds_grid, ds_weights):
        dl = x*ds
        re2 = RE_KM2_PER_MSUN_KPC*mass[:, None]*(dl*(1-x))[None, :]
        sigma = np.full_like(dl, case["sigma_kms"])
        drift = np.zeros_like(dl)
        if case.get("gaia_motion", False):
            drift = gaia_drift(dl, ds, reference_jd)
            # 3 mas/yr per component is an assumed systematic allowance.
            sigma = np.hypot(sigma, 4.74047*dl*3.)
        kernel = np.zeros_like(re2)
        for seconds, wt in zip(times, tw):
            speed = np.sqrt(re2)/seconds
            # Integral of 2 RE v p(v) delta(tE-RE/v) dv. Constants cancel.
            z = speed*drift[None, :]/sigma[None, :]**2
            kernel += wt*re2**2/(sigma[None, :]**2*seconds**4)*np.exp(
                -.5*((speed-drift[None, :])/sigma[None, :])**2)*i0e(z)
        kernel *= (disk_density(dl)*ds*dx*source_weight)[None, :]
        likelihood_mass += kernel.sum(axis=1)
        joint = kernel*number[:, None]
        dl_values.extend(dl)
        dl_weights.extend(joint.sum(axis=0))
        theta = np.sqrt(KAPPA*mass[:, None]*(1/dl-1/ds)[None, :])
        # Only binned theta is needed for predictive planning, not a measurement.
        theta_edges = np.geomspace(.005, 50, 181)
        theta_hist, _ = np.histogram(theta, bins=theta_edges, weights=joint)
        theta_values.extend(np.sqrt(theta_edges[:-1]*theta_edges[1:]))
        theta_weights.extend(theta_hist)
        source_evidence.append(joint.sum())
    posterior = likelihood_mass*number
    evidence = posterior.sum()
    posterior /= evidence
    event_prior = number*np.sqrt(mass)
    event_prior /= event_prior.sum()
    summary = {"assumptions": case, "M_sun_q16_q50_q84": quantiles(mass, posterior),
               "M_sun_q025_q975": quantiles(mass, posterior, (.025, .975)),
               "DL_kpc_q16_q50_q84": quantiles(dl_values, dl_weights),
               "thetaE_mas_predictive_q16_q50_q84": quantiles(theta_values, theta_weights),
               "source_distance_nodes_kpc": ds_grid.tolist(),
               "population_number_fractions": {key: float(value.sum()) for key, value in components.items()},
               "event_conditioned_component_fractions": {key: float(np.sum(likelihood_mass*value)/evidence)
                                                          for key, value in components.items()},
               "P_M_gt_1": float(posterior[mass > 1].sum()),
               "P_M_lt_008": float(posterior[mass < .08].sum()),
               "P_M_gt_3": float(posterior[mass > 3].sum()),
               "event_prior_M_q16_q50_q84": quantiles(mass, event_prior)}
    return summary, posterior, event_prior


def save_mass_plots(out, mass, logwidth, curves, reference_prior, summaries):
    """Render saved population probabilities without changing their calculation."""
    plt.rcParams.update(PUBLICATION_STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.5))
    for name, label in [("reference", "Reference: σ = 40 km/s"), ("velocity_25", "σ = 25 km/s"),
                         ("velocity_80", "σ = 80 km/s")]:
        axes[0].plot(mass, curves[name]/logwidth, label=label, lw=2)
    axes[0].plot(mass, reference_prior/logwidth, "--", color="0.5",
                 label=r"Event-rate prior before $t_E$", lw=2)
    axes[0].set_xscale("log")
    axes[0].set_xlim(.08, 1.)
    axes[0].set_xlabel(r"Lens mass ($M_\odot$)")
    axes[0].set_ylabel("Probability density per dex")
    axes[0].set_title(r"Conditional on a 0.08–1 $M_\odot$ stellar lens", fontsize=20)
    axes[0].legend(fontsize=16)
    names = ["Ds_1", "reference", "geometric_distance", "velocity_25", "velocity_80",
             "evolved_population", "include_brown_dwarfs", "evolved_fast", "Gaia_PM_sensitivity"]
    labels = ["Source at 1 kpc", "Reference", "Geometric-distance scenario", "Slower relative speeds",
              "Faster relative speeds", "Include evolved remnants", "Remnants + brown dwarfs",
              "Remnants + faster speeds", "Trust Gaia source motion"]
    for i, name in enumerate(names):
        lo, med, hi = summaries[name]["M_sun_q16_q50_q84"]
        axes[1].errorbar(med, i, xerr=[[med-lo], [hi-med]], fmt="o", capsize=5,
                         markersize=7, elinewidth=1.7)
    axes[1].set_yticks(range(len(names)), labels, fontsize=17)
    axes[1].invert_yaxis()
    axes[1].set_xscale("log")
    axes[1].set_xlabel(r"Lens mass ($M_\odot$); 16–84% interval")
    axes[1].set_title("Sensitivity to assumptions", fontsize=20)
    fig.tight_layout(rect=(0, .10, 1, 1), w_pad=3)
    fig.text(.5, .025,
             r"Population estimates conditioned on $t_E\approx30$ d; no measured $\theta_E$ or adopted microlensing parallax.",
             ha="center", fontsize=17)
    for suffix in ("png", "pdf"):
        fig.savefig(out/f"mass_prior_sensitivity.{suffix}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"model"/"mass_estimate")
    parser.add_argument("--grid-scale", type=int, default=1, help="increase for convergence checks")
    parser.add_argument("--plots-only", action="store_true", help="regenerate figures from saved probability tables without recalculation")
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if args.plots_only:
        record = json.loads((out/"mass_results.json").read_text())
        table = np.genfromtxt(out/"mass_distributions.csv", delimiter=",", names=True,
                              deletechars="")
        curves = {name: table[name] for name in record["cases"]}
        save_mass_plots(out, table["mass_Msun"], np.log10(table["bin_upper"]/table["bin_lower"]),
                        curves, table["reference_event_prior_probability"], record["cases"])
        print(f"Regenerated mass figure from saved probabilities in {out}")
        return
    fit = json.loads((ROOT/"model"/"fit_results.json").read_text())["fit"]
    edges = np.unique(np.r_[np.geomspace(.01, 15, 641*args.grid_scale),
                            np.geomspace(15, 100, 101*args.grid_scale), .08, .5, 1., 1.4, 7.])
    mass = np.sqrt(edges[:-1]*edges[1:])
    cases = {"reference": {"source": "photogeometric", "sigma_kms": 40.},
             "velocity_25": {"source": "photogeometric", "sigma_kms": 25.},
             "velocity_60": {"source": "photogeometric", "sigma_kms": 60.},
             "velocity_80": {"source": "photogeometric", "sigma_kms": 80.},
             "geometric_distance": {"source": "geometric", "sigma_kms": 40.},
             **{f"Ds_{ds:g}": {"source": ds, "sigma_kms": 40.} for ds in (1., 3.428, 5.607, 8.)},
             "evolved_population": {"source": "photogeometric", "sigma_kms": 40., "population": "evolved_Kroupa"},
             "evolved_fast": {"source": "photogeometric", "sigma_kms": 80., "population": "evolved_Kroupa"},
             "include_brown_dwarfs": {"source": "photogeometric", "sigma_kms": 40., "population": "substellar_evolved"},
             "Gaia_PM_sensitivity": {"source": "photogeometric", "sigma_kms": 40.,
                                      "population": "evolved_Kroupa", "gaia_motion": True}}
    summaries, curves = {}, {}
    for name, case in cases.items():
        summary, posterior, prior = calculate(case, edges, fit["tE_days"], fit["t0_HJD_TDB"],
                                              n_distance=180*args.grid_scale, n_source=31*args.grid_scale)
        summaries[name] = summary
        curves[name] = posterior
        print(name, "M16/50/84 =", np.round(summary["M_sun_q16_q50_q84"], 3),
              "DL16/50/84 =", np.round(summary["DL_kpc_q16_q50_q84"], 3), flush=True)
        if name == "reference":
            reference_prior = prior
    record = {"method": "event-rate-weighted quadrature with analytic Rayleigh/Rice speed marginalization",
              "tE_likelihood": {"mean_days": fit["tE_days"], "sigma_days": 2., "form": "Gaussian approximation"},
              "mass_grid_range_Msun": [float(edges[0]), float(edges[-1])],
              "source_distance_approximation": "lognormal matched approximately to catalog median and 16–84% width; truncated at 0.3–15 kpc",
              "galactic_l_b_deg": [float(np.rad2deg(LON)), float(np.rad2deg(LAT))],
              "density": {"R0_kpc": R0, "z_sun_kpc": Z0, "thin_L_H_kpc": [2.6, .3],
                          "thick_L_H_kpc": [3.6, .9], "local_thick_thin_number_ratio": .12},
              "cases": summaries}
    (out/"mass_results.json").write_text(json.dumps(record, indent=2)+"\n")
    with (out/"mass_distributions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mass_Msun", "bin_lower", "bin_upper", "reference_event_prior_probability", *curves])
        writer.writerows(zip(mass, edges[:-1], edges[1:], reference_prior, *curves.values()))
    save_mass_plots(out, mass, np.diff(np.log10(edges)), curves, reference_prior, summaries)


if __name__ == "__main__":
    main()
