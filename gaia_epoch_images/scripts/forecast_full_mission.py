#!/usr/bin/env python3
"""What would the full 10.5 years of Gaia epoch images (Gaia DR5) add to the prediction of a conjunction?

A Fisher forecast, not a measurement.  It supports the last sentences of the paragraph on predictions in
Section 4.2 of the paper.

Inputs:
  ../downloads/gost/gost_full_mission.csv   transits of the position of J1932 predicted by the Gaia Observation
                                            Forecast Tool for 2014-07-26 to 2025-01-15
  ../out/transit_separations.csv            the measured separations of the two stars (DR4 data, 2014-2019)
  ../../model/fit_results.json              the crossing time of the lightcurve fit (for the Einstein radius)

Model, as in the paper: s = [dE + muE (t - 2017.5)] sin(psi) + [dN + muN (t - 2017.5)] cos(psi), fitted to the
transits with |s| > 40 mas.  Error of a transit: its standard error with a 1.5 mas floor in quadrature; for a
predicted transit the standard error follows the relation seen in the DR4 data, 0.4 mas (130 mas / |s|)^1.5.
The forecast therefore describes the same method applied to more data.  It is statistical only: it leaves out the
dependence on how the line-spread function is built, which dominates the uncertainty of the date in the paper,
and any gain from the calibrated line-spread function that DR5 will provide.

Cases: J1932 itself, and the same pair (same motion, sky position and scans) with the conjunction moved to
2031, 2034 and 2040; each for the DR4 time span and for the full mission.  Further cases, for information: scan
directions spread evenly, a lower error floor, pairs measured to smaller separations, one later image at high
angular resolution, and the relative parallax of the two stars.

Output: a report on the screen and ../out/forecast_full_mission.csv.
Usage: python forecast_full_mission.py
"""
import csv
import json
import math
from pathlib import Path

import numpy as np
from astropy.time import Time

HERE = Path(__file__).resolve().parent
GAIA = HERE.parent
T0, S_MIN, FLOOR = 2017.5, 40.0, 1.5
DR4_END = Time("2020-01-20").jyear          # end of the 66 months of data in Gaia DR4
ALL = 2026.0                                # later than the last transit of the mission
U0_OVER_THETA = None                        # filled below from the lightcurve fit


def design(t, psi):
    return np.column_stack([np.sin(psi), np.cos(psi), (t - T0) * np.sin(psi), (t - T0) * np.cos(psi)])


def standard_error(s):
    return 0.4 * (130.0 / np.abs(s)) ** 1.5


def summary(par, cov, theta_e, u0, seed=5, n=400000):
    d = np.random.default_rng(seed).multivariate_normal(par, cov, n)
    dE, dN, mE, mN = d.T
    mu = np.hypot(mE, mN)
    t_ca = T0 - (dE * mE + dN * mN) / mu ** 2
    b = (dE * mN - dN * mE) / mu
    dpa = (np.degrees(np.arctan2(mE, mN)) - math.degrees(math.atan2(par[2], par[3])) + 180) % 360 - 180
    half = lambda x: 0.5 * (np.percentile(x, 84) - np.percentile(x, 16))
    return dict(sigma_mu=half(mu), sigma_pa=half(dpa), sigma_date=half(t_ca), sigma_miss=half(b),
                p_theta=float(np.mean(np.abs(b) < theta_e)), p_close=float(np.mean(np.abs(b) < u0 * theta_e)),
                date=float(np.median(t_ca)))


def forecast(par, t, psi, t_max, theta_e, u0, floor=FLOOR, s_min=S_MIN, parallax_factor=None, image=None):
    """Covariance of the motion from the transits before t_max with |s| > s_min.  With parallax_factor the
    relative parallax is a fifth parameter; image = (year, sigma) adds one two-dimensional offset."""
    a = design(t, psi)
    s = a @ par
    use = (np.abs(s) > s_min) & (t <= t_max)
    err = np.hypot(standard_error(s[use]), floor)
    columns = [a[use]] + ([parallax_factor[use][:, None]] if parallax_factor is not None else [])
    w = np.column_stack(columns) / err[:, None]
    info = w.T @ w
    if image is not None:
        year, sigma = image
        extra = np.zeros((2, info.shape[0]))
        extra[0, 0], extra[0, 2], extra[1, 1], extra[1, 3] = 1, year - T0, 1, year - T0
        info = info + (extra / sigma).T @ (extra / sigma)
    cov = np.linalg.inv(info)
    out = summary(par, cov[:4, :4], theta_e, u0)
    out.update(n=int(use.sum()), last=float(t[use].max()))
    if parallax_factor is not None:
        out["sigma_parallax"] = math.sqrt(cov[4, 4])
    return out


def line(label, o):
    extra = f", relative parallax +-{o['sigma_parallax']:.2f} mas" if "sigma_parallax" in o else ""
    print(f"  {label:56s} {o['n']:3d} transits to {o['last']:.1f}: motion +-{o['sigma_mu']:.2f} mas/yr and +-{o['sigma_pa']:.1f} deg, "
          f"date +-{o['sigma_date']:.2f} yr, closest approach +-{o['sigma_miss']:.1f} mas, within theta_E {100 * o['p_theta']:.0f}%{extra}")


def main():
    # ---- the measured fit
    rows = [r for r in csv.DictReader(open(GAIA / "out/transit_separations.csv")) if r["in_fit"] == "1"]
    t_obs = np.array([float(r["year"]) for r in rows])
    psi_obs = np.radians([float(r["psi_deg"]) for r in rows])
    s_obs = np.array([float(r["s_mas"]) for r in rows])
    e_obs = np.hypot(np.array([float(r["sem_mas"]) for r in rows]), FLOOR)
    w = design(t_obs, psi_obs) / e_obs[:, None]
    cov_obs = np.linalg.inv(w.T @ w)
    best = cov_obs @ w.T @ (s_obs / e_obs)
    mu_vec = best[2:]
    mu = float(np.hypot(*mu_vec))
    fit = json.loads((GAIA.parent / "model/fit_results.json").read_text())["fit"]
    theta_e, u0 = mu * fit["tE_days"] / 365.25, abs(fit["u0"])
    measured = summary(best, cov_obs, theta_e, u0)
    print(f"Einstein radius {theta_e:.2f} mas.  J1932 as measured in the DR4 data ({len(rows)} transits):")
    print(f"  date {measured['date']:.2f} +-{measured['sigma_date']:.2f} yr, closest approach +-{measured['sigma_miss']:.1f} mas, "
          f"within theta_E {100 * measured['p_theta']:.0f}%")

    # ---- predicted transits of the whole mission
    g = [r for r in csv.reader(open(GAIA / "downloads/gost/gost_full_mission.csv")) if len(r) > 5]
    head = [h.strip() for h in g[0]]
    t = Time([r[head.index("ObservationTimeAtGaia[UTC]")].strip() for r in g[1:]]).jyear
    psi = np.array([float(r[head.index("scanAngle[rad]")]) for r in g[1:]])
    f_al = np.array([float(r[head.index("parallaxFactorAlongScan")]) for r in g[1:]])
    s_pred = design(t, psi) @ best
    late = t > DR4_END
    print(f"\nPredicted transits: {len(t)} from {t.min():.2f} to {t.max():.2f}; {int((~late).sum())} within the DR4 time span, "
          f"{int(late.sum())} after it, of which {int((late & (np.abs(s_pred) > S_MIN)).sum())} with |s| > {S_MIN:.0f} mas for J1932")

    unit = mu_vec / mu

    def moved(year):                          # the same motion with a head-on conjunction in `year`
        offset = unit * mu * (T0 - year)
        return np.array([offset[0], offset[1], mu_vec[0], mu_vec[1]])

    table = []

    def run(case, conjunction, par, span, t_max, label, scans=psi, **kw):
        o = forecast(par, t, scans, t_max, theta_e, u0, **kw)
        line(label, o)
        table.append(dict(case=case, conjunction=f"{conjunction:.1f}", span=span, n_transits=o["n"], last_transit=f"{o['last']:.2f}",
                          sigma_motion_mas_yr=f"{o['sigma_mu']:.3f}", sigma_direction_deg=f"{o['sigma_pa']:.2f}",
                          sigma_date_yr=f"{o['sigma_date']:.3f}", sigma_closest_approach_mas=f"{o['sigma_miss']:.2f}",
                          p_within_theta_E=f"{o['p_theta']:.3f}", sigma_relative_parallax_mas=f"{o.get('sigma_parallax', float('nan')):.2f}"))
        return o

    print("\nThe method of the paper applied to the DR4 time span and to the full mission:")
    cases = [(measured["date"], best)] + [(year, moved(year)) for year in (2031.0, 2034.0, 2040.0)]
    for year, par in cases:
        name = "J1932" if par is best else "same pair"
        run("main", year, par, "DR4", DR4_END, f"{name}, conjunction {year:.1f}, DR4 time span")
        run("main", year, par, "full mission", ALL, f"{name}, conjunction {year:.1f}, full mission")

    print("\nFor information (not quoted in the paper):")
    even = np.random.default_rng(1932).uniform(0, 2 * np.pi, len(t))
    for year, par in cases[:2]:
        run("even scan directions", year, par, "DR4", DR4_END, f"scan directions spread evenly, conjunction {year:.1f}, DR4", scans=even)
        run("even scan directions", year, par, "full mission", ALL, f"scan directions spread evenly, conjunction {year:.1f}, full mission", scans=even)
    for year, par in cases[:2]:
        run("error floor 0.5 mas", year, par, "full mission", ALL, f"error floor 0.5 mas, conjunction {year:.1f}, full mission", floor=0.5)
    run("pairs measured to 25 mas", cases[0][0], best, "full mission", ALL, "J1932 measured down to 25 mas, full mission", s_min=25.0)
    for span, t_max in (("DR4", DR4_END), ("full mission", ALL)):
        run("one image in 2028, 1 mas", 2031.0, cases[1][1], span, t_max, f"conjunction 2031.0, {span} and one image in 2028 (1 mas)",
            parallax_factor=f_al, image=(2028.0, 1.0))
    for year, par in cases[:2]:
        for span, t_max in (("DR4", DR4_END), ("full mission", ALL)):
            run("relative parallax", year, par, span, t_max, f"with the relative parallax, conjunction {year:.1f}, {span}", parallax_factor=f_al)

    out = GAIA / "out/forecast_full_mission.csv"
    with open(out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0].keys()))
        writer.writeheader()
        writer.writerows(table)
    print(f"\nwrote {out.relative_to(GAIA.parent)}")


if __name__ == "__main__":
    main()
