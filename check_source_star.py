#!/usr/bin/env python3
"""Could the fainter of the two stars be the one that was magnified?  (Section 4.2 of the paper.)

The Gaia epoch images show two stars at the position of J1932: A with 67% of the light and B with 33%.
The lightcurve fit gives the magnified star 64% of the pre-event light in the ATLAS bands, which points
to A.  This script measures how much worse the fit becomes if the magnified star supplies only the share
of B.  For a point lens the share of the magnified star in the baseline light is tied to the impact
parameter u0 (a fainter source needs a higher magnification to make the same observed brightening), so
the script fixes u0 on a grid, refits t0, tE and all source and blend fluxes as check_blending.py does
for its own u0 profile, and records the share of the magnified star in the ATLAS o and c bands together
with the increase of chi-square over the best fit.  The increase at the share of B is interpolated.

Output: model/source_star_test.json.   Usage: python check_source_star.py
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import check_blending as cb
import fit_microlensing as fm

ROOT = Path(__file__).resolve().parent
Q_GAIA = 0.49                       # flux ratio B/A measured in the Gaia epoch images (Section 3.3)
SHARE_B = Q_GAIA / (1 + Q_GAIA)     # share of star B in the combined light
U0_GRID = [round(0.040 + 0.002 * n, 3) for n in range(31)]      # 0.040 ... 0.100


def profile(problem, start, reference, history, weights):
    rows = []
    for impact in U0_GRID:
        ln_u0 = math.log(impact)

        def residual(q):
            return problem.residual([q[0], ln_u0, q[1]])

        fits = [least_squares(residual, [start[0], seed], bounds=([-15, 0], [15, math.log(1000)]),
                              max_nfev=400, ftol=1e-10, xtol=1e-10, gtol=1e-8)
                for seed in (start[2], math.log(40), math.log(60))]
        best = min((r for r in fits if r.success), key=lambda r: r.cost)
        p = [best.x[0], ln_u0, best.x[1]]
        source, _ = problem.flux_fit(problem.magnification(p))
        dataset = {d.name: {"source_flux": source[i]} for i, d in enumerate(problem.data)}
        phot = cb.atlas_photometry(dataset, history, weights)
        share = 0.5 * (phot["o_source_fraction"] + phot["c_source_fraction"])
        rows.append({"u0": impact, "tE_days": math.exp(p[2]), "t0_HJD_TDB": fm.REFERENCE_HJD + p[0],
                     "chi2": 2 * best.cost, "delta_chi2": 2 * best.cost - reference["chi2"],
                     "o_source_fraction": phot["o_source_fraction"], "c_source_fraction": phot["c_source_fraction"],
                     "mean_source_fraction": share})
        print(f"u0 {impact:.3f}  tE {math.exp(p[2]):6.2f} d  share of the magnified star {share:.3f}  "
              f"delta chi-square {rows[-1]['delta_chi2']:8.2f}", flush=True)
    return rows


def main():
    saved = json.loads((ROOT / "model" / "fit_results.json").read_text())
    problem, solution, reference, historical, _ = cb.reference_fit(saved)
    weights, _ = cb.flux_weights(problem, solution.x)
    history = {key: value["median_mJy"] for key, value in historical.items()}
    atlas_weights = {key: weights[key] * history[key] ** 2 for names in cb.ATLAS_SERIES.values() for key in names}
    best = cb.atlas_photometry(reference["datasets"], history, atlas_weights)
    best_share = 0.5 * (best["o_source_fraction"] + best["c_source_fraction"])
    rows = profile(problem, solution.x, reference, history, atlas_weights)

    share = np.array([r["mean_source_fraction"] for r in rows])
    if not np.all(np.diff(share) > 0):
        raise RuntimeError("the share of the magnified star does not grow steadily with u0")
    if not share[0] < SHARE_B < share[-1]:
        raise RuntimeError("the grid of u0 does not reach the share of star B")
    at_b = {key: float(np.interp(SHARE_B, share, [r[key] for r in rows]))
            for key in ("u0", "tE_days", "delta_chi2")}
    at_b["peak_magnification"] = (at_b["u0"] ** 2 + 2) / (at_b["u0"] * math.sqrt(at_b["u0"] ** 2 + 4))
    result = {
        "question": "How much worse is the fit if the magnified star supplies only the share of star B?",
        "method": "u0 fixed on a grid; t0, tE and all nonnegative source and blend fluxes refitted; share of the "
                  "magnified star = mean of the ATLAS o and c source fractions defined as in check_blending.py; "
                  "delta chi-square interpolated linearly at the share of B.",
        "flux_ratio_B_over_A_in_Gaia_images": Q_GAIA,
        "share_of_B": SHARE_B,
        "best_fit": {"u0": reference["u0"], "tE_days": reference["tE_days"], "chi2": reference["chi2"],
                     "mean_source_fraction": best_share},
        "fit_with_the_share_of_B": at_b,
        "rows": rows,
    }
    (ROOT / "model" / "source_star_test.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"\nbest fit: the magnified star supplies {100 * best_share:.1f}% of the ATLAS light")
    print(f"a magnified star with the share of B ({100 * SHARE_B:.1f}%) needs u0 = {at_b['u0']:.4f}, "
          f"tE = {at_b['tE_days']:.1f} d, peak magnification {at_b['peak_magnification']:.1f}; "
          f"chi-square is larger by {at_b['delta_chi2']:.0f}")


if __name__ == "__main__":
    main()
