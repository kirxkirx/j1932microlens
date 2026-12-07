#!/usr/bin/env python3
"""Check annual-parallax branches and reduction choices against the saved PSPL fit."""
import argparse
import json
from pathlib import Path

import numpy as np

from fit_microlensing import Dataset, Problem, REFERENCE_HJD, ROOT, load_data, robust_prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT/"model")
    args = parser.parse_args()
    record = json.loads((args.model_dir/"fit_results.json").read_text())
    r = record["fit"]
    start = [r["t0_HJD_TDB"]-REFERENCE_HJD, np.log(r["u0"]), np.log(r["tE_days"])]
    table = np.genfromtxt(args.model_dir/"fitted_photometry.csv", delimiter=",", names=True,
                          dtype=None, encoding="utf-8")
    data = []
    for name in np.unique(table["dataset"]):
        rows = table[table["dataset"] == name]
        data.append(Dataset(name, r["datasets"][name]["band"], rows["mjd_utc"], rows["hjd_tdb"],
                            rows["flux"], rows["quoted_error"], rows["adopted_error"], rows["input_line"]))
    output = {"parallax_subsets": {}, "reduction_choices": {}}
    subsets = {"all": data,
               "ASAS_only": [d for d in data if d.band.startswith("ASAS")],
               "ATLAS_only": [d for d in data if d.band.startswith("ATLAS")],
               "without_NMW": [d for d in data if d.band != "NMW"],
               "without_ATLAS_04a": [d for d in data if not d.name.endswith("04a")]}
    for name, subset in subsets.items():
        pspl = Problem(subset)
        fit = pspl.fit(start)
        baseline = pspl.summarize(fit)
        output["parallax_subsets"][name] = {"PSPL": baseline}
        for sign in (1, -1):
            par = Problem(subset, kind="parallax", u0_sign=sign)
            sol = par.fit(fit.x)
            summary = par.summarize(sol)
            summary["delta_chi2"] = baseline["chi2"]-summary["chi2"]
            summary["delta_BIC_naive"] = -summary["delta_chi2"]+2*np.log(summary["n"])
            output["parallax_subsets"][name][str(sign)] = summary
            print(name, sign, {k:summary[k] for k in ["delta_chi2", "pi_E_N", "pi_E_E", "tE_days"]}, flush=True)

    for name, first, floor in [("ATLAS_floor_0", 61000., 0.), ("ATLAS_floor_3percent", 61000., .03),
                                ("ATLAS_start_60900", 60900., .01)]:
        raw, _, _ = load_data(ROOT/"lightcurves", first, floor)
        cleaned, scales, clipped, p = robust_prepare(raw)
        problem = Problem(cleaned)
        summary = problem.summarize(problem.fit(p))
        summary.update(error_scales=scales, clipped_count=len(clipped), atlas_start=first, atlas_floor=floor)
        output["reduction_choices"][name] = summary
        print(name, {k:summary[k] for k in ["t0_HJD_TDB", "u0", "tE_days", "reduced_chi2"]}, flush=True)

    (args.model_dir/"sensitivity_checks.json").write_text(json.dumps(output, indent=2)+"\n")


if __name__ == "__main__":
    main()
