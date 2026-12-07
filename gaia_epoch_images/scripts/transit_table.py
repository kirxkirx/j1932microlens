#!/usr/bin/env python3
"""Per-transit separations of the J1932 pair and the residuals of the linear-motion fit.

Reads the per-window fits (two LSFs, q = 0.5), averages the CCD windows of each transit as relmotion.py does
(windows farther than max(3 scaled MAD, 3 mas) from the median are dropped), fits the linear relative motion to
the transits with |s| > 40 mas with a 1.5 mas error floor, and writes one row per transit:

  transit_id, year, psi_deg      Gaia transit, epoch (Julian year), scan position angle
  n_windows, n_used              CCD windows fitted and kept in the mean
  s_mas, sem_mas                 along-scan separation of B from A and its standard error
  in_fit                         1 if the transit is used in the motion fit
  model_mas, residual_mas        fitted model and residual (also for the transits not in the fit)

Usage: python transit_table.py <imfit_windows.csv> <out.csv>
"""
import csv
import sys

import numpy as np

T0, FLOOR, SMIN = 2017.5, 1.5, 40.0
infile, outfile = sys.argv[1:3]

grouped = {}
for r in csv.DictReader(open(infile)):
    grouped.setdefault(r["transit_id"], []).append(r)

table = []
for transit_id, group in grouped.items():
    try:
        year, psi = float(group[0]["year"]), float(group[0]["psi"])
    except ValueError:
        continue
    if not (np.isfinite(year) and np.isfinite(psi)) or year <= 2014.75:
        continue
    s = np.array([float(r["s_q"]) * float(r["dw"]) for r in group])
    median = np.median(s)
    good = np.abs(s - median) <= max(3 * 1.4826 * np.median(np.abs(s - median)), 3.0)
    if good.sum() > 1:
        table.append([transit_id, year, psi, len(s), int(good.sum()), s[good].mean(), s[good].std(ddof=1) / np.sqrt(good.sum())])

year = np.array([row[1] for row in table])
psi = np.radians([row[2] for row in table])
s = np.array([row[5] for row in table])
sem = np.array([row[6] for row in table])
use = np.abs(s) > SMIN
design = np.column_stack([np.sin(psi), np.cos(psi), (year - T0) * np.sin(psi), (year - T0) * np.cos(psi)])
err = np.hypot(sem, FLOOR)
weighted = design[use] / err[use][:, None]
best = np.linalg.inv(weighted.T @ weighted) @ weighted.T @ (s[use] / err[use])
model = design @ best
chi2 = float(np.sum(((s - model)[use] / err[use]) ** 2))

with open(outfile, "w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["transit_id", "year", "psi_deg", "n_windows", "n_used", "s_mas", "sem_mas", "in_fit", "model_mas", "residual_mas"])
    for row, flag, m in sorted(zip(table, use, model), key=lambda item: item[0][1]):
        writer.writerow([row[0], f"{row[1]:.4f}", f"{row[2]:.3f}", row[3], row[4], f"{row[5]:.2f}", f"{row[6]:.2f}", int(flag),
                         f"{m:.2f}", f"{row[5] - m:.2f}"])
print(f"{len(table)} transits written to {outfile}; {int(use.sum())} in the fit, chi-square {chi2:.1f}; "
      f"B-A at {T0}: dE {best[0]:.2f}, dN {best[1]:.2f} mas; motion muE {best[2]:.2f}, muN {best[3]:.2f} mas/yr")
