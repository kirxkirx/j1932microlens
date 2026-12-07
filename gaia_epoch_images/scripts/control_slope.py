#!/usr/bin/env python3
"""rate of change of the separation of the static control pair
(Gaia DR4 389636619892245248) from the same two-LSF fits, and the fitted separation of the J1932 pair at
the epochs quoted in the paper.  Usage: python control_slope.py <control1_windows.csv> <imfit_allrow_windows.csv>"""
import sys, csv
import numpy as np
T0 = 2017.5

def transits(fn, col):
    by = {}
    for r in csv.DictReader(open(fn)): by.setdefault(r['transit_id'], []).append(r)
    out = []
    for rr in by.values():
        try: year, psi = float(rr[0]['year']), float(rr[0]['psi'])
        except ValueError: continue
        if not (np.isfinite(year) and np.isfinite(psi)) or year <= 2014.75: continue
        s = np.array([float(r[col]) * float(r['dw']) for r in rr]); med = np.median(s)
        g = np.abs(s - med) <= max(3 * 1.4826 * np.median(np.abs(s - med)), 3.0)
        if g.sum() > 1: out.append((year, psi, s[g].mean(), s[g].std(ddof=1) / np.sqrt(g.sum())))
    return np.array(out).T

def fit(t, psi, s, sem, smin):
    ps = np.radians(psi); m = np.abs(s) > smin; e = np.hypot(sem, 1.5)[m]
    A = np.column_stack([np.sin(ps), np.cos(ps), (t - T0) * np.sin(ps), (t - T0) * np.cos(ps)])[m]
    cov = np.linalg.inv((A / e[:, None]).T @ (A / e[:, None])); p = cov @ (A / e[:, None]).T @ (s[m] / e)
    return p, cov, m

t, psi, s, sem = transits(sys.argv[1], 's_f')
p, cov, m = fit(t, psi, s, sem, 70.0)
P = np.random.default_rng(1).multivariate_normal(p, cov, 100000)
rho0 = np.hypot(P[:, 0], P[:, 1]); drho = (P[:, 0] * P[:, 2] + P[:, 1] * P[:, 3]) / rho0
print(f"control pair: {m.sum()} transits, {t[m].min():.2f}-{t[m].max():.2f}; separation {np.median(rho0):.1f} mas at PA "
      f"{np.degrees(np.arctan2(p[0], p[1])) % 360:.1f} deg; d(rho)/dt = {np.median(drho):+.2f} +/- {drho.std():.2f} mas/yr; "
      f"relative PM ({p[2]:+.2f} +/- {np.sqrt(cov[2,2]):.2f}, {p[3]:+.2f} +/- {np.sqrt(cov[3,3]):.2f}) mas/yr")
# near-axis only, simple 1D weighted linear fit of the deprojected separation
th = np.arctan2(p[0], p[1]); proj = np.cos(np.radians(psi) - th); near = m & (np.abs(proj) > 0.9)
x = t[near] - T0; y = (s / proj)[near]; e = (np.hypot(sem, 1.5) / np.abs(proj))[near]
A = np.column_stack([np.ones_like(x), x]); c = np.linalg.inv((A / e[:, None]).T @ (A / e[:, None])); q = c @ (A / e[:, None]).T @ (y / e)
print(f"   near-axis transits only ({near.sum()}): slope {q[1]:+.2f} +/- {np.sqrt(c[1,1]):.2f} mas/yr, scatter {np.std(y - A @ q):.2f} mas")

t, psi, s, sem = transits(sys.argv[2], 's_q')
p, cov, m = fit(t, psi, s, sem, 40.0)
for ep in (2015.3042, 2017.5, 2019.7879):
    dE = p[0] + p[2] * (ep - T0); dN = p[1] + p[3] * (ep - T0)
    print(f"J1932 fitted separation at {ep:.2f}: {np.hypot(dE, dN):.1f} mas at PA {np.degrees(np.arctan2(dE, dN)) % 360:.1f} deg")
