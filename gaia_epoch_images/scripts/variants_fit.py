#!/usr/bin/env python3
"""the linear relative-motion fit, re-implemented, applied to the baseline
per-window table and to each robustness variant (flux ratio, LSF from the same CCD row, half of the calibrators).
Usage: python variants_fit.py <windows.csv> [...]"""
import sys, csv
import numpy as np
T0, FLOOR, SMIN = 2017.5, 1.5, 40.0

def transits(fn, variant=None, q=None):
    by = {}
    for r in csv.DictReader(open(fn)):
        if variant is not None and r.get('variant') != variant: continue
        if q is not None and abs(float(r['q']) - q) > 1e-6: continue
        by.setdefault(r['transit_id'], []).append(r)
    out = []
    for tid, rr in by.items():
        try:
            year, psi = float(rr[0]['year']), float(rr[0]['psi'])
        except ValueError:
            continue
        if not (np.isfinite(year) and np.isfinite(psi)) or year <= 2014.75: continue
        s = np.array([float(r['s_q']) * float(r['dw']) for r in rr])
        med = np.median(s); mad = 1.4826 * np.median(np.abs(s - med)); g = np.abs(s - med) <= max(3 * mad, 3.0)
        if g.sum() < 2: continue
        out.append((year, psi, s[g].mean(), s[g].std(ddof=1) / np.sqrt(g.sum())))
    return np.array(out)

def fit(T):
    t, psi, s, sem = T.T; ps = np.radians(psi); m = np.abs(s) > SMIN; e = np.hypot(sem, FLOOR)[m]
    A = np.column_stack([np.sin(ps), np.cos(ps), (t - T0) * np.sin(ps), (t - T0) * np.cos(ps)])[m]
    cov = np.linalg.inv((A / e[:, None]).T @ (A / e[:, None])); p = cov @ (A / e[:, None]).T @ (s[m] / e)
    chi2 = np.sum(((s[m] - A @ p) / e) ** 2)
    P = np.random.default_rng(5).multivariate_normal(p, cov * max(chi2 / (m.sum() - 4), 1.0), 100000)
    mu = np.hypot(P[:, 2], P[:, 3]); pa = np.degrees(np.arctan2(P[:, 2], P[:, 3])) % 360
    tca = T0 - (P[:, 0] * P[:, 2] + P[:, 1] * P[:, 3]) / mu ** 2
    b = (P[:, 0] * P[:, 3] - P[:, 1] * P[:, 2]) / mu
    q = lambda a: tuple(np.percentile(a, [16, 50, 84]))
    return m.sum(), chi2, q(mu), q(pa), q(tca), q(b)

for fn in sys.argv[1:]:
    with open(fn) as fh: cols = fh.readline().strip().split(',')
    if 'variant' in cols:
        keys = sorted({(r['variant'], float(r['q'])) for r in csv.DictReader(open(fn))})
    else:
        keys = [(None, None)]
    for variant, q in keys:
        T = transits(fn, variant, q)
        n, chi2, mu, pa, tca, b = fit(T)
        f = lambda a, d=2: f"{a[1]:.{d}f} (-{a[1]-a[0]:.{d}f} +{a[2]-a[1]:.{d}f})"
        print(f"{fn.split('/')[-1]:26s} {str(variant):5s} q={q}  n={n} chi2={chi2:.1f}  mu={f(mu)} mas/yr  PA={f(pa,1)}  t_ca={f(tca)}  b={f(b,1)} mas")
