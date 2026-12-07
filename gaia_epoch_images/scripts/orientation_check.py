#!/usr/bin/env python3
"""sky orientation of the Gaia along-scan coordinate.
(1) Fit the published DR4 along-scan centroids of J1932 (all transits used by AGIS) with the standard
    model w = dRA* sin(psi) + dDec cos(psi) + (pmRA sin(psi) + pmDec cos(psi)) (t - 2017.5) + plx * pf_al
    and compare with the catalogue proper motion (-4.235, -13.093) mas/yr.  Agreement in SIGN shows that w
    increases toward position angle psi.
(2) Compare the window coordinate of our own single-LSF centroid (w0 + c*dw) with the published centroid.
Usage: python orientation_check.py <EPOCH_ASTROMETRY.csv> <imfit_allrow_windows.csv>"""
import sys, csv
import numpy as np
csv.field_size_limit(10**9)

def parr(s):
    s = s.strip()
    if not s: return []
    out = []
    for x in s.strip('()').split(','):
        x = x.strip()
        out.append(float('nan') if x in ('NaN', 'null', '') else (1.0 if x == 'true' else 0.0 if x == 'false' else float(x)))
    return out

T, PSI, W, E, PF, TID = [], [], [], [], [], []
for r in csv.DictReader(open(sys.argv[1])):
    t = np.array(parr(r['obs_time_tcb'])); psi = np.array(parr(r['scan_pos_angle'])); w = np.array(parr(r['centroid_pos_al']))
    e = np.array(parr(r['centroid_pos_error_al'])); used = np.array(parr(r['used_by_agis_al'])) > 0.5
    if not r['parallax_factor_al'].strip(): continue
    pf = float(r['parallax_factor_al'])
    n = min(len(t), len(psi), len(w), len(e), len(used))
    for k in range(1, n):                      # skip the sky mapper (index 0)
        if used[k] and np.isfinite(w[k]) and np.isfinite(e[k]) and np.isfinite(psi[k]):
            T.append(2010.0 + t[k] / 1e9 / 86400.0 / 365.25); PSI.append(np.radians(psi[k])); W.append(w[k]); E.append(e[k]); PF.append(pf)
            TID.append(r['transit_id'])
T, PSI, W, E, PF = map(np.array, (T, PSI, W, E, PF))
print(f"{len(W)} CCD observations used by AGIS, {len(set(TID))} transits, {T.min():.3f}-{T.max():.3f}")
A = np.column_stack([np.sin(PSI), np.cos(PSI), (T - 2017.5) * np.sin(PSI), (T - 2017.5) * np.cos(PSI), PF])
e = np.hypot(E, 2.17)                      # add the catalogue excess noise
p, *_ = np.linalg.lstsq(A / e[:, None], W / e, rcond=None)
res = W - A @ p
print("fit to published centroids: dRA*, dDec = %.2f, %.2f mas; pm = (%.2f, %.2f) mas/yr; plx = %.2f mas; rms %.2f mas"
      % (p[0], p[1], p[2], p[3], p[4], res.std()))
print("catalogue (gaia_source DR4): pm = (-4.235, -13.093) mas/yr; plx = 0.062 mas")

# (2) window coordinate versus published centroid
d = []
for r in csv.DictReader(open(sys.argv[2])):
    try:
        mine = float(r['w0']) + float(r['c_1']) * float(r['dw']); pub = float(r['cen_astro']); s = float(r['s_q']) * float(r['dw'])
    except ValueError:
        continue
    if np.isfinite(mine) and np.isfinite(pub): d.append((mine - pub, s))
d = np.array(d); unres = np.abs(d[:, 1]) < 30
print(f"single-LSF window centroid minus published centroid, {unres.sum()} windows with |s| < 30 mas: "
      f"median {np.median(d[unres, 0]):+.2f} mas, robust scatter {1.4826 * np.median(np.abs(d[unres, 0] - np.median(d[unres, 0]))):.2f} mas")
print(f"correlation of the two coordinates is by construction of w0; range of published centroids: {np.nanmin(W):.1f} to {np.nanmax(W):.1f} mas")
