#!/usr/bin/env python3
"""Two-LSF fits of the target windows with the LSF built from the same CCD strips as the window.

The adopted fit (img_fit_target.py) pools the windows of all strips AF2-AF9 of the reference stars into one
LSF per transit.  If the LSF changes along the focal plane, a pooled LSF could bias the fitted separation
differently in different strips.  Here the LSF of each group of strips is built only from reference-star
windows of that group, and the target windows of the group are fitted with it (q fixed at 0.5, starting from
the adopted solution and searching within 0.6 sample of it, as in img_fit_variants.py).

Usage: python img_fit_strips.py <baseline_windows.csv> <out.csv> <mode>
  mode 'halves': groups AF2-5 and AF6-9;  mode 'pairs': AF2-3, AF4-5, AF6-7, AF8-9
"""
import sys, csv, numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from img_load_all import load_all, good_window
from lsf_tools import build_lsf, fit_window_2pass, fit_double_window
from scipy.optimize import minimize_scalar

GROUPS = {'halves': [(2, 3, 4, 5), (6, 7, 8, 9)], 'pairs': [(2, 3), (4, 5), (6, 7), (8, 9)]}
MIN_WINDOWS = {'halves': 25, 'pairs': 16}      # fewest reference windows from which an LSF is built
Q = 0.5

basefn, outfn, mode = sys.argv[1:4]
tgt, cal, allc = load_all()
base = {}
for r in csv.DictReader(open(basefn)): base[(r['transit_id'], int(r['af']))] = r


def fit_s(S, lsf, q, s0, c0):
    def obj(s):
        return fit_double_window(S, lsf, s, q, c0=c0 - (s - s0) * q / (1 + q))['chi2']
    res = minimize_scalar(obj, bounds=(s0 - 0.6, s0 + 0.6), method='bounded', options={'xatol': 1e-4})
    r = fit_double_window(S, lsf, res.x, q, c0=c0 - (res.x - s0) * q / (1 + q)); r['s'] = float(res.x)
    return r


rows = []; skipped = 0; failed = 0
for t in tgt:
    tid = str(t['transit_id'])
    cs = cal[t['transit_id']]
    for group in GROUPS[mode]:
        wanted = [k for k in group if (tid, k) in base]
        if not wanted: continue
        items = [(c, k) for c in cs for k in group if good_window(c, k)]
        if len(items) < MIN_WINDOWS[mode]:
            skipped += len(wanted); continue
        try:
            lsf = build_lsf([c['wins'][k - 1] for c, k in items], n_iter=5)[0]
        except ValueError:                 # the iteration can fail when few windows are available
            skipped += len(wanted); failed += 1; continue
        for k in wanted:
            b = base[(tid, k)]
            S = t['wins'][k - 1]
            r = fit_s(S, lsf, Q, float(b['s_q']), float(b['c_q']))
            r1 = fit_window_2pass(S, lsf)
            rows.append(dict(transit_id=tid, year=b['year'], psi=b['psi'], fov=b['fov'], row=b['row'], af=k,
                             variant=mode, q=Q, n_ref=len(items), s_q=r['s'], c_q=r['c'], F_q=r['F'], b_q=r['b'],
                             chi2_q=r['chi2'], chi2_1=r1['chi2'], c_1=r1['c'], F_1=r1['F'], w0=b['w0'], dw=b['dw'],
                             cen_astro=b['cen_astro']))
    print(tid, flush=True)
with open(outfn, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f'DONE: {len(rows)} windows fitted, {skipped} skipped for lack of reference windows ({failed} LSF builds failed)')
