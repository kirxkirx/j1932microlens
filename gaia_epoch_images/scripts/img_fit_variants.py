#!/usr/bin/env python3
"""Robustness variants of the target double-LSF fits, started from the baseline solutions (no grid search):
 mode 'q'   : baseline all-row LSF tables (npz), q fixed at given values
 mode 'row' : LSF rebuilt from same-CCD-row calibrators only, q fixed 0.5
 mode 'half': LSF rebuilt from a random half of the calibrator stars (two complementary halves), q fixed 0.5
Usage: python img_fit_variants.py <mode> <baseline_windows.csv> <lsf_tables.npz> <out.csv> [q values...]"""
import sys, csv, numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from img_load_all import load_all, good_window, BASE
from lsf_tools import build_lsf, fit_window_2pass, fit_double_window, LSF
from scipy.optimize import minimize_scalar
mode, basefn, npzfn, outfn = sys.argv[1:5]
qs = [float(x) for x in sys.argv[5:]] or [0.5]
tgt, cal, allc = load_all()
base = {}
for r in csv.DictReader(open(basefn)): base[(r['transit_id'], int(r['af']))] = r
tabs = np.load(npzfn)
class TabLSF:
    def __init__(self, arr): self.gx, self.tab = arr[0], arr[1]
    def __call__(self, x): return np.interp(np.asarray(x, float), self.gx, self.tab, left=0.0, right=0.0)
def fit_s(S, lsf, q, s0, c0):
    def obj(s):
        return fit_double_window(S, lsf, s, q, c0=c0 - (s - s0) * q / (1 + q))['chi2']
    lo, hi = s0 - 0.6, s0 + 0.6
    res = minimize_scalar(obj, bounds=(lo, hi), method='bounded', options={'xatol': 1e-4})
    r = fit_double_window(S, lsf, res.x, q, c0=c0 - (res.x - s0) * q / (1 + q)); r['s'] = float(res.x)
    return r
rows = []
rng = np.random.default_rng(77)
for t in tgt:
    tid = str(t['transit_id'])
    if tid not in tabs: continue
    lsfs = []
    if mode == 'q':
        lsfs = [('all', TabLSF(tabs[tid]))]
    else:
        cs = cal[t['transit_id']]
        if mode == 'row':
            items = [(c, k) for c in cs for k in range(2, 10) if good_window(c, k) and c['row'] == t['row']]
            if len(items) >= 25: lsfs = [('row', build_lsf([c['wins'][k - 1] for c, k in items], n_iter=5)[0])]
        elif mode == 'half':
            sids = sorted(set(c['source_id'] for c in cs)); rng.shuffle(sids)
            for nm, sel in (('h1', set(sids[:len(sids) // 2])), ('h2', set(sids[len(sids) // 2:]))):
                items = [(c, k) for c in cs for k in range(2, 10) if good_window(c, k) and c['source_id'] in sel]
                if len(items) >= 25: lsfs.append((nm, build_lsf([c['wins'][k - 1] for c, k in items], n_iter=5)[0]))
    for nm, lsf in lsfs:
        for k in range(2, 10):
            b = base.get((tid, k))
            if b is None: continue
            S = t['wins'][k - 1]
            for q in qs:
                r = fit_s(S, lsf, q, float(b['s_q']), float(b['c_q']))
                r1 = fit_window_2pass(S, lsf)
                rows.append(dict(transit_id=tid, year=b['year'], psi=b['psi'], fov=b['fov'], row=b['row'], af=k, variant=nm, q=q, s_q=r['s'], c_q=r['c'], F_q=r['F'], b_q=r['b'],
                                 chi2_q=r['chi2'], chi2_1=r1['chi2'], c_1=r1['c'], F_1=r1['F'], w0=b['w0'], dw=b['dw'], cen_astro=b['cen_astro']))
    print(tid, b['year'] if b else '', flush=True)
with open(outfn, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print('DONE')
