#!/usr/bin/env python3
"""Generic pipeline: per-transit empirical LSF from calibrator epoch images; single/double-LSF fits of a target.
Usage: python pair_pipeline.py <target_EPOCH_IMAGE.csv> <target_EPOCH_ASTROMETRY.csv> <calibrator_dir> <out_prefix> [qfix]"""
import sys, csv, glob, numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from gimg import load_image
from img_load_all import good_window
from lsf_tools import build_lsf, lsf_stats, fit_window_2pass, fit_double_free
from parse_astrom import load as load_astrom
timg, tast, caldir, out = sys.argv[1:5]; QFIX = float(sys.argv[5]) if len(sys.argv) > 5 else None
tgt = load_image(timg); ast = {d['transit_id']: d for d in load_astrom(tast)}
allc = []
for f in sorted(glob.glob(caldir + '/EPOCH_IMAGE_*.csv')):
    try: allc.extend(load_image(f))
    except Exception as e: print('failed', f, e)
ob = np.array([r['obmt_ns'] for r in allc]) / 1e9; fv = np.array([r['fov'] for r in allc])
print(len(tgt), 'target transits;', len(allc), 'calibrator rows from', len(set(r['source_id'] for r in allc)), 'stars', flush=True)
PIX = 58.933; SG = np.arange(-4.0, 4.01, 0.25)
rows = []
for t in tgt:
    tid = t['transit_id']; a = ast.get(tid)
    year = a['year'] if a else np.nan
    psi = t['psi'][4] if len(t['psi']) > 4 and np.isfinite(t['psi'][4]) else np.nan
    m = (np.abs(ob - t['obmt_ns'] / 1e9) < 30) & (fv == t['fov'])
    cs = [allc[i] for i in np.where(m)[0]]
    wins = [c['wins'][k - 1] for c in cs for k in range(2, 10) if good_window(c, k)]
    if len(wins) < 25 or t['g_class'] < 2: continue
    lsf, fits, _ = build_lsf(wins, n_iter=5); st = lsf_stats(lsf)
    calchi = np.median([f['chi2'] for f in fits]) / 15
    nwin = 18 if t['g_class'] == 2 else 12
    for k in range(2, 10):
        S = t['wins'][k - 1] if t['wins'] else None
        if S is None or len(S) != nwin or not np.all(np.isfinite(S)): continue
        if k < len(t['ccd_acq']) and t['ccd_acq'][k] != 64: continue
        r1 = fit_window_2pass(S, lsf)
        rf = fit_double_free(S, lsf, q_fixed=None, s_grid=SG)
        rq = fit_double_free(S, lsf, q_fixed=QFIX, s_grid=SG) if QFIX else rf
        rows.append(dict(transit_id=tid, year=year, psi=psi, fov=t['fov'], row=t['row'], af=k, chi2_1=r1['chi2'], c_1=r1['c'], F_1=r1['F'], b_1=r1['b'],
                         chi2_q=rq['chi2'], s_q=rq['s'], c_q=rq['c'], F_q=rq['F'], b_q=rq['b'], chi2_f=rf['chi2'], s_f=rf['s'], q_f=rf['q'], c_f=rf['c'], F_f=rf['F'],
                         w0=t['w0'][k], dw=t['dw'][k], cen_astro=a['w'][k] if a else np.nan, lsf_fwhm=st['fwhm'], cal_chi2red=calchi,
                         multipeak=a['multipeak'] if a else '', pf=a['pf_al'] if a else np.nan))
    rr = [r for r in rows if r['transit_id'] == tid]
    if rr:
        sf = np.array([r['s_f'] for r in rr]) * PIX; qf = np.array([r['q_f'] for r in rr]); sq = np.array([r['s_q'] for r in rr]) * PIX
        print(f"{year:.4f} psi {psi:7.2f} fov{t['fov']} ncal {len(wins):3d} FWHM {st['fwhm']*PIX:5.1f} | chi2/dof single {np.median([r['chi2_1'] for r in rr])/15:7.1f} dbl free {np.median([r['chi2_f'] for r in rr])/13:6.1f} | s_free {np.median(sf):7.1f} (sd {np.std(sf):5.1f}) q {np.median(qf):.2f} | s_q {np.median(sq):7.1f} mpk {rr[0]['multipeak']}", flush=True)
with open(out + '_windows.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print('DONE')
