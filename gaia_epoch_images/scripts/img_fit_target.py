#!/usr/bin/env python3
"""Per-transit empirical LSF from calibrator stars (same FoV scan), then single/double-LSF fits of the target windows.
Usage: python img_fit_target.py <out_prefix> [same_row(0/1)] [qfix]"""
import sys, csv, json, numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from img_load_all import load_all, good_window, BASE
from lsf_tools import build_lsf, lsf_stats, fit_window_2pass, fit_double_free, LSF
from parse_astrom import load as load_astrom
out = sys.argv[1]; same_row = int(sys.argv[2]) if len(sys.argv) > 2 else 0
QFIX = float(sys.argv[3]) if len(sys.argv) > 3 else 0.50
tgt, cal, allc = load_all()
ast = {d['transit_id']: d for d in load_astrom(BASE + '/target/EPOCH_ASTROMETRY.csv')}
PIX = 58.933
res_rows = []; lsf_rows = []
for t in tgt:
    tid = t['transit_id']; a = ast.get(tid)
    year = a['year'] if a else np.nan
    psi = t['psi'][4] if len(t['psi']) > 4 and np.isfinite(t['psi'][4]) else np.nan
    cs = [c for c in cal[tid] if (not same_row or c['row'] == t['row'])]
    wins = [c['wins'][k - 1] for c in cs for k in range(2, 10) if good_window(c, k)]
    if len(wins) < 25:
        print(f"{year:.4f} tid {tid}: only {len(wins)} calibrator windows, skipped"); continue
    lsf, fits, (X, Y, W) = build_lsf(wins, n_iter=5)
    st = lsf_stats(lsf)
    chi_cal = np.array([f['chi2'] for f in fits]) / 15.0
    lsf_rows.append(dict(transit_id=tid, year=year, fov=t['fov'], row=t['row'], psi=psi, n_cal_win=len(wins), fwhm_pix=st['fwhm'],
                         fwhm_mas=st['fwhm'] * PIX, sigma4=st['sigma4'], cal_chi2red_med=float(np.median(chi_cal))))
    # target windows
    nwin = 18 if t['g_class'] == 2 else 12
    for k in range(2, 10):
        S = t['wins'][k - 1] if t['wins'] else None
        if S is None or len(S) != nwin or not np.all(np.isfinite(S)): continue
        if k < len(t['ccd_acq']) and t['ccd_acq'][k] != 64: continue
        r1 = fit_window_2pass(S, lsf)
        rq = fit_double_free(S, lsf, q_fixed=QFIX)
        rf = fit_double_free(S, lsf, q_fixed=None)
        w0 = t['w0'][k]; dw = t['dw'][k]
        res_rows.append(dict(transit_id=tid, year=year, psi=psi, fov=t['fov'], row=t['row'], af=k, n=len(S),
                             chi2_1=r1['chi2'], c_1=r1['c'], F_1=r1['F'], b_1=r1['b'],
                             chi2_q=rq['chi2'], s_q=rq['s'], c_q=rq['c'], F_q=rq['F'], b_q=rq['b'],
                             chi2_f=rf['chi2'], s_f=rf['s'], q_f=rf['q'], c_f=rf['c'], F_f=rf['F'], b_f=rf['b'],
                             w0=w0, dw=dw, cen_astro=a['w'][k] if a else np.nan, lsf_fwhm=st['fwhm'],
                             cal_chi2red=float(np.median(chi_cal))))
    rr = [r for r in res_rows if r['transit_id'] == tid]
    if rr:
        sq = np.array([r['s_q'] for r in rr]); sf = np.array([r['s_f'] for r in rr]); qf = np.array([r['q_f'] for r in rr])
        c1 = np.array([r['chi2_1'] for r in rr]); cq = np.array([r['chi2_q'] for r in rr]); cf = np.array([r['chi2_f'] for r in rr])
        print(f"{year:.4f} psi {psi:7.2f} fov{t['fov']} row{t['row']} ncal {len(wins):3d} FWHM {st['fwhm']*PIX:5.1f} mas calchi2 {np.median(chi_cal):6.1f} | "
              f"chi2/dof single {np.median(c1)/15:7.1f} dbl(q={QFIX}) {np.median(cq)/14:6.1f} dbl(free) {np.median(cf)/13:6.1f} | "
              f"s(q fix) {np.median(sq)*PIX:7.1f} +- {np.std(sq)*PIX/np.sqrt(len(sq)):4.1f} mas | s(free) {np.median(sf)*PIX:7.1f} q {np.median(qf):.2f} [{qf.min():.2f}-{qf.max():.2f}]", flush=True)
with open(out + '_windows.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(res_rows[0].keys())); w.writeheader(); w.writerows(res_rows)
with open(out + '_lsf.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(lsf_rows[0].keys())); w.writeheader(); w.writerows(lsf_rows)
