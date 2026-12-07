#!/usr/bin/env python3
"""Per transit: (1) all-row LSF (as in img_fit_target.py), calibrator centroid offsets vs DR4 epoch astrometry;
(2) split-half controls: double-LSF fit (q fixed) on single calibrator stars; (3) injection of synthetic pairs built
from two calibrator windows (integer-sample shift) and recovery of the separation.
Usage: python img_controls.py <out_prefix>"""
import sys, csv, glob, os, numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from img_load_all import load_all, good_window, BASE
from lsf_tools import build_lsf, lsf_stats, fit_window_2pass, fit_double_free, LSF
from parse_astrom import load as load_astrom
out = sys.argv[1]
tgt, cal, allc = load_all()
ast_t = {d['transit_id']: d for d in load_astrom(BASE + '/target/EPOCH_ASTROMETRY.csv')}
ast_c = {}
for f in sorted(glob.glob(BASE + '/reference_stars/EPOCH_ASTROMETRY_*.csv')):
    sid = int(os.path.basename(f).split('_')[-1].split('.')[0])
    try:
        for d in load_astrom(f): ast_c[(sid, d['transit_id'])] = d
    except Exception as e:
        print('astrometry load failed', f, e)
print('calibrator astrometry rows:', len(ast_c), flush=True)
PIX = 58.933; QFIX = 0.5
SG = np.arange(-3.5, 3.51, 0.25)
f_off = open(out + '_caloffsets.csv', 'w', newline=''); w_off = None
f_ctl = open(out + '_controls.csv', 'w', newline=''); w_ctl = None
f_inj = open(out + '_injections.csv', 'w', newline=''); w_inj = None
lsf_tabs = {}
rng = np.random.default_rng(2026)
for t in tgt:
    tid = t['transit_id']; a = ast_t.get(tid); year = a['year'] if a else np.nan
    cs = cal[tid]
    items = [(c, k) for c in cs for k in range(2, 10) if good_window(c, k)]
    if len(items) < 25: continue
    wins = [c['wins'][k - 1] for c, k in items]
    lsf, fits, _ = build_lsf(wins, n_iter=5)
    lsf(np.zeros(1)); lsf_tabs[str(tid)] = np.vstack([lsf.gx - lsf.shift, lsf.tab])
    # (1) offsets my centroid - DR4 centroid
    for (c, k), fr in zip(items, fits):
        ac = ast_c.get((c['source_id'], c['transit_id']))
        if ac is None: continue
        wdr4 = ac['w'][k]
        if not np.isfinite(wdr4): continue
        mine = c['w0'][k] + fr['c'] * c['dw'][k]
        row = dict(target_tid=tid, year=year, source_id=c['source_id'], cal_tid=c['transit_id'], row=c['row'], fov=c['fov'], af=k,
                   off=mine - wdr4, F=fr['F'], chi2=fr['chi2'], used=int(ac['used'][k]), nu_eff=ac['nu_eff'], g=ac['g_mag'])
        if w_off is None: w_off = csv.DictWriter(f_off, fieldnames=list(row.keys())); w_off.writeheader()
        w_off.writerow(row)
    f_off.flush()
    # (2)+(3) split halves by source
    sids = sorted(set(c['source_id'] for c, k in items))
    rng.shuffle(sids); h1 = set(sids[:len(sids) // 2]); h2 = set(sids[len(sids) // 2:])
    for build, test in ((h1, h2), (h2, h1)):
        wb = [c['wins'][k - 1] for c, k in items if c['source_id'] in build]
        if len(wb) < 20: continue
        lsfh, _, _ = build_lsf(wb, n_iter=4)
        test_items = [(c, k) for c, k in items if c['source_id'] in test]
        # control: up to 10 random test windows
        idx = rng.permutation(len(test_items))[:10]
        for i in idx:
            c, k = test_items[i]; S = c['wins'][k - 1]
            r = fit_double_free(S, lsfh, q_fixed=QFIX, s_grid=SG)
            row = dict(target_tid=tid, year=year, source_id=c['source_id'], af=k, row=c['row'], s=r['s'] * PIX, chi2_1=r['chi2_single'], chi2_q=r['chi2'], F=r['F_single'])
            if w_ctl is None: w_ctl = csv.DictWriter(f_ctl, fieldnames=list(row.keys())); w_ctl.writeheader()
            w_ctl.writerow(row)
        # injections: pairs of test windows from the same strip & row, different stars
        done = 0
        perm = rng.permutation(len(test_items))
        for i in perm:
            if done >= 8: break
            c1, k1 = test_items[i]
            cands = [j for j in perm if test_items[j][1] == k1 and test_items[j][0]['row'] == c1['row'] and test_items[j][0]['source_id'] != c1['source_id']]
            if not cands: continue
            c2, k2 = test_items[cands[0]]
            S1 = c1['wins'][k1 - 1]; S2 = c2['wins'][k2 - 1]
            r1 = fit_window_2pass(S1, lsfh); r2 = fit_window_2pass(S2, lsfh)
            if r1['F'] <= 0 or r2['F'] <= 0: continue
            for nshift in (rng.choice([-3, -2, -1, 1, 2, 3]),):
                # secondary = (S2 - b2) scaled to q*F1, shifted by nshift samples
                sec = (S2 - r2['b']) * (QFIX * r1['F'] / r2['F'])
                sh = np.zeros_like(sec)
                if nshift > 0: sh[nshift:] = sec[:-nshift]
                else: sh[:nshift] = sec[-nshift:]
                Sinj = S1 + sh
                s_true = (r2['c'] + nshift) - r1['c']
                if abs(s_true) > 3.3: continue
                r = fit_double_free(Sinj, lsfh, q_fixed=QFIX, s_grid=SG)
                rf = fit_double_free(Sinj, lsfh, q_fixed=None, s_grid=SG[::2])
                row = dict(target_tid=tid, year=year, af=k1, row=c1['row'], s_true=s_true * PIX, s_fit=r['s'] * PIX, s_fit_free=rf['s'] * PIX, q_free=rf['q'],
                           chi2_1=r['chi2_single'], chi2_q=r['chi2'], F1=r1['F'], F2=r2['F'], c_true=r1['c'], c_fit=r['c'])
                if w_inj is None: w_inj = csv.DictWriter(f_inj, fieldnames=list(row.keys())); w_inj.writeheader()
                w_inj.writerow(row); done += 1
    f_ctl.flush(); f_inj.flush()
    print(f"{year:.4f} done", flush=True)
np.savez_compressed(out + '_lsf_tables.npz', **lsf_tabs)
print('ALL DONE')
