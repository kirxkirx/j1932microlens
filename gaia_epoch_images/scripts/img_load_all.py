#!/usr/bin/env python3
"""Load target + calibrator epoch images, match calibrator transits to target transits (same FoV, |dOBMT|<30 s).
Provides load_all() returning (target_rows, calib dict transit_id -> list of calibrator rows)."""
import sys, glob, os, numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from gimg import load_image
BASE = str(__import__('pathlib').Path(__file__).resolve().parent.parent / 'downloads')
TARGET = BASE + '/target/EPOCH_IMAGE.csv'

def good_window(d, c):
    """c: AF index 1..9 (AF1=1). True if a clean 18-sample 1D window."""
    if d['g_class'] != 2: return False
    w = d['wins'][c - 1]
    if w is None or len(w) != 18: return False
    if not np.all(np.isfinite(w)): return False
    if c < len(d['ccd_acq']) and d['ccd_acq'][c] not in (64,): return False   # wide window, no CI/gate/edge flags
    if any(s != 11 for s in d['shape_af']): return False                      # truncated
    if c < len(d['gates']) and d['gates'][c] != 0: return False
    if c < len(d['aocs']) and d['aocs'][c] != 0: return False
    return True

def load_all(dt_max=30.0):
    tgt = load_image(TARGET)
    cal = {}
    files = sorted(glob.glob(BASE + '/reference_stars/EPOCH_IMAGE_*.csv'))
    allc = []
    for f in files:
        try:
            rows = load_image(f)
        except Exception as e:
            print('failed', f, e); continue
        allc.extend(rows)
    ob = np.array([r['obmt_ns'] for r in allc]) / 1e9
    fv = np.array([r['fov'] for r in allc])
    for t in tgt:
        m = (np.abs(ob - t['obmt_ns'] / 1e9) < dt_max) & (fv == t['fov'])
        cal[t['transit_id']] = [allc[i] for i in np.where(m)[0]]
    return tgt, cal, allc

if __name__ == '__main__':
    tgt, cal, allc = load_all()
    print(len(tgt), 'target transits;', len(allc), 'calibrator transit rows from', len(set(r['source_id'] for r in allc)), 'stars')
    import collections
    print('calibrator g_class:', collections.Counter(r['g_class'] for r in allc))
    print(' obmt_rev   fov row | n_cal same_row n_good_windows(AF2-9) rows')
    for t in tgt:
        cs = cal[t['transit_id']]
        same = [c for c in cs if c['row'] == t['row']]
        ng = sum(good_window(c, k) for c in cs for k in range(2, 10))
        ngs = sum(good_window(c, k) for c in same for k in range(2, 10))
        print(f"{t['obmt_rev']:9.2f} {t['fov']} {t['row']} | {len(cs):3d} {len(same):3d} {ng:4d} {ngs:4d}  {sorted(collections.Counter(c['row'] for c in cs).items())}")
