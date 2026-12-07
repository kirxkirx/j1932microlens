#!/usr/bin/env python3
"""Loader for Gaia DR4 EPOCH_IMAGE DataLink CSV (DATAMODEL_GAIA). One dict per (source, transit) row.
AF windows returned as list of 1D numpy arrays (AF1..AF9) for 1D window classes (g_class 2,3)."""
import csv, math
import numpy as np
csv.field_size_limit(10**9)
NAN = float('nan')

def parr(s, typ=float):
    s = s.strip()
    if s == '' or s == 'null': return []
    if s[0] == '(' and s[-1] == ')': s = s[1:-1]
    out = []
    for x in s.split(','):
        x = x.strip()
        if x in ('NaN', 'null', ''): out.append(NAN)
        else: out.append(typ(x))
    return out

def ffl(s):
    s = s.strip()
    return NAN if s in ("", "NaN", "null") else float(s)

def load_image(fn):
    rows = []
    for r in csv.DictReader(open(fn)):
        d = dict(source_id=int(r['source_id']), transit_id=int(r['transit_id']), ra0=float(r['ra0']), dec0=float(r['dec0']),
                 ccd_row=int(r['ccd_row']), g_class=int(r['g_class']), object_type=int(r['object_type']),
                 af19_centring=parr(r['af19_centring'], int), shape_af=parr(r['shape_af'], int),
                 aocs=parr(r['aocs_update'], int), acq=int(r['transit_acq_flags']), ccd_acq=parr(r['ccd_acq_flags'], int),
                 gates=parr(r['gates'], int), al_win=parr(r['al_win_coord'], int), ac_win=parr(r['ac_win_coord'], int),
                 sm=np.array(parr(r['sm_samples'])), af=np.array(parr(r['af19_samples'])),
                 bkg=parr(r['background']), bkg_err=parr(r['background_err']), proc=int(r['transit_proc_flags']),
                 ccd_proc=parr(r['ccd_proc_flags'], int), geom=parr(r['ccd_proc_geom'], int),
                 psi=parr(r['scan_pos_angle']), pf_al=ffl(r["parallax_factor_al"]), pf_ac=ffl(r["parallax_factor_ac"]),
                 ns_al=parr(r['n_samp_al'], int), ns_ac=parr(r['n_samp_ac'], int), w0=parr(r['sample_pos_al']),
                 z0=parr(r['sample_pos_ac']), dw=parr(r['sample_size_al']), dz=parr(r['sample_size_ac']),
                 cw=parr(r['shear_term_al']), vz=parr(r['shear_term_ac']))
        tid = d['transit_id']
        d['fov'] = 1 + ((tid >> 15) & 0x03); d['row'] = (tid >> 12) & 0x07; d['acpix'] = tid & 0x0FFF
        d['obmt_ns'] = 204800 * ((tid >> 17) & 0x000003FFFFFFFFFF)
        d['obmt_rev'] = d['obmt_ns'] / 1e9 / 21600.0
        # split AF samples into per-CCD windows (1D classes only)
        wins = []
        if d['g_class'] >= 2:
            k = 0
            for c in range(1, 10):
                n = d['ns_al'][c] * d['ns_ac'][c] if c < len(d['ns_al']) else 0
                if k + n <= len(d['af']) and n > 0:
                    wins.append(d['af'][k:k + n].copy())
                else:
                    wins.append(None)
                k += n
            d['af_leftover'] = len(d['af']) - k
        d['wins'] = wins
        rows.append(d)
    rows.sort(key=lambda d: d['obmt_ns'])
    return rows
