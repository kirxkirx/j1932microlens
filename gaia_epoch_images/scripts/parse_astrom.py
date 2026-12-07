#!/usr/bin/env python3
"""Parse Gaia DR4 EPOCH_ASTROMETRY CSV (DataLink) for one source into per-CCD arrays; print a per-transit summary.
Usage: python parse_astrom.py <EPOCH_ASTROMETRY.csv>"""
import csv, sys, math
import numpy as np
csv.field_size_limit(10**9)
NAN = float('nan')

def parr(s, typ=float, n=10):
    s = s.strip()
    if s == '': return [NAN] * n if typ is not bool else [False] * n
    assert s[0] == '(' and s[-1] == ')', s
    out = []
    for x in s[1:-1].split(','):
        x = x.strip()
        if typ is bool: out.append(x == 'true')
        elif x in ('NaN', 'null', ''): out.append(NAN)
        else: out.append(typ(x))
    return out

def ff(s):
    s = s.strip()
    return NAN if s in ('', 'NaN', 'null') else float(s)

def load(fn):
    rows = []
    for r in csv.DictReader(open(fn)):
        d = dict(transit_id=int(r['transit_id']), ra0=ff(r['ra0']), dec0=ff(r['dec0']),
                 excess=ff(r['agis_source_excess_noise']),
                 t_ns=parr(r['obs_time_tcb'], int), bary=ff(r['obs_time_bary_corr']),
                 psi=parr(r['scan_pos_angle']), zeta=ff(r['zeta']),
                 pf_al=ff(r['parallax_factor_al']), pf_ac=ff(r['parallax_factor_ac']),
                 cf_al=parr(r['colour_factor_al']), nu_eff=ff(r['nu_eff_used_in_astrometry']),
                 w=parr(r['centroid_pos_al']), z_calc=parr(r['calculated_pos_ac']),
                 werr=parr(r['centroid_pos_error_al']), used=parr(r['used_by_agis_al'], bool),
                 acq=int(r['transit_acq_flags']), proc=int(r['transit_proc_flags']),
                 ccdflags=parr(r['ccd_proc_flags'], int), multipeak=r['multipeak'], blended=r['blended'],
                 ipd_err=parr(r['ipd_error_al']), g_mag=ff(r['g_mag']), g_class=r['g_class'],
                 gates=parr(r['gates'], int), ci=parr(r['source_dist_to_last_ci']), ac_rate=ff(r['ac_rate']),
                 subpix=parr(r['sub_pixel_coord']), mu=parr(r['mu']), raw=r)
        tid = d['transit_id']
        d['fov'] = 1 + ((tid >> 15) & 0x03); d['row'] = (tid >> 12) & 0x07; d['acpix'] = tid & 0x0FFF
        d['obmt_ns'] = 204800 * ((tid >> 17) & 0x000003FFFFFFFFFF)
        tt = np.array(d['t_ns'], float)
        d['t_day'] = np.nanmedian(tt[1:]) / 1e9 / 86400.0 if np.isfinite(tt[1:]).any() else NAN
        d['year'] = 2010.0 + d['t_day'] / 365.25
        rows.append(d)
    rows.sort(key=lambda d: d['obmt_ns'])
    return rows

if __name__ == '__main__':
    rows = load(sys.argv[1])
    print(len(rows), "transits; ra0, dec0 =", rows[0]['ra0'], rows[0]['dec0'], " excess noise", rows[0]['excess'],
          " nu_eff", rows[0]['nu_eff'])
    print("  year      tid                 fov row psi(AF4)  pfAL    acq  proc mpk bld  gcls gmag   nused  w_SM     w_AF(med)  rms_AF  err_med  ccdflags(hex)   gates")
    for d in rows:
        w = np.array(d['w'], float); u = np.array(d['used'], bool); e = np.array(d['werr'], float)
        waf = w[1:]
        fl = ' '.join(f"{int(x):x}" if x == x else 'nan' for x in d['ccdflags'])
        gt = ' '.join(str(int(g)) if g == g else 'nan' for g in d['gates'])
        med = np.nanmedian(waf) if np.isfinite(waf).any() else NAN
        sd = np.nanstd(waf) if np.isfinite(waf).any() else NAN
        em = np.nanmedian(e[1:]) if np.isfinite(e[1:]).any() else NAN
        print(f"{d['year']:9.4f} {d['transit_id']:19d} {d['fov']} {d['row']} {d['psi'][4]:8.2f} {d['pf_al']:+.3f} {d['acq']:5d} {d['proc']:4d} "
              f"{d['multipeak'][:1]} {d['blended'][:1]} {d['g_class']} {d['g_mag']:.3f} {int(u.sum()):2d} {w[0]:9.2f} {med:9.2f} {sd:7.2f} {em:6.3f}  {fl}  {gt}")
