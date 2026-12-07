#!/usr/bin/env python3
"""Task A (independent): match DR4 epoch photometry transits of J1932 to GOST scan angles; cross-check with the
DR4 epoch-astrometry scan_pos_angle; list G deficits; write a merged table.
Usage: python taskA_match.py <epoch_photometry.csv> <gost.csv> <EPOCH_ASTROMETRY.csv> <EPOCH_PHOTOMETRY_CCD.csv> <out.csv>"""
import csv, sys, math, re
import numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from parse_astrom import load as load_astrom, parr
phot_fn, gost_fn, ast_fn, ccd_fn, out_fn = sys.argv[1:6]

# --- epoch photometry
P = list(csv.DictReader(open(phot_fn)))
def fl(x):
    return float(x) if x not in ('', 'null', 'NaN') else float('nan')
# --- GOST
G = []
with open(gost_fn) as fh:
    rd = csv.reader(fh)
    hdr = None
    for r in rd:
        if not r: continue
        if hdr is None:
            hdr = [h.strip() for h in r]; continue
        d = dict(zip(hdr, [x.strip() for x in r]))
        G.append(d)
kT = [k for k in hdr if 'Barycentre' in k][0]; kS = [k for k in hdr if 'scanAngle' in k][0]
kF = [k for k in hdr if k.startswith('Fov')][0]; kR = [k for k in hdr if 'CcdRow' in k][0]
kZ = [k for k in hdr if 'zeta' in k][0]; kU = [k for k in hdr if 'ObservationTimeAtGaia' in k][0]
gt = np.array([float(g[kT]) - 2455197.5 for g in G]); gpsi = np.degrees(np.array([float(g[kS]) for g in G]))
print(f"GOST predictions: {len(G)}; epoch photometry transits: {len(P)}")
# --- astrometry
A = {d['transit_id']: d for d in load_astrom(ast_fn)}
# --- per CCD photometry
C = {int(r['transit_id']): r for r in csv.DictReader(open(ccd_fn))}

rows = []; used = {}
for r in P:
    tid = int(r['transit_id']); t = fl(r['g_obs_time'])
    j = int(np.argmin(np.abs(gt - t))); dt = (t - gt[j]) * 86400
    used.setdefault(j, []).append(tid)
    fov_tid = 1 + ((tid >> 15) & 3); row_tid = (tid >> 12) & 7; ac_tid = tid & 0xFFF
    a = A.get(tid)
    psi_ast = a['psi'][4] if a else float('nan')
    c = C.get(tid)
    smf = fl(c['sm_flux']) if c else float('nan')
    aff = parr(c['af_flux']) if c else [float('nan')] * 9
    flags = [int(x) for x in re.findall(r'-?\d+', r['phot_ccd_proc_flags'])]
    rows.append(dict(transit_id=tid, t=t, year=2010.0 + t / 365.25, g_flux=fl(r['g_flux']), g_flux_err=fl(r['g_flux_error']),
                     g_mag=fl(r['g_mag']), g_n_obs=int(r['g_n_obs']), bp_mag=fl(r['bp_mag']), rp_mag=fl(r['rp_mag']),
                     bp_flux=fl(r['bp_flux']), rp_flux=fl(r['rp_flux']),
                     acq=int(r['transit_acq_flags']), proc=int(r['transit_proc_flags']),
                     pflag_af=','.join(str(x) for x in sorted(set(flags[1:10]))), pflag_bp=flags[10], pflag_rp=flags[11],
                     xpinfo=r['xp_ccd_info_flags'], psi_gost=gpsi[j], gost_dt_s=dt, gost_fov=G[j][kF], gost_row=int(G[j][kR]),
                     gost_zeta=float(G[j][kZ]), fov_tid=fov_tid, row_tid=row_tid, ac_tid=ac_tid, psi_ast=psi_ast,
                     multipeak=a['multipeak'] if a else '', nused=int(np.sum(a['used'])) if a else -1,
                     g_class=a['g_class'] if a else '', sm_flux=smf,
                     af_min=np.nanmin(aff) if np.isfinite(aff).any() else float('nan'),
                     af_max=np.nanmax(aff) if np.isfinite(aff).any() else float('nan'),
                     af_rms=np.nanstd(aff) if np.isfinite(aff).any() else float('nan')))
dts = np.array([r['gost_dt_s'] for r in rows])
print("GOST match |dt|: median %.1f s, max %.1f s; n with |dt|>60 s: %d" % (np.median(np.abs(dts)), np.max(np.abs(dts)), np.sum(np.abs(dts) > 60)))
for r in rows:
    if abs(r['gost_dt_s']) > 60: print("   poorly matched:", r['transit_id'], f"{r['year']:.4f} dt={r['gost_dt_s']:.0f} s psi_gost={r['psi_gost']:.2f} psi_ast={r['psi_ast']:.2f}")
dup = {j: v for j, v in used.items() if len(v) > 1}
print("GOST predictions matched by >1 DR4 transit:", dup)
unm = [j for j in range(len(G)) if j not in used]
print("GOST predictions without DR4 epoch photometry:", [(G[j][kU], round(gpsi[j], 1), G[j][kF]) for j in unm])
# cross-check scan angle and fov/row
dpsi = np.array([((r['psi_gost'] - r['psi_ast'] + 180) % 360) - 180 for r in rows])
ok = np.isfinite(dpsi)
print("scan angle GOST - DR4 epoch astrometry: n=%d median %.3f deg, max |d| %.3f deg" % (ok.sum(), np.median(dpsi[ok]), np.max(np.abs(dpsi[ok]))))
print("FoV from transit_id vs GOST agree:", sum((r['gost_fov'] == 'FoVP') == (r['fov_tid'] == 1) for r in rows), "of", len(rows),
      "; CCD row agree:", sum(r['gost_row'] == r['row_tid'] for r in rows))
# baseline: median of transits whose scan direction is within 15 deg of perpendicular to PA 40 (pair unresolved)
psi = np.array([r['psi_ast'] if np.isfinite(r['psi_ast']) else r['psi_gost'] for r in rows])
g = np.array([r['g_mag'] for r in rows])
perp = np.abs(np.cos(np.radians(psi - 40.0))) < 0.26
base = np.median(g[perp]); mad = 1.4826 * np.median(np.abs(g[perp] - base))
print(f"baseline G (|cos(psi-40)|<0.26, n={perp.sum()}): {base:.4f}  robust scatter {mad:.4f} mag")
gmed = np.median(g)
print(f"global median G {gmed:.4f}")
f0 = 10 ** (-0.4 * (base - 25.0))
for r, p in zip(rows, psi):
    r['psi'] = p; r['dG'] = r['g_mag'] - base
    r['frac'] = 10 ** (-0.4 * r['dG']); r['gerr_mag'] = 1.0857 * r['g_flux_err'] / r['g_flux']
with open(out_fn, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("\n year     psi    psi%180  dG      err    frac  nobs BP RP  acq  AFflag BPfl RPfl mpk nused gcl SM/base  AFrms%  row fov  AC")
bf = 10 ** (-0.4 * base)
fbase = np.median([r['g_flux'] for r, pp in zip(rows, perp) if pp])
for r in rows:
    mark = '<==' if abs(r['dG']) > 0.05 else ('<' if abs(r['dG']) > 0.015 else '')
    print(f"{r['year']:9.4f} {r['psi']:7.2f} {r['psi'] % 180:6.1f} {r['dG']:+7.3f} {r['gerr_mag']:6.4f} {r['frac']:5.3f} {r['g_n_obs']:2d}   "
          f"{'y' if np.isfinite(r['bp_mag']) else '-'}  {'y' if np.isfinite(r['rp_mag']) else '-'} {r['acq']:5d} {r['pflag_af']:>6s} {r['pflag_bp']:4d} {r['pflag_rp']:4d} "
          f"{r['multipeak'][:1]:>2s} {r['nused']:3d}  {r['g_class']} {r['sm_flux']/fbase:6.3f} {100*r['af_rms']/r['g_flux']:6.2f}   {r['row_tid']} {r['fov_tid']} {r['ac_tid']:5d} {mark}")
