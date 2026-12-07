#!/usr/bin/env python3
"""Summarise split-half controls (single stars fitted with a q=0.5 double model) and injection-recovery tests.
Usage: python controls_report.py <prefix>"""
import sys, csv, numpy as np
pre = sys.argv[1]
C = list(csv.DictReader(open(pre + '_controls.csv'))); I = list(csv.DictReader(open(pre + '_injections.csv')))
f = lambda rows, k: np.array([float(r[k]) for r in rows])
s = f(C, 's'); c1 = f(C, 'chi2_1'); cq = f(C, 'chi2_q'); F = f(C, 'F')
print(f"CONTROLS: {len(C)} single-star windows from {len(set(r['target_tid'] for r in C))} transits")
print(f"  fitted |s| (q=0.5 forced): median {np.median(np.abs(s)):.1f} mas; 68% {np.percentile(np.abs(s),68):.1f}; 95% {np.percentile(np.abs(s),95):.1f}; 99% {np.percentile(np.abs(s),99):.1f}; max {np.abs(s).max():.1f}")
print(f"  chi2 ratio single/double: median {np.median(c1/cq):.2f}; 95% {np.percentile(c1/cq,95):.2f}; 99% {np.percentile(c1/cq,99):.2f}; max {np.max(c1/cq):.1f}")
print(f"  fraction with |s|>40 mas: {np.mean(np.abs(s)>40):.4f}; with |s|>40 and chi2 ratio>5: {np.mean((np.abs(s)>40)&(c1/cq>5)):.4f}")
st = f(I, 's_true'); sf = f(I, 's_fit'); sff = f(I, 's_fit_free'); qf = f(I, 'q_free'); i1 = f(I, 'chi2_1'); iq = f(I, 'chi2_q')
d = sf - st
print(f"\nINJECTIONS: {len(I)} synthetic pairs (q=0.5) from {len(set(r['target_tid'] for r in I))} transits")
print("  |s_true| bin (mas)   n    median(fit-true)  robust sd   mean   | free-q: median(fit-true) sd  median q  | chi2 ratio (single/double) median")
for lo, hi in ((0, 30), (30, 50), (50, 70), (70, 90), (90, 110), (110, 130), (130, 160), (160, 200)):
    m = (np.abs(st) >= lo) & (np.abs(st) < hi)
    if m.sum() < 3: continue
    dd = (sf[m] - st[m]) * np.sign(st[m]); df = (sff[m] - st[m]) * np.sign(st[m])
    rs = lambda a: 1.4826 * np.median(np.abs(a - np.median(a)))
    print(f"  {lo:4d}-{hi:4d}        {m.sum():4d}   {np.median(dd):+7.2f}        {rs(dd):6.2f}   {np.mean(dd):+6.2f}  |  {np.median(df):+7.2f}  {rs(df):6.2f}   {np.median(qf[m]):.2f}   | {np.median(i1[m]/iq[m]):8.1f}")
m = np.abs(st) > 50
dd = (sf[m] - st[m]) * np.sign(st[m])
print(f"  all |s_true|>50: n={m.sum()} median bias {np.median(dd):+.2f} mas, robust sd {1.4826*np.median(np.abs(dd-np.median(dd))):.2f} mas, rms {np.sqrt(np.mean(dd**2)):.2f}, sign errors {np.mean(np.sign(sf[m])!=np.sign(st[m])):.3f}")
# time dependence of the bias (per year)
yr = f(I, 'year')
for lo, hi in ((2014, 2016), (2016, 2017), (2017, 2018), (2018, 2019), (2019, 2020.1)):
    mm = m & (yr >= lo) & (yr < hi)
    if mm.sum() > 3:
        dd = (sf[mm] - st[mm]) * np.sign(st[mm]); print(f"    {lo}-{hi}: n={mm.sum()} median bias {np.median(dd):+.2f} mas, robust sd {1.4826*np.median(np.abs(dd-np.median(dd))):.2f}")
