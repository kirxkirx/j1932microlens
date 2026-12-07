#!/usr/bin/env python3
"""Relative astrometry of the J1932 pair from double-LSF fits of Gaia DR4 epoch-image windows.
Fits B-A offset linear in time (2D) to the along-scan separations at all scan angles.
Usage: python relmotion.py <imfit_windows.csv> [floor_mas] [smin_mas]"""
import sys, csv, numpy as np
fn = sys.argv[1]; FLOOR = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
SMIN = float(sys.argv[3]) if len(sys.argv) > 3 else 40.0
PIX = 58.933; T0 = 2017.5; TEV = 2026.26
rows = list(csv.DictReader(open(fn)))
by = {}
for r in rows: by.setdefault(r['transit_id'], []).append(r)
T = []
for tid, rr in by.items():
    year = float(rr[0]['year']); psi = float(rr[0]['psi'])
    sq = np.array([float(r['s_q']) for r in rr]) * np.array([float(r['dw']) for r in rr])
    sf = np.array([float(r['s_f']) for r in rr]) * np.array([float(r['dw']) for r in rr]); qf = np.array([float(r['q_f']) for r in rr])
    c1 = np.array([float(r['chi2_1']) for r in rr]); cq = np.array([float(r['chi2_q']) for r in rr])
    # robust mean over CCD windows: median and MAD-based SEM
    med = np.median(sq); mad = 1.4826 * np.median(np.abs(sq - med))
    good = np.abs(sq - med) <= max(3 * mad, 3.0)
    m = sq[good].mean(); sem = sq[good].std(ddof=1) / np.sqrt(good.sum()) if good.sum() > 1 else 99.
    T.append(dict(tid=tid, year=year, psi=psi, s=m, sem=sem, n=int(good.sum()), ntot=len(sq), s_med=med, sd=sq[good].std(ddof=1) if good.sum() > 1 else 99.,
                  qf=np.median(qf), sf=np.median(sf), chi1=np.median(c1) / 15, chiq=np.median(cq) / 14, fov=rr[0]['fov'], row=rr[0]['row']))
T.sort(key=lambda d: d['tid'] if np.isnan(d['year']) else d['year'])
ok = [d for d in T if np.isfinite(d['psi']) and np.isfinite(d['year']) and d['year'] > 2014.75]
t = np.array([d['year'] for d in ok]); psi = np.radians([d['psi'] for d in ok]); s = np.array([d['s'] for d in ok])
sem = np.array([d['sem'] for d in ok])

def solve(mask, err, label, verbose=True):
    A = np.column_stack([np.sin(psi), np.cos(psi), (t - T0) * np.sin(psi), (t - T0) * np.cos(psi)])[mask]
    y = s[mask]; e = err[mask]
    Aw = A / e[:, None]; yw = y / e
    cov = np.linalg.inv(Aw.T @ Aw); p = cov @ Aw.T @ yw
    res = y - A @ p; chi2 = np.sum((res / e) ** 2); dof = mask.sum() - 4
    if verbose:
        print(f"\n[{label}] n={mask.sum()} chi2={chi2:.1f} dof={dof} (reduced {chi2/dof:.2f}); rms residual {np.sqrt(np.mean(res**2)):.2f} mas")
    return p, cov, chi2, dof, res

def derived(p, cov, scale=1.0, nmc=200000, seed=1):
    rng = np.random.default_rng(seed)
    P = rng.multivariate_normal(p, cov * scale, size=nmc)
    dx, dy, mx, my = P.T
    mu = np.hypot(mx, my); pa_mu = np.degrees(np.arctan2(mx, my)) % 360
    tca = T0 - (dx * mx + dy * my) / mu ** 2
    b = (dx * my - dy * mx) / mu            # signed impact parameter (mas)
    rho0 = np.hypot(dx, dy); pa0 = np.degrees(np.arctan2(dx, dy)) % 360
    # separation at the event time
    ex = dx + mx * (TEV - T0); ey = dy + my * (TEV - T0)
    q = lambda a: np.percentile(a, [16, 50, 84])
    out = dict(mu=q(mu), pa_mu=q(pa_mu), tca=q(tca), b=q(b), rho0=q(rho0), pa0=q(pa0), sep_ev=q(np.hypot(ex, ey)), ex=q(ex), ey=q(ey), mx=q(mx), my=q(my), dx=q(dx), dy=q(dy))
    # along-axis and perpendicular offset at the event epoch
    return out, np.column_stack([ex, ey]), tca, b

def report(p, cov, chi2, dof, label):
    sc = max(chi2 / dof, 1.0)
    d, E, tca, b = derived(p, cov, sc)
    f = lambda a: f"{a[1]:.2f} (-{a[1]-a[0]:.2f} +{a[2]-a[1]:.2f})"
    print(f"   B-A at {T0}: dE = {f(d['dx'])} mas, dN = {f(d['dy'])} mas  -> rho = {f(d['rho0'])} mas, PA = {f(d['pa0'])} deg")
    print(f"   relative PM (B-A): muE = {f(d['mx'])}, muN = {f(d['my'])} mas/yr -> |mu| = {f(d['mu'])} mas/yr toward PA {f(d['pa_mu'])} deg")
    print(f"   closest approach: t = {f(d['tca'])}; impact parameter = {f(d['b'])} mas   [errors scaled by sqrt(chi2/dof)={np.sqrt(sc):.2f}]")
    print(f"   predicted B-A at {TEV}: dE = {f(d['ex'])}, dN = {f(d['ey'])} mas; |sep| = {f(d['sep_ev'])} mas")
    # consistency with zero offset at event time: Mahalanobis distance
    C = np.cov(E.T); m = E.mean(0); md2 = m @ np.linalg.inv(C) @ m
    from scipy import stats
    print(f"   offset from zero at {TEV}: chi2(2 dof) = {md2:.2f} (p = {stats.chi2.sf(md2, 2):.3f}); P(t_ca within +-0.25 yr of {TEV}) = {np.mean(np.abs(tca-TEV)<0.25):.3f}")
    return d

print(" year      psi     s(mas)   sem   sd  n  s_free q_free chi2_1 chi2_q fov row")
for d in T:
    print(f"{d['year']:9.4f} {d['psi']:7.2f} {d['s']:8.1f} {d['sem']:5.1f} {d['sd']:5.1f} {d['n']}/{d['ntot']} {d['sf']:7.1f} {d['qf']:5.2f} {d['chi1']:7.1f} {d['chiq']:6.1f}  {d['fov']} {d['row']}")
# 1. all transits with |s| > SMIN (well measured)
res_all = {}
err = np.sqrt(sem ** 2 + FLOOR ** 2)
m1 = np.abs(s) > SMIN
p, cov, chi2, dof, res = solve(m1, err, f"|s|>{SMIN:.0f} mas, floor {FLOOR} mas")
report(p, cov, chi2, dof, 'a')
for d_, r_ in zip([ok[i] for i in np.where(m1)[0]], res):
    pass
# 2. all transits, with larger floor for poorly resolved ones
err2 = np.where(np.abs(s) > SMIN, err, np.sqrt(sem ** 2 + 15.0 ** 2))
m2 = np.ones(len(s), bool)
p2, cov2, chi22, dof2, res2 = solve(m2, err2, "all transits (15 mas floor where |s|<SMIN)")
report(p2, cov2, chi22, dof2, 'b')
# 3. only near-axis transits (|cos(psi-38)|>0.9)
m3 = m1 & (np.abs(np.cos(psi - np.radians(38))) > 0.9)
print(f"\nnear-axis transits only: n={m3.sum()} -> 1D fit of rho(t) along the axis is done below")
# 1D: rho_AL / cos(psi - theta) with theta from fit a
th = np.arctan2(p[0], p[1])
rho1 = s[m3] / np.cos(psi[m3] - th)
A = np.column_stack([np.ones(m3.sum()), t[m3] - T0]); e3 = err[m3] / np.abs(np.cos(psi[m3] - th))
cv = np.linalg.inv((A / e3[:, None]).T @ (A / e3[:, None])); c = cv @ (A / e3[:, None]).T @ (rho1 / e3)
r3 = rho1 - A @ c; chi3 = np.sum((r3 / e3) ** 2)
sc3 = max(chi3 / (m3.sum() - 2), 1)
print(f"   rho(t) = {c[0]:.2f} + ({c[1]:.3f} +- {np.sqrt(cv[1,1]*sc3):.3f}) (t-{T0}) mas; chi2={chi3:.1f}/{m3.sum()-2}; zero at {T0 - c[0]/c[1]:.2f}")
rng = np.random.default_rng(5); cc = rng.multivariate_normal(c, cv * sc3, 100000); tz = T0 - cc[:, 0] / cc[:, 1]
print(f"   zero-separation epoch (1D): {np.percentile(tz, 50):.2f} (-{np.percentile(tz,50)-np.percentile(tz,16):.2f} +{np.percentile(tz,84)-np.percentile(tz,50):.2f})")
# quadratic term test (acceleration / orbital curvature)
A2 = np.column_stack([np.ones(m3.sum()), t[m3] - T0, (t[m3] - T0) ** 2])
cv2 = np.linalg.inv((A2 / e3[:, None]).T @ (A2 / e3[:, None])); c2 = cv2 @ (A2 / e3[:, None]).T @ (rho1 / e3)
chi3b = np.sum(((rho1 - A2 @ c2) / e3) ** 2); scb = max(chi3b / (m3.sum() - 3), 1)
print(f"   with quadratic term: coefficient {c2[2]:.3f} +- {np.sqrt(cv2[2,2]*scb):.3f} mas/yr^2 (chi2 {chi3b:.1f}/{m3.sum()-3})")
print("\nresiduals of fit (a):")
k = 0
for i in np.where(m1)[0]:
    print(f"   {t[i]:9.4f} psi {np.degrees(psi[i]):7.2f} s {s[i]:8.2f} +- {err[i]:4.2f}  resid {res[k]:+6.2f}"); k += 1
