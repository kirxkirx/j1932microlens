#!/usr/bin/env python3
"""Task A: model-independent tests of the time trend of the G deficit at fixed scan angle.
Usage: python taskA_trend.py <taskA_transits.csv>"""
import csv, sys, itertools, math
import numpy as np
from scipy import stats
rows = list(csv.DictReader(open(sys.argv[1])))
f = lambda r, k: float(r[k])
t = np.array([f(r, 'year') for r in rows]); psi = np.array([f(r, 'psi') for r in rows]) % 180
dG = np.array([f(r, 'dG') for r in rows]); err = np.array([f(r, 'gerr_mag') for r in rows])
mp = np.array([r['multipeak'] == 'true' for r in rows])
smr = np.array([f(r, 'sm_flux') for r in rows])
along = (psi > 10) & (psi < 40)
print(f"transits: {len(rows)}; along-axis (psi mod 180 in 10-40 deg): {along.sum()}, of which multipeak (one-star) {np.sum(along & mp)}")
print("multipeak transits anywhere else:", np.sum(mp & ~along))
sel = along & ~mp
print("\nAlong-axis, single-detection transits (n=%d):" % sel.sum())
for i in np.where(sel)[0]:
    print(f"  {t[i]:9.4f} psi={psi[i]:5.1f} dG={dG[i]:+.3f} +- {err[i]:.3f}")
# 1. deficits vs everything else
other = ~along
print(f"\nNon-along transits (n={other.sum()}): dG median {np.median(dG[other]):+.4f}, min {dG[other].min():+.3f}, max {dG[other].max():+.3f}")
print(f"Along-axis single-detection transits: dG min {dG[sel].min():+.3f}, max {dG[sel].max():+.3f}")
u = stats.mannwhitneyu(dG[sel], dG[other], alternative='greater')
print(f"Mann-Whitney U (along > other): U={u.statistic:.0f}, p={u.pvalue:.2e}")
# 2. trend with time, all along-axis single-detection transits
rs = stats.spearmanr(t[sel], dG[sel]); kt = stats.kendalltau(t[sel], dG[sel])
print(f"\nAll {sel.sum()} along-axis: Spearman rho={rs.statistic:.3f} (p={rs.pvalue:.2e}); Kendall tau={kt.statistic:.3f} (p={kt.pvalue:.2e})")
# 3. within narrow scan-angle bins
bins = [(13, 18), (24, 29), (31, 37)]
def kendall_S(x, y):
    s = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            s += np.sign(x[j] - x[i]) * np.sign(y[j] - y[i])
    return s
S_obs = 0; groups = []
for lo, hi in bins:
    m = sel & (psi >= lo) & (psi <= hi)
    tt, yy = t[m], dG[m]
    o = np.argsort(tt); tt, yy = tt[o], yy[o]
    groups.append((tt, yy))
    S = kendall_S(tt, yy); S_obs += S
    r_ = stats.spearmanr(tt, yy) if len(tt) > 2 else None
    print(f"  bin {lo}-{hi} deg: n={len(tt)}; dG(t): " + ', '.join(f"{a:.2f}:{b:+.3f}" for a, b in zip(tt, yy)) +
          f"; Kendall S={S:+.0f}" + (f"; Spearman rho={r_.statistic:.3f} p={r_.pvalue:.3g}" if r_ else ''))
# stratified permutation test: permute dG within each bin
rng = np.random.default_rng(12345); N = 200000; cnt = 0
for _ in range(N):
    S = 0
    for tt, yy in groups:
        S += kendall_S(tt, rng.permutation(yy))
    if S <= S_obs: cnt += 1
print(f"Stratified (within-bin) permutation test of monotonic decline: S_obs={S_obs:+.0f}; one-sided p = {(cnt + 1) / (N + 1):.2e} ({N} permutations)")
# treat same-epoch pairs (within 0.001 yr) as one measurement (average) to be conservative
def collapse(tt, yy):
    out_t, out_y, out_n, i = [], [], [], 0
    while i < len(tt):
        j = i
        while j + 1 < len(tt) and tt[j + 1] - tt[i] < 0.002: j += 1
        out_t.append(tt[i:j + 1].mean()); out_y.append(yy[i:j + 1].mean()); out_n.append(j - i + 1); i = j + 1
    return np.array(out_t), np.array(out_y), np.array(out_n)
S_obs2 = 0; groups2 = []
for tt, yy in groups:
    ct, cy, cn = collapse(tt, yy); groups2.append((ct, cy)); S_obs2 += kendall_S(ct, cy)
cnt = 0
for _ in range(N):
    S = sum(kendall_S(ct, rng.permutation(cy)) for ct, cy in groups2)
    if S <= S_obs2: cnt += 1
print(f"Same test with same-epoch pairs averaged (n per bin {[len(g[0]) for g in groups2]}): S_obs={S_obs2:+.0f}; one-sided p = {(cnt + 1) / (N + 1):.2e}")
# 4. intrinsic scatter from same-epoch pairs
pairs = []
idx = np.where(sel)[0]
for a, b in itertools.combinations(idx, 2):
    if abs(t[a] - t[b]) < 0.002: pairs.append((a, b))
d = np.array([dG[a] - dG[b] for a, b in pairs])
s_pair = np.sqrt(np.mean(d ** 2) / 2)
print(f"\nSame-epoch pairs (two fields of view within hours, same scan angle): n={len(pairs)}; differences {np.round(d, 3)}; implied single-transit scatter {s_pair:.3f} mag")
print(f"  formal errors of these transits: median {np.median(err[sel]):.3f} mag")
# 5. constant vs linear in each bin, common slope, with sigma = s_pair (conservative) and with formal+floor
for label, sig in (("sigma = same-epoch scatter", np.full(sel.sum(), s_pair)),
                   ("sigma = sqrt(formal^2 + 0.012^2)", np.sqrt(err[sel] ** 2 + 0.012 ** 2))):
    ts, ys, ps = t[sel], dG[sel], psi[sel]
    B = np.zeros((sel.sum(), len(bins)))
    for k, (lo, hi) in enumerate(bins): B[:, k] = (ps >= lo) & (ps <= hi)
    W = 1 / sig
    # constant per bin
    c0, res0, *_ = np.linalg.lstsq(B * W[:, None], ys * W, rcond=None)
    chi0 = np.sum(((ys - B @ c0) / sig) ** 2)
    X = np.hstack([B, (ts - 2017.5)[:, None]])
    c1, *_ = np.linalg.lstsq(X * W[:, None], ys * W, rcond=None)
    chi1 = np.sum(((ys - X @ c1) / sig) ** 2)
    cov = np.linalg.inv((X * W[:, None]).T @ (X * W[:, None]))
    n = sel.sum()
    Fst = (chi0 - chi1) / (chi1 / (n - 4))
    pF = stats.f.sf(Fst, 1, n - 4)
    print(f"\n[{label}] per-bin constant: chi2={chi0:.1f} ({n - 3} dof); + common linear slope: chi2={chi1:.1f} ({n - 4} dof)")
    print(f"   slope = {c1[-1]:+.4f} +- {np.sqrt(cov[-1, -1]):.4f} mag/yr ({abs(c1[-1]) / np.sqrt(cov[-1, -1]):.1f} sigma); bin levels at 2017.5: {np.round(c1[:-1], 3)}")
    print(f"   F-test (scatter-independent) F={Fst:.1f}, p={pF:.2e}; slope error rescaled by sqrt(chi2/dof): {np.sqrt(cov[-1, -1] * chi1 / (n - 4)):.4f} -> {abs(c1[-1]) / np.sqrt(cov[-1, -1] * chi1 / (n - 4)):.1f} sigma")
# 6. the small deficits at intermediate projection in 2019
print("\n2019 transits by scan angle (mean dG):")
for lo, hi in ((140, 152), (153, 162), (163, 170), (170, 176), (142, 144)):
    m = (t > 2018.8) & (psi >= lo) & (psi < hi) & ~sel
    if m.sum(): print(f"  psi {lo}-{hi}: n={m.sum()} mean dG={dG[m].mean():+.4f} sd={dG[m].std(ddof=1) if m.sum() > 1 else float('nan'):.4f}; |cos(psi-40)|={np.mean(np.abs(np.cos(np.radians(psi[m] - 40)))):.2f}")
# 7. SM flux check (total light) on deficit transits
print(f"\nSky-mapper flux relative to baseline on the {sel.sum()} intermediate-deficit transits: mean {np.mean(smr[sel]) / np.median(smr[other]):.3f}, sd {np.std(smr[sel]) / np.median(smr[other]):.3f}; on other transits sd {np.std(smr[other & ~mp]) / np.median(smr[other]):.3f}")
