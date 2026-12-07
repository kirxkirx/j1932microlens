#!/usr/bin/env python3
"""Tools for empirical LSF construction and single/double-LSF fitting of Gaia DR4 1D AF windows (epoch_image)."""
import numpy as np
from scipy.interpolate import LSQUnivariateSpline
from scipy.optimize import minimize_scalar, minimize

RON2 = 25.0          # readout noise variance per sample (e-^2), approximate
XMAX = 10.0

def knots():
    k = list(np.arange(-3.0, 3.0001, 0.25)) + list(np.arange(3.5, 6.0001, 0.5)) + list(np.arange(7.0, 9.0001, 1.0))
    k += [-x for x in np.arange(3.5, 6.0001, 0.5)] + [-x for x in np.arange(7.0, 9.0001, 1.0)]
    return np.array(sorted(set(np.round(k, 4))))

class LSF:
    """Spline LSF defined on [-XMAX, XMAX] in AL sample units; zero outside."""
    def __init__(self, spl=None, shift=0.0, norm=1.0, gauss_sigma=None):
        self.spl, self.shift, self.norm, self.gs = spl, shift, norm, gauss_sigma
        self.tab = None
    def __call__(self, x):
        x = np.asarray(x, float)
        if self.spl is None:      # analytic starting guess: Gaussian core + broad wings
            s = self.gs
            core = np.exp(-0.5 * (x / s) ** 2) / (s * np.sqrt(2 * np.pi))
            wing = 1.0 / (1.0 + (x / 1.2) ** 2) ** 1.5
            wing /= 2.4
            return 0.9 * core + 0.1 * wing
        if self.tab is None:
            self.gx = np.linspace(-XMAX, XMAX, 4001)
            self.tab = self.spl(self.gx) / self.norm
        return np.interp(x + self.shift, self.gx, self.tab, left=0.0, right=0.0)

def fit_window(S, tmpl, c0=None, crange=2.0, var=None):
    """Fit S_i = b + F*tmpl(i - c). Returns dict(b,F,c,chi2,model). tmpl: callable. Linear in (b,F), 1D search in c."""
    n = len(S); i = np.arange(n, dtype=float)
    if var is None: var = np.maximum(S, 1.0) + RON2
    w = 1.0 / var
    if c0 is None:
        k = int(np.argmax(S)); lo, hi = max(k - 2, 0), min(k + 3, n)
        ss = np.maximum(S[lo:hi] - np.median(S), 0); c0 = float(np.sum(ss * i[lo:hi]) / max(np.sum(ss), 1e-9))
    def lin(c):
        m = tmpl(i - c)
        A00 = np.sum(w); A01 = np.sum(w * m); A11 = np.sum(w * m * m)
        B0 = np.sum(w * S); B1 = np.sum(w * m * S)
        det = A00 * A11 - A01 * A01
        if det <= 0: return 1e30, 0.0, 0.0, m
        b = (B0 * A11 - B1 * A01) / det; F = (A00 * B1 - A01 * B0) / det
        r = S - b - F * m
        return float(np.sum(w * r * r)), b, F, m
    # coarse grid then Brent
    grid = np.linspace(c0 - crange, c0 + crange, 41)
    chis = [lin(c)[0] for c in grid]; k = int(np.argmin(chis))
    lo = grid[max(k - 1, 0)]; hi = grid[min(k + 1, len(grid) - 1)]
    res = minimize_scalar(lambda c: lin(c)[0], bounds=(lo, hi), method='bounded', options={'xatol': 1e-5})
    chi2, b, F, m = lin(res.x)
    return dict(b=b, F=F, c=float(res.x), chi2=chi2, model=b + F * m)

def fit_window_2pass(S, tmpl, c0=None, crange=2.0):
    r = fit_window(S, tmpl, c0, crange)
    var = np.maximum(r['model'], 1.0) + RON2
    r2 = fit_window(S, tmpl, r['c'], 0.5, var)
    r2['var'] = var
    return r2

def build_lsf(windows, n_iter=6, lsf0=None, verbose=False):
    """windows: list of 1D sample arrays (single stars). Returns (LSF, per-window fits, pooled x,y,w)."""
    lsf = lsf0 if lsf0 is not None else LSF(gauss_sigma=0.80)
    kn = knots()
    for it in range(n_iter):
        X, Y, W, fits = [], [], [], []
        for S in windows:
            r = fit_window_2pass(S, lsf)
            fits.append(r)
            if r['F'] <= 0: continue
            i = np.arange(len(S), dtype=float)
            x = i - r['c']; y = (S - r['b']) / r['F']; sig = np.sqrt(r['var']) / r['F']
            X.append(x); Y.append(y); W.append(1.0 / sig)
        X = np.concatenate(X); Y = np.concatenate(Y); W = np.concatenate(W)
        m = np.abs(X) < XMAX
        o = np.argsort(X[m]); xs, ys, ws = X[m][o], Y[m][o], W[m][o]
        # robust: cap weights so that the core does not totally dominate, then clip outliers once
        ws = np.minimum(ws, np.percentile(ws, 90))
        kk = kn[(kn > xs[4]) & (kn < xs[-5])]
        spl = LSQUnivariateSpline(xs, ys, kk, w=ws, k=3, ext=1)
        res = (ys - spl(xs)) * ws
        good = np.abs(res) < 5 * 1.4826 * np.median(np.abs(res - np.median(res))) + 1e-12
        spl = LSQUnivariateSpline(xs[good], ys[good], kk[(kk > xs[good][4]) & (kk < xs[good][-5])], w=ws[good], k=3, ext=1)
        # normalise (integral over [-9,9]) and recentre (first moment of the core within +-2.5)
        g = np.linspace(-9, 9, 3601); v = spl(g)
        norm = np.trapezoid(v, g)
        core = np.abs(g) <= 2.5
        cen = np.trapezoid((g * v)[core], g[core]) / np.trapezoid(v[core], g[core])
        lsf = LSF(spl=spl, shift=cen, norm=norm)
        if verbose:
            print(f"   iter {it}: n={good.sum()} cen shift {cen:+.4f} norm {norm:.4f}")
    return lsf, fits, (X, Y, W)

def lsf_stats(lsf):
    g = np.linspace(-9, 9, 7201); v = lsf(g)
    pk = v.max(); h = g[v >= pk / 2]
    fwhm = h[-1] - h[0]
    core = np.abs(g) <= 4
    m1 = np.trapezoid((g * v)[core], g[core]) / np.trapezoid(v[core], g[core])
    m2 = np.trapezoid(((g - m1) ** 2 * v)[core], g[core]) / np.trapezoid(v[core], g[core])
    return dict(fwhm=fwhm, peak=pk, sigma4=np.sqrt(m2), xpeak=g[np.argmax(v)])

def fit_double_window(S, lsf, s, q, c0=None):
    """Fit one window with primary at c and secondary at c+s with flux ratio q (both fixed here)."""
    tmpl = lambda x: lsf(x) + q * lsf(x - s)
    return fit_window_2pass(S, tmpl, c0=c0, crange=2.5)

def fit_double_free(S, lsf, q_fixed=None, s_grid=None):
    """Fit one window for separation s (signed, in samples) and optionally q; returns best dict with s,q,c,F,b,chi2."""
    if s_grid is None: s_grid = np.arange(-3.6, 3.61, 0.15)
    best = None
    r1 = fit_window_2pass(S, lsf)
    for s in s_grid:
        qs = [q_fixed] if q_fixed is not None else [0.25, 0.5, 0.8]
        for q in qs:
            # initial centre: primary near the single-fit centre shifted by -q*s/(1+q)
            r = fit_double_window(S, lsf, s, q, c0=r1['c'] - q * s / (1 + q))
            if best is None or r['chi2'] < best['chi2']:
                best = dict(r); best['s'] = s; best['q'] = q
    def obj(p):
        s = p[0]; q = q_fixed if q_fixed is not None else p[1]
        if q is not None and (q < 0.02 or q > 1.0): return 1e30
        return fit_double_window(S, lsf, s, q, c0=obj.c0 - 0 * s)['chi2']
    obj.c0 = best['c']
    p0 = [best['s']] if q_fixed is not None else [best['s'], best['q']]
    res = minimize(obj, p0, method='Nelder-Mead', options={'xatol': 1e-3, 'fatol': 1e-3, 'maxiter': 300})
    s = res.x[0]; q = q_fixed if q_fixed is not None else res.x[1]
    r = fit_double_window(S, lsf, s, q, c0=best['c'])
    r['s'] = float(s); r['q'] = float(q); r['chi2_single'] = r1['chi2']; r['c_single'] = r1['c']; r['F_single'] = r1['F']; r['b_single'] = r1['b']
    return r
