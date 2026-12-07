#!/usr/bin/env python3
"""Figure 3 of the J1932 paper: the two stars in the Gaia DR4 epoch images and their closing separation.

Left: along-scan window profiles of J1932 at three epochs (scans within 10 deg of the line joining the stars),
with the fitted line-spread functions of the two stars.  Right: separation versus time with the linear fit,
its extrapolation to the microlensing event, and a static control pair analysed in the same way.

Inputs:
  ../downloads/target/EPOCH_IMAGE.csv   Gaia DR4 DataLink epoch images of source 6771631226280730240
  and, in ../out/:
  imfit_allrow_windows.csv   two-LSF fit of every window (flux ratio fixed at 0.5)
  ctl_lsf_tables.npz         empirical LSF of every transit (from 21 field stars)
  control1_windows.csv       the same fits for the control pair Gaia DR4 389636619892245248
Run:  python gaia_epoch_images/scripts/make_fig_gaia_pair.py [output.pdf]   (default: figures/Gaia_epoch_images.pdf)
"""
import csv
import sys
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
VER = HERE.parent                      # gaia_epoch_images/ (scripts/, downloads/, out/)
sys.path.insert(0, str(VER / "scripts"))
from gimg import load_image  # noqa: E402  (loader of the DataLink epoch-image table)

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else VER.parent / "figures" / "Gaia_epoch_images.pdf"
T0, T_EVENT, T_DR4_END = 2017.5, 2026.26, 2020.05
FLOOR, SMIN, Q = 1.5, 40.0, 0.5            # mas, mas, adopted flux ratio B/A
PROFILE_EPOCHS = [2015.3042, 2017.8249, 2019.7879]
SOURCE, LENS, INK = "#354f67", "#af421e", "#191919"   # colours of Figures 1 and 3
SAMPLE_MS, SAMPLE_MEW = 2.7, 0.35           # window samples: black dots with a thin white rim (points)


def transit_means(path, column):
    """Mean along-scan separation per transit (mas), its standard error, epoch and scan angle."""
    groups = {}
    for row in csv.DictReader(open(path)):
        groups.setdefault(row["transit_id"], []).append(row)
    out = []
    for rows in groups.values():
        try:
            year, psi = float(rows[0]["year"]), float(rows[0]["psi"])
        except ValueError:
            continue
        if not (np.isfinite(year) and np.isfinite(psi)) or year <= 2014.75:
            continue
        s = np.array([float(r[column]) * float(r["dw"]) for r in rows])
        med = np.median(s)
        keep = np.abs(s - med) <= max(3 * 1.4826 * np.median(np.abs(s - med)), 3.0)
        if keep.sum() < 2:
            continue
        out.append((year, psi, s[keep].mean(), s[keep].std(ddof=1) / np.sqrt(keep.sum())))
    return np.array(out).T


def linear_motion(t, psi, s, err, smin):
    """Fit s = [dE + muE (t-T0)] sin(psi) + [dN + muN (t-T0)] cos(psi) to transits with |s| > smin."""
    use = np.abs(s) > smin
    ps = np.radians(psi)
    design = np.column_stack([np.sin(ps), np.cos(ps), (t - T0) * np.sin(ps), (t - T0) * np.cos(ps)])
    a, y, e = design[use], s[use], err[use]
    cov = np.linalg.inv((a / e[:, None]).T @ (a / e[:, None]))
    par = cov @ (a / e[:, None]).T @ (y / e)
    return par, cov, use


# ---------------------------------------------------------------- J1932: fit and deprojection
t, psi, s, sem = transit_means(VER / "out/imfit_allrow_windows.csv", "s_q")
err = np.hypot(sem, FLOOR)
par, cov, use = linear_motion(t, psi, s, err, SMIN)
axis = np.arctan2(par[0], par[1])                       # direction from star A to star B at T0
proj = np.cos(np.radians(psi) - axis)
rho, rho_err = s / proj, err / np.abs(proj)
near = use & (np.abs(proj) > 0.85)          # the 18 scans along position angles 15-36 deg
oblique = use & ~near
mu = np.hypot(par[2], par[3])
t_ca = T0 - (par[0] * par[2] + par[1] * par[3]) / mu**2
ang = np.degrees(np.arccos(np.abs(proj)))
print(f"angles from the axis: near {ang[near].min():.0f}-{ang[near].max():.0f} deg, oblique {ang[oblique].min():.0f}-{ang[oblique].max():.0f} deg")
print(f"J1932: {use.sum()} transits ({near.sum()} near the axis, {oblique.sum()} oblique); "
      f"mu = {mu:.2f} mas/yr; closest approach {t_ca:.2f}; axis PA {np.degrees(axis) % 360:.1f} deg")

grid_t = np.linspace(2014.6, 2027.2, 300)
draws = np.random.default_rng(3).multivariate_normal(par, cov, 20000)
along = ((draws[:, 0, None] + draws[:, 2, None] * (grid_t - T0)) * np.sin(axis)
         + (draws[:, 1, None] + draws[:, 3, None] * (grid_t - T0)) * np.cos(axis))
lo, mid, hi = np.percentile(along, [16, 50, 84], axis=0)

# ---------------------------------------------------------------- control pair
ct, cpsi, cs, csem = transit_means(VER / "out/control1_windows.csv", "s_f")
cerr = np.hypot(csem, FLOOR)
cpar, _, cuse = linear_motion(ct, cpsi, cs, cerr, 70.0)
cproj = np.cos(np.radians(cpsi) - np.arctan2(cpar[0], cpar[1]))
cnear = cuse & (np.abs(cproj) > 0.9)
print(f"control pair: {cnear.sum()} transits near its axis; mean separation {np.mean((cs / cproj)[cnear]):.1f} mas")

# ---------------------------------------------------------------- figure
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "font.size": 8.5,
                     "pdf.fonttype": 42, "axes.linewidth": 0.7})
fig = plt.figure(figsize=(7.1, 2.55))
outer = fig.add_gridspec(1, 2, width_ratios=[1.32, 1.0], wspace=0.19,
                         left=0.062, right=0.992, bottom=0.165, top=0.975)
left = outer[0].subgridspec(1, 3, wspace=0.06)

images = {str(d["transit_id"]): d for d in load_image(VER / "downloads/target/EPOCH_IMAGE.csv")}
windows = {}
for row in csv.DictReader(open(VER / "out/imfit_allrow_windows.csv")):
    windows.setdefault(row["transit_id"], []).append(row)
lsf_tables = np.load(VER / "out/ctl_lsf_tables.npz")
epoch_of = {tid: float(rows[0]["year"]) for tid, rows in windows.items() if rows[0]["year"] != "nan"}
xx = np.linspace(-330, 330, 661)
first = None
for k, want in enumerate(PROFILE_EPOCHS):
    tid = min(epoch_of, key=lambda key: abs(epoch_of[key] - want))
    ax = fig.add_subplot(left[k], sharey=first)
    first = first or ax
    table = lsf_tables[tid]
    lsf = lambda x: np.interp(x, table[0], table[1], left=0.0, right=0.0)
    seps, sign = [], None
    for row in windows[tid]:
        samples = images[tid]["wins"][int(row["af"]) - 1]
        c, sep_samp, flux, bkg = (float(row[key]) for key in ("c_q", "s_q", "F_q", "b_q"))
        dw = float(row["dw"])
        sign = sign or (1.0 if sep_samp > 0 else -1.0)
        x = sign * (np.arange(len(samples)) - c) * dw          # mas from star A, positive toward star B
        ax.plot(x, (samples - bkg) / (flux * (1 + Q)) * 100, "o", ms=SAMPLE_MS, color=INK, mec="white", mew=SAMPLE_MEW,
                zorder=5)                                      # the measured samples, drawn on top of the fitted LSFs
        seps.append(abs(sep_samp) * dw)
    sep = float(np.median(seps))
    pix = float(windows[tid][0]["dw"])
    star_a = lsf(sign * xx / pix) / (1 + Q) * 100
    star_b = Q * lsf(sign * (xx - sep) / pix) / (1 + Q) * 100
    ax.plot(xx, star_a, "-", color=SOURCE, lw=1.5, zorder=2)
    ax.plot(xx, star_b, "-", color=LENS, lw=1.5, zorder=2)
    ax.plot(xx, star_a + star_b, "-", color=INK, lw=0.7, zorder=1)
    ax.text(0.955, 0.955, f"{epoch_of[tid]:.2f}\n{sep:.0f} mas", transform=ax.transAxes, ha="right", va="top",
            fontsize=8.5, color=INK, linespacing=1.25)
    if k == 0:
        ax.text(-58, 30.5, "A", ha="right", va="center", color=SOURCE, fontsize=9.5, fontweight="bold")
        ax.text(sep + 66, 15.5, "B", ha="left", va="center", color=LENS, fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Flux per sample (% of total)")
    else:
        plt.setp(ax.get_yticklabels(), visible=False)
    if k == 1:
        ax.set_xlabel("Offset from star A along the scan (mas)")
    ax.set_xlim(-235, 325)
    ax.set_ylim(-1.5, 40)
    ax.set_xticks([-200, 0, 200])
    ax.tick_params(which="both", direction="in", top=True, right=True)
    print(f"profile panel: transit {tid} at {epoch_of[tid]:.4f}, separation {sep:.1f} mas, {len(windows[tid])} windows")

ax = fig.add_subplot(outer[1])
ax.fill_between(grid_t, lo, hi, color="0.5", alpha=0.22, lw=0, zorder=1)
ax.plot(grid_t[grid_t <= T_DR4_END], mid[grid_t <= T_DR4_END], "-", color=INK, lw=1.1, zorder=2)
ax.plot(grid_t[grid_t >= T_DR4_END], mid[grid_t >= T_DR4_END], "--", color=INK, lw=1.1, zorder=2)
ax.errorbar(ct[cnear], (cs / cproj)[cnear], yerr=(cerr / np.abs(cproj))[cnear], fmt="^", ms=3.6, color="0.62",
            mec="none", elinewidth=0.6, zorder=3, label="control pair (static)")
ax.errorbar(t[oblique], rho[oblique], yerr=rho_err[oblique], fmt="s", ms=3.6, mfc="white", mec=SOURCE, mew=0.9,
            ecolor=SOURCE, elinewidth=0.7, zorder=4, label="oblique scans")
ax.errorbar(t[near], rho[near], yerr=rho_err[near], fmt="o", ms=4.6, color=SOURCE, mec="white", mew=0.5,
            elinewidth=0.7, zorder=5, label="scans along the pair")
ax.axhline(0, color="0.55", lw=0.6, zorder=0)
ax.axvline(T_EVENT, color=LENS, ls=":", lw=1.1, zorder=1)
ax.text(T_EVENT - 0.22, 60, "microlensing\nevent", ha="right", va="center", color=LENS, fontsize=8.5,
        linespacing=1.2)
ax.set_xlim(2014.5, 2027.2)
ax.set_ylim(-12, 182)
ax.set_xticks([2016, 2018, 2020, 2022, 2024, 2026])
ax.set_xlabel("Year")
ax.set_ylabel("Separation of the two stars (mas)")
ax.tick_params(which="both", direction="in", top=True, right=True)
handles, labels = ax.get_legend_handles_labels()
order = [labels.index(key) for key in ("scans along the pair", "oblique scans", "control pair (static)")]
ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower left", frameon=False, fontsize=7.6,
          handletextpad=0.3, borderaxespad=0.0, labelspacing=0.3, bbox_to_anchor=(0.015, 0.09))
fig.savefig(OUT)
print("wrote", OUT)
