#!/usr/bin/env python3
"""Plot the supplied survey magnitudes around the observed ASAS-SN maximum.

Dependencies: numpy, matplotlib. Run `python3 plot_lightcurve.py --help`.
ASAS-SN UTC dates, NMW JD, and ATLAS MJD are placed on a JD − 2400000.0 axis.
Nondetections are omitted; no magnitude offsets or model fits are applied.
"""

import argparse
import csv
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/microlens-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, ScalarFormatter
import numpy as np


ROOT = Path(__file__).resolve().parent
MJD_EPOCH = datetime(1858, 11, 17, tzinfo=timezone.utc)
JD_MINUS_MJD = 2_400_000.5
NMW_LABEL = "NMW-TexasTech\n(unfiltered, V zero-point)"
JD_AXIS_LABEL = "JD (UTC) − 2400000.0"
PUBLICATION_STYLE = {
    "axes.grid": False,
    "font.size": 18,
    "axes.titlesize": 21,
    "axes.labelsize": 21,
    "xtick.labelsize": 17,
    "ytick.labelsize": 17,
    "legend.fontsize": 17,
    "figure.titlesize": 23,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def mjd_to_plot_jd(mjd):
    """JD_UTC − 2400000.0 is MJD_UTC + 0.5; it is not MJD."""
    return np.asarray(mjd) + 0.5


@dataclass
class LightCurve:
    label: str
    mjd: np.ndarray
    mag: np.ndarray
    error: np.ndarray
    color: str
    marker: str


def fractional_utc_to_mjd(value: str) -> float:
    """Convert ASAS-SN YYYY-MM-DD.ddddddd to MJD without using its HJD."""
    calendar_date, separator, fraction = value.strip().partition(".")
    midnight = datetime.strptime(calendar_date, "%Y-%m-%d").replace(
        tzinfo=timezone.utc
    )
    day_fraction = float("0." + fraction) if separator else 0.0
    return (midnight - MJD_EPOCH).days + day_fraction


def valid_magnitudes(mjd, mag, error):
    return np.isfinite(mjd) & np.isfinite(mag) & np.isfinite(error) & (error > 0)


def load_asas_sn(path: Path):
    grouped = {}
    omitted = 0
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            # A '>limit' with mag_err=99.990 is not a magnitude detection.
            if row["mag"].strip().startswith(">"):
                omitted += 1
                continue
            mjd = fractional_utc_to_mjd(row["UT Date"])
            mag, error = float(row["mag"]), float(row["mag_err"])
            if not valid_magnitudes(mjd, mag, error) or error >= 99:
                omitted += 1
                continue
            grouped.setdefault(row["Filter"].strip(), []).append((mjd, mag, error))
    curves = []
    for band, rows in sorted(grouped.items()):
        mjd, mag, error = np.asarray(rows, dtype=float).T
        curves.append(LightCurve(f"ASAS-SN {band}", mjd, mag, error, "#2864b4", "o"))
    return curves, omitted


def load_nmw(path: Path):
    # The unheaded NMW file contains JD, magnitude, magnitude uncertainty.
    # These are unfiltered measurements calibrated to a V-band zero-point.
    jd, mag, error = np.loadtxt(path, usecols=(0, 1, 2), ndmin=2).T
    mjd = jd - JD_MINUS_MJD
    valid = valid_magnitudes(mjd, mag, error)
    curve = LightCurve(
        NMW_LABEL, mjd[valid], mag[valid], error[valid], "#a52b82", "D"
    )
    return curve, int(np.count_nonzero(~valid))


def load_atlas(path: Path, min_snr: float):
    data = np.genfromtxt(path, names=True, dtype=None, encoding="utf-8", ndmin=1)
    requested = np.isin(data["F"], ["o", "c"])
    snr = np.full(len(data), -np.inf)
    positive_error = np.isfinite(data["duJy"]) & (data["duJy"] > 0)
    np.divide(data["uJy"], data["duJy"], out=snr, where=positive_error)
    valid = (
        valid_magnitudes(data["MJD"], data["m"], data["dm"])
        & np.isfinite(data["uJy"])
        & (data["uJy"] > 0)
        & positive_error
        & (snr >= min_snr)
        & (data["err"] == 0)
    )
    # Do not cut on chi/N: large values also occur throughout the event peak.
    curves = []
    for band, color, marker in [("o", "#d77b14", "s"), ("c", "#168b85", "^")]:
        selected = data[(data["F"] == band) & valid]
        curves.append(LightCurve(
            f"ATLAS {band}", selected["MJD"], selected["m"], selected["dm"],
            color, marker,
        ))
    return curves, data["MJD"][requested & ~valid], int(np.count_nonzero(~requested))


def positive_number(value):
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "lightcurves")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "plots" / "microlensing_lightcurve.png",
        help="output image path; a vector PDF is also saved with the same stem",
    )
    parser.add_argument(
        "--half-window", type=positive_number, default=100.0,
        help="days before and after the center (default: 100)",
    )
    parser.add_argument(
        "--center-mjd", type=float,
        help="override the center; default is the brightest ASAS-SN detection",
    )
    parser.add_argument(
        "--atlas-min-snr", type=positive_number, default=5.0,
        help="minimum ATLAS flux / flux error (default: 5)",
    )
    args = parser.parse_args()
    if args.center_mjd is not None and not np.isfinite(args.center_mjd):
        parser.error("--center-mjd must be finite")

    asas, asas_omitted = load_asas_sn(args.data_dir / "export.csv")
    if not asas:
        parser.error("ASAS-SN file contains no valid magnitude detections")
    nmw, nmw_omitted = load_nmw(args.data_dir / "nmw.txt")
    atlas, atlas_rejected_mjd, atlas_other_filters = load_atlas(
        args.data_dir / "atlas.txt", args.atlas_min_snr
    )
    # This selects an observed maximum to frame the plot, not a fitted peak time.
    brightest_curve = min(asas, key=lambda curve: np.min(curve.mag))
    brightest = int(np.argmin(brightest_curve.mag))
    peak_mjd = float(brightest_curve.mjd[brightest])
    center = peak_mjd if args.center_mjd is None else args.center_mjd
    lower, upper = center - args.half_window, center + args.half_window
    peak_utc = MJD_EPOCH + timedelta(days=peak_mjd)
    print(
        f"Brightest {brightest_curve.label} detection: MJD {peak_mjd:.7f} = "
        f"{peak_utc:%Y-%m-%d %H:%M:%S} UTC; "
        f"{brightest_curve.mag[brightest]:.3f} +/- "
        f"{brightest_curve.error[brightest]:.3f} mag"
    )
    print(f"Plot window: MJD {lower:.7f} to {upper:.7f}")
    print(f"ASAS-SN omitted: {asas_omitted} limits/invalid rows in the full input")
    print(f"NMW omitted: {nmw_omitted} invalid rows in the full input")
    rejected_in_window = np.count_nonzero(
        (atlas_rejected_mjd >= lower) & (atlas_rejected_mjd <= upper)
    )
    print(
        f"ATLAS o/c omitted: {len(atlas_rejected_mjd)} invalid, flagged, or "
        f"S/N < {args.atlas_min_snr:g} rows in the full input "
        f"({rejected_in_window} in the plot window)"
    )
    print(f"ATLAS other filters omitted: {atlas_other_filters} rows in the full input")

    plt.rcParams.update(PUBLICATION_STYLE)
    fig, ax = plt.subplots(figsize=(12, 7.5))
    fig.subplots_adjust(left=0.105, right=0.98, bottom=0.25, top=0.77)
    plotted = 0
    for curve in [*asas, *atlas, nmw]:
        selection = np.flatnonzero((curve.mjd >= lower) & (curve.mjd <= upper))
        selection = selection[np.argsort(curve.mjd[selection])]
        print(f"{curve.label}: {len(selection)} plotted / {len(curve.mjd)} accepted")
        if not len(selection):
            continue
        plotted += len(selection)
        is_nmw = curve.label == NMW_LABEL
        ax.errorbar(
            mjd_to_plot_jd(curve.mjd[selection]), curve.mag[selection], yerr=curve.error[selection],
            fmt=curve.marker, linestyle="none", markersize=7 if is_nmw else 4.3,
            color=curve.color, markeredgewidth=0.35, markeredgecolor="white",
            elinewidth=0.8, capsize=0, alpha=0.95 if is_nmw else 0.75,
            label=curve.label, zorder=4 if is_nmw else 3,
        )
    if not plotted:
        plt.close(fig)
        parser.error("no accepted detections fall inside the requested plot window")

    ax.set_xlim(mjd_to_plot_jd(lower), mjd_to_plot_jd(upper))
    ax.invert_yaxis()
    ax.set_xlabel(JD_AXIS_LABEL)
    ax.set_ylabel("Magnitude")
    ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.ticklabel_format(axis="x", style="plain")
    if args.half_window == 100:
        ax.xaxis.set_major_locator(MultipleLocator(25))
        ax.xaxis.set_minor_locator(MultipleLocator(5))
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if lower <= peak_mjd <= upper:
        ax.axvline(mjd_to_plot_jd(peak_mjd), color="0.5", linestyle="--", linewidth=0.9, zorder=1)
        ax.text(
            mjd_to_plot_jd(peak_mjd) + 0.02 * args.half_window, 0.98, "ASAS-SN maximum",
            transform=ax.get_xaxis_transform(), va="top", fontsize=15, color="0.4",
        )
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95)

    # Matplotlib date coordinates have their own epoch; convert explicitly.
    mpl_mjd_epoch = mdates.date2num(MJD_EPOCH)
    dates = ax.secondary_xaxis(
        "top", functions=(lambda jd_offset: jd_offset - 0.5 + mpl_mjd_epoch,
                          lambda date: date - mpl_mjd_epoch + 0.5)
    )
    locator = mdates.AutoDateLocator(minticks=3, maxticks=5)
    dates.xaxis.set_major_locator(locator)
    dates.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d", tz=timezone.utc))
    dates.set_xlabel("UTC date", labelpad=9)
    fig.suptitle("J19324367−2239307 · Survey lightcurves", y=0.97)
    fig.text(
        0.5, 0.035,
        "Reported magnitudes with 1σ errors; no inter-survey offsets.\n"
        f"Nondetections omitted; ATLAS S/N ≥ {args.atlas_min_snr:g}. "
        "Dashed line marks the brightest ASAS-SN measurement.",
        ha="center", va="bottom", fontsize=15, color="0.35",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for output in dict.fromkeys([args.output, args.output.with_suffix(".pdf")]):
        fig.savefig(output, dpi=200, bbox_inches="tight")
        print(f"Saved {output}")
    plt.close(fig)


if __name__ == "__main__":
    main()
