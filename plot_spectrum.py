#!/usr/bin/env python3
"""Plot the SOAR/Goodman spectrum of J1932 (Figure 2) with its absorption lines and the telluric O2 bands marked.

Band 1 of image_and_spectrum/tcpj1932.fits (optimal extraction) from 4000 A to the red end, divided by its median
there: the curve of the figure as first drawn (figures/J1932_spectrum.pdf), which this reproduces to 2e-7.
Wavelengths in air; the flux is not calibrated.
"""
import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

HERE = Path(__file__).resolve().parent
INK, TELLURIC = "#191919", "0.45"
LINES = {r"H$\beta$": 4861.3, r"Mg$\,$I $b$": 5175.0, r"Na$\,$I D": 5892.9, r"H$\alpha$": 6562.8}   # A, air
O2_BANDS = [6870.0, 7605.0]         # the B and A bands of Earth's atmosphere, marked with the Earth symbol
GAP = 3.5                           # points from the deepest pixel of a feature down to the top of its label


def load_spectrum(path, blue_end=4000.0):
    """Wavelength (A) and band 1 (optimal extraction) redward of blue_end, divided by its median there."""
    with fits.open(path) as archive:
        header = archive[0].header
        bands = np.asarray(archive[0].data, dtype=float)[:, 0]
    assert header["BANDID1"].startswith("spectrum") and header["DC-FLAG"] == 0   # linear dispersion
    wave = header["CRVAL1"] + header["CD1_1"] * (np.arange(bands.shape[-1]) + 1 - header["CRPIX1"])
    keep = wave >= blue_end
    return wave[keep], bands[0, keep] / np.median(bands[0, keep])


def mark(ax, wave, flux, label, center, color, size):
    """The label of a feature, centred on its wavelength, its top GAP points below the deepest pixel within 15 A."""
    bottom = flux[np.abs(wave - center) <= 15.0].min()
    ax.annotate(label, xy=(center, bottom), xytext=(0, -GAP), textcoords="offset points",
                ha="center", va="top", color=color, fontsize=size)


def draw(wave, flux):
    """The figure: the spectrum and its marked features."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                         "font.size": 10, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    ax.plot(wave, flux, "-", color=INK, lw=0.65, zorder=2)
    for label, center in LINES.items():
        mark(ax, wave, flux, label, center, INK, 9)
    for center in O2_BANDS:
        mark(ax, wave, flux, r"$\oplus$", center, TELLURIC, 10)
    ax.set_xlim(4000, 8000)
    ax.set_ylim(-0.05, 1.25)            # the padding keeps the labels "0.0" and "4000" apart
    ax.xaxis.set_major_locator(MultipleLocator(1000))
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.set_xlabel("Wavelength (Å)")
    ax.set_ylabel("Normalized flux")
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.grid(False)
    fig.subplots_adjust(left=0.112, right=0.952, bottom=0.151, top=0.968)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=HERE / "figures")
    parser.add_argument("--spectrum", type=Path, default=HERE / "image_and_spectrum" / "tcpj1932.fits")
    args = parser.parse_args()

    wave, flux = load_spectrum(args.spectrum)
    # the pixels and the flux range of the figure as first drawn
    assert len(wave) == 1972 and abs(wave[0] - 4001.31) < 0.01 and abs(wave[-1] - 7903.05) < 0.01
    assert abs(flux.min() - 0.0780) < 5e-4 and abs(flux.max() - 1.1779) < 5e-4
    fig = draw(wave, flux)

    args.outdir.mkdir(parents=True, exist_ok=True)
    output = args.outdir / "J1932_spectrum_redrawn.pdf"
    fig.savefig(output, metadata={"CreationDate": None})
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
