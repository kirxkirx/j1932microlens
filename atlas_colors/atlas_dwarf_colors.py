#!/usr/bin/env python3
"""Synthetic ATLAS c-o for selected Pickles dwarfs, on an AB flux scale."""

import argparse
import csv
import site
import sys
from importlib.util import find_spec
from pathlib import Path

if find_spec("astropy") is None:
    sys.path.append(site.getusersitepackages())

import numpy as np
from astropy.io import fits
from astropy.io.votable import parse_single_table

DWARFS = {
    "G5V": 27, "G8V": 30, "K0V": 31, "K2V": 33, "K3V": 34, "K5V": 36,
    "K7V": 37, "M0V": 38, "M1V": 39, "M2V": 40, "M3V": 42, "M4V": 43,
    "M5V": 44, "M6V": 45,
}


def svo_bandpass(path):
    table = parse_single_table(path).array
    return np.asarray(table["Wavelength"]), np.asarray(table["Transmission"])


def band_flux_nu(wave, flux_lambda, band, count_photons):
    filter_wave, throughput = band
    low, high = filter_wave[0], filter_wave[-1]
    if low < wave[0] or high > wave[-1]:
        raise ValueError("Spectrum must cover each entire bandpass")
    grid = np.union1d(filter_wave, wave[(low < wave) & (wave < high)])
    flux = np.interp(grid, wave, flux_lambda)
    weights = np.interp(grid, filter_wave, throughput)
    if count_photons:
        weights *= grid
    # Divide by the response to a flat F_nu spectrum. The speed of light
    # cancels in the color, as does the AB reference flux density.
    return np.trapezoid(flux * weights, grid) / np.trapezoid(weights / grid**2, grid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pickles_dir", type=Path)
    parser.add_argument("svo_cyan", type=Path)
    parser.add_argument("svo_orange", type=Path)
    args = parser.parse_args()
    tonry_path = Path(__file__).with_name("tonry2018_table1_co.csv")
    w, c, o = np.loadtxt(tonry_path, delimiter=",", skiprows=1).T
    svo = (svo_bandpass(args.svo_cyan), svo_bandpass(args.svo_orange))
    comparisons = {
        "Tonry_2018_photon": (((w, c), (w, o)), True),
        "SVO_photon": (svo, True),
        "SVO_energy": (svo, False),
    }
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["spectral_type", "pickles_index", *comparisons])
    for kind, index in DWARFS.items():
        with fits.open(args.pickles_dir / f"pickles_uk_{index}.fits") as hdus:
            spec = hdus[1].data
            wav = np.asarray(spec["WAVELENGTH"], dtype=float)
            flux = np.asarray(spec["FLUX"], dtype=float)
        colors = []
        for bands, count_photons in comparisons.values():
            cyan, orange = (band_flux_nu(wav, flux, band, count_photons) for band in bands)
            colors.append(-2.5 * np.log10(cyan / orange))
        writer.writerow([kind, index, *colors])


if __name__ == "__main__":
    main()
