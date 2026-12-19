# TCP J19324367-2239307: data and code

Input data and analysis code for the paper "TCP J19324367-2239307: A Bright Microlensing Event 19 deg below the
Galactic Plane with Its Lens Resolved by Gaia before the Event" (Sokolovsky et al., in preparation).

J1932 is a gravitational microlensing event discovered on 2026 April 5 by the New Milky Way survey at Texas
Tech University (NMW-TexasTech). The paper models its lightcurve and finds the lens in Gaia DR4 epoch images
taken in 2015-2019: a second star next to the source, approaching it on a course that reaches it at the time of
the event.

This repository holds the input data as we used them and the code that produces the numbers and figures of the
paper. The manuscript itself is not included yet. The repository follows the manuscript and will change until
the paper is published.

## Running it

Python 3.14 with the packages in `requirements.txt` (MulensModel, NumPy, SciPy, Astropy, Matplotlib):

    python3 -m venv venv && . venv/bin/activate
    pip install -r requirements.txt
    ./run_all.sh

`run_all.sh` takes about 15 minutes. It refits the lightcurve, repeats the two-star fits of the Gaia windows,
rebuilds the catalog comparison and the survey exposure, redraws Figures 1 to 4, and ends with
`derived_quantities.py`. That script prints the numbers quoted in the paper next to the values it computed,
reports any disagreement, and lists the statements that hold only approximately or under a condition. The
quoted values are typed into the script; it does not read the manuscript. `./run_all.sh slow` also repeats the Gaia control runs (about one hour),
`./run_all.sh inject` the end-to-end injection test of the Gaia analysis (about three CPU-hours), and
`./run_all.sh spectrum` the spectral classification, which downloads the MILES library (15 MB).

The outputs of our own run are stored in the repository, so `python derived_quantities.py` works without
running anything else, and `git diff --stat` after `run_all.sh` shows what a new run changed. The tables and PNG
figures of the lightcurve fit, the Gaia fits, the catalog comparison, the survey exposure and the archival
checks come out byte for byte the same. The lens-mass and spectral-classification outputs agree to rounding
errors. JSON reports also record dates and run times, and PDF files their creation date. `requirements.txt`
pins the package versions of the stored outputs.

## What is where

| Paper | Code | Input | Output |
|---|---|---|---|
| Lightcurve fit, Section 3.1, Figure 1 | `fit_microlensing.py`, `plot_lightcurve.py` | `lightcurves/`; for the ZTF points of Figure 1, which are drawn and not fitted, `archival_photometry/dl/alerce_detections/` and `ztf_dr24/` | `model/fit_results.json`, `model/model_lightcurve.pdf`; `model/model_lightcurve_without_ZTF.pdf` is the same figure without the ZTF points |
| Blend and parallax, Section 3.1 | `check_blending.py`, `check_parallax_diagnostics.py`, `check_model_sensitivity.py` | `lightcurves/`, `blending_inputs/` | `model/blending_diagnostics.*`, `model/parallax_diagnostics.*`, `model/sensitivity_checks.json` |
| Spectrum, Section 3.2, Figure 2 | `classify_soar_spectrum.py`, `plot_spectrum.py` | `image_and_spectrum/tcpj1932.fits` | `model/spectral_classification/`, `figures/J1932_spectrum_redrawn.pdf`; `figures/J1932_spectrum.pdf` is the figure as first drawn |
| Gaia epoch images, Sections 2.3 and 3.3, Figure 3 | `gaia_epoch_images/scripts/` | `gaia_epoch_images/downloads/` | `gaia_epoch_images/out/`, `figures/Gaia_epoch_images.pdf` |
| Gaia microlensing catalogs, Section 4.1, Figure 4 | `gaia_microlensing_catalogs/build_comparison.py`, `plot_gaia_comparison_dr3dr4.py` | `gaia_microlensing_catalogs/` | `union_events.csv`, `figures/Gaia_comparison.pdf` |
| Brightest events, Sections 1 and 4.1 | none (literature) | `literature/bright_microlensing_events.md` | |
| Which star was magnified, Section 4.2 | `check_source_star.py` | `lightcurves/`, `model/fit_results.json` | `model/source_star_test.json` |
| Lens mass and distance, Section 4.3 | `derived_quantities.py`; `estimate_lens_mass.py` and `estimate_lens_mass_v2.py` for the main-sequence estimate | outputs above, `model/mass_estimate_v2/inputs/` | printed; `model/mass_estimate_v2/mass_results.json` |
| Event rate, Section 4.4 | `survey_rate/control_time.py`, `verify_exposure.py` | `survey_rate/*.csv.gz`, `footprints.npz` | `survey_rate/control_time_results.json`, `verification.txt` |
| Brightness before the event, Section 2.1 | `archival_photometry/scripts/` | `archival_photometry/dl/` | `archival_photometry/*.json` |
| Limiting magnitude and southern limit of the survey, Section 2.1 | `derived_quantities.py` | `survey_rate/visits.csv.gz`, `footprints.npz` | printed |
| Colors of dwarfs in the ATLAS bands, Section 4.2 (not quoted in the current text) | `atlas_colors/atlas_dwarf_colors.py` | Pickles spectra (not included) | `atlas_colors/atlas_dwarf_colors.csv` |
| All other numbers in the text | `derived_quantities.py` | outputs above | printed |

`DATA_SOURCES.md` says where each input file came from and when. `gaia_epoch_images/README.md` describes the
analysis of the Gaia epoch images step by step.

## What this repository does not reproduce

- **The unfiltered photometry.** `lightcurves/nmw.txt` holds the 16 magnitudes measured with VaST on the survey
  images; the images are not here. The survey's nightly reports are at https://tau.kirx.net/unmw/uploads/.
  The two discovery images of 2026 April 5 are not among the 16: clouds were present in the field, and the images
  were calibrated with a faulty flat-field frame. They are available at the address given in the discovery
  report, http://www.cbat.eps.harvard.edu/unconf/followups/J19324367-2239307.html.
- **The reduction of the SOAR data.** The spectrum and the acquisition image were reduced by hand with IRAF.
  They are given in reduced form in `image_and_spectrum/`, from which `plot_spectrum.py` redraws Figure 2.
- **The survey logs.** `survey_rate/` holds an extract of the logs frozen on 2026 December 6: every pair of
  images in the logs, which start on 2025 December 23, with its time, field and detection limit, and the
  measured outlines of the fields. The two scripts that made the extract (`build_visit_table.py`,
  `read_reference_reports.py`) read directories of the survey server and are included for reference only.
  J1932 is the only microlensing event the survey has found since it began operating.
- **Literature values.** The list of bright events in `literature/` was compiled by hand from the sources it cites.
- **Downloads.** The archive queries are not repeated; their saved answers are in the repository with the query
  and the date. The MILES library is the exception: `classify_soar_spectrum.py` downloads it. The Pickles spectra
  for `atlas_colors/` have to be downloaded by hand; that script is not part of `run_all.sh`.

## Use of AI tools

The AI tools Codex (OpenAI) and Claude Code (Anthropic) were used to write and run this code, as stated in the
paper. The numerical results are produced by the deterministic code in this repository, not generated by a
language model.

## License and credit

The code and the files we made ourselves are released under CC0 1.0 (`LICENSE`): use them freely. The data
files obtained from the providers listed in `DATA_SOURCES.md` remain subject to their terms. If you use any of
this, please cite the paper and the original sources.
