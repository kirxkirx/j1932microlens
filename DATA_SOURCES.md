# Where the input data came from

All positions refer to Gaia DR3 6771631226280730240 = Gaia DR4 6771631226280730240
(RA 293.18203795 deg, Dec -22.65921631 deg, ICRS).

## Photometry of the event: `lightcurves/`

| File | Source | Retrieved | Notes |
|---|---|---|---|
| `nmw.txt` | NMW-TexasTech survey images, measured with VaST | 2026-09-12 | 16 unfiltered measurements: JD (UTC), magnitude on a V zero point, error. Not converted to standard V. The two discovery images (2026 April 5; clouds in the field, faulty flat-field frame) are not among them. |
| `export.csv` | ASAS-SN Sky Patrol, https://asas-sn.osu.edu/sky-patrol/ | 2026-09-12 | g band, nine cameras |
| `atlas.txt` | ATLAS forced photometry server, https://fallingstar-data.com/forcedphot/ | 2026-09-10 | cyan (c) and orange (o) fluxes at the position above |

Please cite Shappee et al. (2014) and Kochanek et al. (2017) for ASAS-SN, and Tonry et al. (2018), Smith et al.
(2020) and Shingles et al. (2021) for ATLAS.

## SOAR: `image_and_spectrum/`

Observed with the Goodman spectrograph on the 4.1-m SOAR telescope on 2026 April 24 and reduced by hand with IRAF.

| File | Content |
|---|---|
| `tcpj1932.fits` | extracted spectrum (600 s exposure), wavelength-calibrated, not flux-calibrated |
| `0095.tr.fits` | 6 s acquisition image |
| `0095_tr_cutout.fits`, `0095_tr_cutout_platesolved.fits` | cutout of the acquisition image around J1932, without and with an astrometric solution |

`plot_spectrum.py` redraws Figure 2 of the paper from `tcpj1932.fits` (`figures/J1932_spectrum_redrawn.pdf`);
`figures/J1932_spectrum.pdf` is the figure as first drawn.

## Gaia DR4 epoch data: `gaia_epoch_images/downloads/`

Retrieved on 2026 December 7 from the Gaia DataLink server,
`https://gea.esac.esa.int/data-server/data?RETRIEVAL_TYPE=<product>&ID=<source_id>&RELEASE=Gaia+DR4&FORMAT=CSV`.

| Directory | Sources | Products |
|---|---|---|
| `target/` | J1932 | EPOCH_IMAGE, EPOCH_ASTROMETRY, EPOCH_PHOTOMETRY, EPOCH_PHOTOMETRY_CCD |
| `reference_stars/` | 21 single stars with G = 14.1-15.9 within 3.9 arcmin of J1932 | EPOCH_IMAGE, EPOCH_ASTROMETRY |
| `control_pair/` | the 0.14 arcsec pair Gaia DR4 389636619892245248 | EPOCH_IMAGE, EPOCH_ASTROMETRY, EPOCH_PHOTOMETRY, EPOCH_PHOTOMETRY_CCD; also its row of the Gaia DR4 source catalog, `gaia_source_389636619892245248.csv`, retrieved on 2026 December 16 from `https://gea.esac.esa.int/tap-server/tap/sync` with the query `SELECT * FROM gaiadr4.gaia_source WHERE source_id = 389636619892245248` |
| `control_pair_reference_stars/` | 16 stars near the control pair | EPOCH_IMAGE |
| `gost/` | J1932 | transit predictions of the Gaia Observation Forecast Tool, https://gaia.esac.esa.int/gost/: `gost_transits.csv` (86 transits to 2019 November) and `gost_full_mission.csv` (165 transits, 2014-07-26 to 2025-01-15, retrieved 2026-12-07 by posting the position to the form of the tool) |

## Gaia microlensing catalogs: `gaia_microlensing_catalogs/`

- `dr4_vari_microlensing_all.csv` and the files in `tap/`: queries of the Gaia archive
  (`https://gea.esac.esa.int/tap-server/tap/sync`) made on 2026 December 6. Each `.csv` has its query (`.adql`)
  and a retrieval record (`.retrieval.txt`) next to it.
- `wyrzykowski2023_tableD1.tsv`: Table D.1 of Wyrzykowski et al. (2023, A&A 674, A23) from VizieR, J/A+A/674/A23.
- `ancillary/GaiaDR4_microlensing_events.csv`: ancillary table of arXiv:2612.04044 with the event names.
- `epoch/`: Gaia DR3 and DR4 epoch photometry (DataLink) of J1932 and of the catalog events whose brightest
  measurements were checked.
- `gaia_dr3_only_crosscheck.csv`: the 117 candidates listed only in DR3, with their first ground-based name in
  Table E.1 of Wyrzykowski et al. (2023).

## Catalog data for the blending check: `blending_inputs/`

Answers of catalog services saved on 2026 December 6, one directory per request, each with the request
(`request.json`) and the answer (`result.csv`, or `result.xml` for the filter curves): Gaia DR3 and DR4 (ESA archive and the ARI Heidelberg mirror),
Gaia DR3 synthetic photometry, Pan-STARRS1 (MAST), DELVE DR2 and NSC DR2 (NOIRLab), VHS (ESO), and the ATLAS and
Gaia filter curves (SVO Filter Profile Service).

## Inputs of the main-sequence estimate: `model/mass_estimate_v2/inputs/`

Gaia DR3 and DR4 rows of J1932, Gaia DR4 stars within 1 deg, the Gaia DR4 total-extinction map value, the
Schlegel et al. dust-map value from IRSA, the Gaia extinction coefficients (`Fitz19_DR4_MainSequence.csv`, ESA),
and the table of dwarf colors and masses of Pecaut & Mamajek (2013), `EEM_dwarf_UBVIJHK_colors_Teff.txt`,
from https://www.pas.rochester.edu/~emamajek/EEM_dwarf_UBVIJHK_colors_Teff.txt.

## Archival photometry: `archival_photometry/`

Saved on 2026 December 6. Each directory in `dl/` holds one answer (`body`) and its address (`url.txt`):
Pan-STARRS1 DR2 (MAST), ZTF DR24 (IRSA), NEOWISE (IRSA), ASAS-SN, the ALeRCE, ANTARES and Fink brokers, GALEX
and TESS (MAST). For the requests sent by POST (NEOWISE, GALEX, TESS) `url.txt` gives only the service address.
`ztf_image_inventory/` lists the ZTF images of the field; `extended_asas_sn.csv` is the ASAS-SN Sky Patrol
lightcurve from 2014. The five ZTF alert magnitudes of 2026 March (`dl/alerce_detections/`) and the median r
magnitude of the ZTF DR24 lightcurve (`dl/ztf_dr24/`) are also drawn in Figure 1; they are not fitted. `out/fit_replay/fit_results.json` is the result of an independent repetition of the
lightcurve fit, which `verify_archival.py` compares with `model/fit_results.json`.

## Survey logs: `survey_rate/`

Extract of the NMW-TexasTech survey logs frozen on 2026 December 6, covering 2025 December 23 to 2026
December 6.

| File | Content |
|---|---|
| `visits.csv.gz` | 59,247 pairs of images: time (days from 2025 December 23, UTC), field, camera, detection limit |
| `reference_pairs.csv.gz` | the same pairs with the times and detection limits of the reference and new images |
| `footprints.npz` | measured sky outline of every field and camera |
| `injection_recovery.csv` | recovery of artificial stars in two fields |

## Libraries that are not stored

- MILES stellar library v9.1 (Falcon-Barroso et al. 2011), fetched by `classify_soar_spectrum.py` from
  https://research.iac.es/proyecto/miles/ together with the stellar-parameter tables it uses from VizieR.
- Pickles (1998) spectra, needed by `atlas_colors/atlas_dwarf_colors.py`, from
  https://ssb.stsci.edu/trds/grid/pickles/dat_uvk/. This script does not fetch them: download the directory and the
  two ATLAS filter curves by hand and pass them as arguments (see `atlas_colors/README.md`).

## Acknowledgment of the Gaia data

This work has made use of data from the European Space Agency (ESA) mission Gaia
(https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC,
https://www.cosmos.esa.int/web/gaia/dpac/consortium).
