Gaia DR4 microlensing event catalogue
Online material accompanying the Gaia DR4 microlensing paper

File: GaiaDR4_microlensing_events.csv
Records: 1360 events; one header row followed by one row per event.
Format: UTF-8 comma-separated values, decimal point '.', CRLF line endings.

Column             Unit          Description
ulens_name         ---           Event name, GaiaDR4-ULENS-0001 to -1360.
source_id          ---           Gaia DR4 source identifier (integer identifier).
ra_hms             h:m:s         Right ascension at epoch J2017.5.
dec_dms            deg:arcmin:    Declination at epoch J2017.5, with explicit sign.
                   arcsec
galactic_l_deg     deg           Galactic longitude.
galactic_b_deg     deg           Galactic latitude.
baseline_g_mag     mag           Level 0 unblended-model baseline G magnitude
                                 (paczynski0_g0).

Events are ordered by increasing Level 0 baseline G magnitude, as in the
paper. The ULENS names identify the microlensing events, including the
source, lens and any unrelated blending light; they do not name the lenses
alone. This file provides the complete event-identification and coordinate
table sampled in Appendix A. Model parameters are supplied separately
through the Gaia DR4 Archive vari_microlensing table.

The data retain the precision of the paper's event catalogue. Treat source_id
as an identifier: import this column as text in spreadsheet software to
preserve all digits. No records or data fields are missing.

File: GaiaDR4_microlensing_mass_measurements.csv
Records: 192 selected events; one header row and one row per event.
Format: UTF-8 comma-separated values, decimal point '.', CRLF line endings.
Order: increasing ULENS event number, matching the event catalogue.

Column                          Unit    Description
ulens_name                      ---     Full GaiaDR4-ULENS event name.
source_id                       ---     Gaia DR4 source identifier.
lens_mass_median_msun           Msun    Posterior median lens mass.
lens_mass_error_minus_msun      Msun    Median mass minus its 16th percentile.
lens_mass_error_plus_msun       Msun    84th mass percentile minus its median.
lens_distance_median_kpc        kpc     Posterior median lens distance.
lens_distance_error_minus_kpc   kpc     Median distance minus 16th percentile.
lens_distance_error_plus_kpc    kpc     84th distance percentile minus median.
theta_e_mas                    mas     Level 3 angular Einstein radius.
theta_e_error_mas              mas     Formal uncertainty of theta_e_mas.
pi_e_median                    ---     Posterior median parallax amplitude.
pi_e_error_minus               ---     Median amplitude minus 16th percentile.
pi_e_error_plus                ---     84th amplitude percentile minus median.
source_parallax_mas            mas     Level 3 microlensing source parallax.
source_parallax_error_mas      mas     Formal uncertainty of source parallax.

Msun denotes solar masses. The parallax amplitude pi_e is dimensionless.
All error_minus and error_plus values are non-negative offsets from the median,
not signed errors or absolute percentile bounds. The 16th to 84th percentile
interval is the central 68% marginal posterior interval. The formal
theta_e_error_mas and source_parallax_error_mas are standard deviations,
rather than percentile offsets. The source parallax and its error are the
Level 3 paczynski3_varpi_source and paczynski3_varpi_source_error parameters,
not the standard five-parameter astrometric solution. Negative source
parallaxes are retained as measured.

The table contains the 192 events retained for mass inference after the
paper's astrometric and photometric reliability assessment, a Level 2
timescale above 40 days and microlensing-parallax signal-to-noise above 1.
Mass and distance posterior summaries use the paper's Level 2 photometric
and Level 3 astrometric parameters, with Gaussian parameter distributions.
The saved posterior summaries underlying the appendix dark-lens table are
retained at their original precision. No posterior sampling was repeated
for this export. ULENS names were joined by exact source identifier.

These are Gaia-only model-dependent estimates, subject to the limitations
discussed in the paper's lens-mass section. In particular, the microlensing
parallax can be weakly constrained. For some events, a formal parallax
component uncertainty is zero in the input fit; the supplied uncertainties
preserve the resulting posterior summaries.

All 192 records have masses, lens distances, angular Einstein radii,
microlensing-parallax amplitudes and source parallaxes with their
uncertainties. Import source_id as text to preserve all identifier digits.
