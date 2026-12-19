#!/usr/bin/env bash
# Re-run the analysis of the J1932 microlensing paper from the input data in this repository.
#
#   ./run_all.sh            everything except the steps marked "slow" and the spectral classification
#   ./run_all.sh slow       also the slow Gaia control runs (about one hour on one core)
#   ./run_all.sh spectrum   also the spectral classification (downloads the MILES library, 15 MB)
#   ./run_all.sh inject     also the end-to-end injection test of the Gaia analysis (about 3 CPU-hours)
#   ./run_all.sh slow spectrum inject
#
# Set PYTHON to choose the interpreter (default: python3).  The outputs replace the saved ones in
# model/, gaia_epoch_images/out/, gaia_microlensing_catalogs/, survey_rate/, archival_photometry/ and
# figures/, so "git diff --stat" afterwards shows what changed.  The last step, derived_quantities.py,
# compares the results with the numbers quoted in the paper.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
SLOW=no; SPECTRUM=no; INJECT=no
for arg in "$@"; do
    case "$arg" in
        slow) SLOW=yes ;;
        spectrum) SPECTRUM=yes ;;
        inject) INJECT=yes ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done
step() { printf '\n=== %s ===\n' "$1"; }

step "1. Lightcurve fit (Section 3.1, Figure 1)"
$PY fit_microlensing.py --bootstrap 300 --higher-order
$PY check_model_sensitivity.py

step "2. Blending and parallax checks (Section 3.1); which of the two stars was magnified (Section 4.2)"
$PY check_blending.py --download-dir blending_inputs --cached-only
$PY check_parallax_diagnostics.py
$PY check_source_star.py

step "3. Main-sequence estimate for the lens (Section 4.3)"
$PY estimate_lens_mass.py          # earlier version; its output is an input of the next script
$PY estimate_lens_mass_v2.py

if [ "$SPECTRUM" = yes ]; then
    step "4. Spectral classification (Section 3.2)"
    $PY classify_soar_spectrum.py
else
    step "4. Spectral classification skipped (run with 'spectrum')"
fi

step "5. Gaia DR4 epoch images (Sections 2.3 and 3.3, Figure 3)"
G=gaia_epoch_images
$PY $G/scripts/taskA_match.py $G/downloads/target/EPOCH_PHOTOMETRY.csv $G/downloads/gost/gost_transits.csv \
    $G/downloads/target/EPOCH_ASTROMETRY.csv $G/downloads/target/EPOCH_PHOTOMETRY_CCD.csv $G/out/taskA_transits.csv
$PY $G/scripts/taskA_trend.py $G/out/taskA_transits.csv
$PY $G/scripts/img_fit_target.py $G/out/imfit_allrow 0 0.5
if [ "$SLOW" = yes ]; then
    $PY $G/scripts/img_controls.py $G/out/ctl
    $PY $G/scripts/controls_report.py $G/out/ctl
    $PY $G/scripts/img_fit_variants.py q $G/out/imfit_allrow_windows.csv $G/out/ctl_lsf_tables.npz $G/out/var_q.csv 0.44 0.47 0.5 0.53 0.56
    $PY $G/scripts/img_fit_variants.py half $G/out/imfit_allrow_windows.csv $G/out/ctl_lsf_tables.npz $G/out/var_half.csv
    $PY $G/scripts/img_fit_variants.py row $G/out/imfit_allrow_windows.csv $G/out/ctl_lsf_tables.npz $G/out/var_row.csv
    $PY $G/scripts/img_fit_strips.py $G/out/imfit_allrow_windows.csv $G/out/var_strips_halves.csv halves
    $PY $G/scripts/img_fit_strips.py $G/out/imfit_allrow_windows.csv $G/out/var_strips_pairs.csv pairs
    $PY $G/scripts/pair_pipeline.py $G/downloads/control_pair/EPOCH_IMAGE_389636619892245248.csv \
        $G/downloads/control_pair/EPOCH_ASTROMETRY_389636619892245248.csv $G/downloads/control_pair_reference_stars \
        $G/out/control1 > $G/out/control1.log
else
    echo "slow control runs skipped (injections, variants, control pair); using the saved tables in $G/out/"
fi
if [ "$INJECT" = yes ]; then
    $PY $G/scripts/inject_run.py --seed 1932 --realizations 20 --workers 9
    $PY $G/scripts/inject_analyze.py --seed 1932 --realizations 20
else
    echo "injection test skipped; its saved results are in $G/INJECTION_TEST.md"
fi
$PY $G/scripts/relmotion.py $G/out/imfit_allrow_windows.csv 1.5 40
$PY $G/scripts/transit_table.py $G/out/imfit_allrow_windows.csv $G/out/transit_separations.csv
$PY $G/scripts/forecast_full_mission.py
$PY $G/scripts/variants_fit.py $G/out/imfit_allrow_windows.csv $G/out/var_q.csv $G/out/var_half.csv $G/out/var_row.csv \
    $G/out/var_strips_halves.csv $G/out/var_strips_pairs.csv
$PY $G/scripts/control_slope.py $G/out/control1_windows.csv $G/out/imfit_allrow_windows.csv
$PY $G/scripts/orientation_check.py $G/downloads/target/EPOCH_ASTROMETRY.csv $G/out/imfit_allrow_windows.csv
$PY $G/scripts/make_fig_gaia_pair.py

step "6. Gaia DR3 and DR4 microlensing catalogs (Section 4.1, Figure 4)"
$PY gaia_microlensing_catalogs/build_comparison.py
$PY gaia_microlensing_catalogs/plot_gaia_comparison_dr3dr4.py

step "7. Survey exposure and event rate (Section 4.4)"
$PY survey_rate/control_time.py > survey_rate/control_time_results.json
$PY survey_rate/verify_exposure.py > survey_rate/verification.txt
cat survey_rate/verification.txt

step "8. Archival photometry (Section 2.1)"
$PY archival_photometry/scripts/verify_archival.py
$PY archival_photometry/scripts/verify_asas_excursions.py

step "9. Figures"
cp model/model_lightcurve.pdf figures/model_lightcurve.pdf
cp model/model_lightcurve_without_ZTF.pdf figures/model_lightcurve_without_ZTF.pdf
$PY plot_spectrum.py               # Figure 2 redrawn: figures/J1932_spectrum_redrawn.pdf
ls -l figures

step "10. Numbers quoted in the paper"
$PY derived_quantities.py
