#!/usr/bin/env python3
"""Rebuild the Gaia comparison from the archived TAP and DataLink snapshots."""
import argparse
import csv
import io
import json
import math
import sys
from pathlib import Path
from zipfile import ZipFile

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord, search_around_sky
from astropy.time import Time

DATA = Path(__file__).resolve().parent          # gaia_microlensing_catalogs/
ANALYSIS = DATA.parent                          # repository root
TABLE_D1 = DATA / "wyrzykowski2023_tableD1.tsv"
FIT_RESULTS = ANALYSIS / "model/fit_results.json"
SOURCE_ID = "6771631226280730240"
SOAR_EPOCH = 2026.3104
SOAR = SkyCoord("19:32:43.686", "-22:39:33.29", unit=(u.hourangle, u.deg))
CONE_RADIUS = 13.8
BASELINE_THRESHOLDS = (15.486, 15.466)
# Inclusive observing date ranges in Gaia's BJD(TCB)-2455197.5 day convention.
# At either edge the cut is only approximate. The qualifying peaks are
# hundreds of days from the start and end dates.
WINDOW = {"DR3": (1666.0, 2705.0), "DR4": (1666.0, 3672.0)}
MIN_U0 = 0.01
MAX_PEAK_EXTRAPOLATION_MAG = 1.0
PIVOTS_ANGSTROM = {"ATLAS c": 5287.7230950733, "ATLAS o": 6750.1519554162,
                   "Gaia DR3 G": 6217.590403249, "Gaia DR4 G": 6213.7}
LMC = SkyCoord(280.47, -32.89, unit=u.deg, frame="galactic")
SMC = SkyCoord(302.80, -44.30, unit=u.deg, frame="galactic")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def read_table_d1():
    lines = [line for line in TABLE_D1.read_text().splitlines()
             if line.strip() and not line.startswith("#")]
    return list(csv.DictReader([lines[0], *lines[3:]], delimiter="\t"))


def indexed(rows, key="source_id"):
    result = {row[key].strip(): row for row in rows}
    assert len(result) == len(rows), f"Duplicate {key}"
    return result


def number(value):
    if value is None or not str(value).strip():
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def numeric(row, keys):
    return {key: number(row.get(key)) for key in keys.split()}


def is_true(flag):
    return flag in ("true", "True", "1")


def coordinate(row):
    return SkyCoord(float(row["ra"]), float(row["dec"]), unit=u.deg)


def coordinates(rows, ra="ra", dec="dec"):
    return SkyCoord([float(row[ra]) for row in rows],
                    [float(row[dec]) for row in rows], unit=u.deg)


def propagate(positions, pmra, pmdec, years):
    # pmra is mu_alpha cos(delta). The offsets follow a great circle.
    return positions.directional_offset_by(
        np.arctan2(pmra, pmdec) * u.rad, np.hypot(pmra, pmdec) * years * u.mas
    )


def propagate_rows(rows, epoch):
    return propagate(coordinates(rows),
                     np.array([float(row["pmra"] or 0) for row in rows]),
                     np.array([float(row["pmdec"] or 0) for row in rows]),
                     epoch - np.array([float(row["ref_epoch"]) for row in rows]))


def crossmatch(d1, astro3, astro4, neighbours):
    ids3, ids4 = sorted(d1), sorted(astro4)
    pos3 = coordinates([astro3[sid] for sid in ids3])
    pos_d1 = coordinates([d1[sid] for sid in ids3], "RAJ2000", "DEJ2000")
    raw4 = coordinates([astro4[sid] for sid in ids4])
    pos4 = propagate_rows([astro4[sid] for sid in ids4], 2016.0)

    def position_pairs(positions):
        i3, i4, _, _ = search_around_sky(positions, pos4, 1.0 * u.arcsec)
        return {(ids3[i], ids4[j]) for i, j in zip(i3, i4)}

    pairs = position_pairs(pos3)
    assert pairs == position_pairs(pos_d1), "Table D.1 and TAP positions give different links"
    assert len(pairs) == len({i for i, _ in pairs}) == len({j for _, j in pairs})
    id_pairs = {(sid, sid) for sid in d1.keys() & astro4.keys()}
    assert id_pairs <= pairs
    pair_neighbours = {(r["dr3_source_id"], r["source_id"]): r for r in neighbours
                       if r["source_id"] in astro4}
    probable_pairs = {pair for pair, row in pair_neighbours.items()
                      if is_true(row["probable_match"])}
    assert pairs - id_pairs <= probable_pairs
    assert {pair for pair in probable_pairs if pair[0] != pair[1]} == pairs - id_pairs

    index3 = {sid: i for i, sid in enumerate(ids3)}
    index4 = {sid: i for i, sid in enumerate(ids4)}
    result = []
    for sid3, sid4 in sorted(pairs):
        i, j = index3[sid3], index4[sid4]
        neighbour = pair_neighbours.get((sid3, sid4), {})
        result.append({
            "dr3_source_id": sid3, "dr4_source_id": sid4,
            "match_method": "source_id" if sid3 == sid4 else "position",
            "sep_arcsec_J2016": float(pos3[i].separation(pos4[j]).arcsec),
            "sep_arcsec_tabled1_J2016": float(pos_d1[i].separation(pos4[j]).arcsec),
            "sep_arcsec_unpropagated": float(pos3[i].separation(raw4[j]).arcsec),
            "neighbourhood_sep_mas": number(neighbour.get("angular_distance")),
            "neighbourhood_probable_match": is_true(neighbour.get("probable_match")),
            "neighbourhood_proper_motion_propagation": is_true(neighbour.get("proper_motion_propagation")),
        })
    _, nearest_sep, _ = pos3.match_to_catalog_sky(pos4)
    matched3 = {s3 for s3, _ in pairs}
    unmatched = [float(nearest_sep[i].arcsec) for i, sid in enumerate(ids3) if sid not in matched3]
    diagnostics = {
        "same_source_id": len(id_pairs),
        "changed_source_id": len(pairs - id_pairs),
        "position_pairs_within_1_arcsec": len(pairs),
        "matches_using_tabled1_positions": len(position_pairs(pos_d1)),
        "closest_unmatched_DR3_to_any_DR4_event_arcsec": min(unmatched),
        "max_same_id_sep_arcsec_J2016": max(r["sep_arcsec_J2016"] for r in result
                                             if r["match_method"] == "source_id"),
        "max_tabled1_to_dr3_tap_position_sep_arcsec": float(max(pos_d1.separation(pos3).arcsec)),
        "changed_ids": [r for r in result if r["match_method"] == "position"],
    }
    return result, diagnostics


def j1932_astrometry(tap):
    dr3 = indexed(read_csv(tap / "j_dr3_gs.csv"))[SOURCE_ID]
    dr4 = indexed(read_csv(tap / "j_dr4_gs.csv"))[SOURCE_ID]
    fields = ("ref_epoch ra ra_error dec dec_error l b phot_g_mean_mag bp_rp parallax parallax_error "
              "pmra pmra_error pmdec pmdec_error pmra_pmdec_corr ruwe radial_velocity radial_velocity_error")
    j3, j4 = (numeric(row, fields) for row in (dr3, dr4))
    flags = indexed(read_csv(tap / "j_dr4_asf.csv"))[SOURCE_ID]
    for measurements, row, source_flags in ((j3, dr3, dr3), (j4, dr4, flags)):
        measurements.update(source_id=SOURCE_ID, phot_variable_flag=row["phot_variable_flag"],
                            non_single_star=int(source_flags["non_single_star"]),
                            visibility_periods_used=int(row["visibility_periods_used"]))
    j4.update(numeric(dr4, "tentative_parallax_bias astrometric_params "
                     "astrometric_excess_noise phot_variable_score"))
    j4["has_epoch_astrometry"] = is_true(flags["has_epoch_astrometry"])
    j4["has_epoch_photometry"] = is_true(flags["has_epoch_photometry"])
    j4["phot_variable_best_class"] = flags["phot_variable_best_class"] or None
    j4["sea_env_flag"] = int(flags["sea_env_flag"])
    j4["parallax_minus_tentative_bias_mas"] = j4["parallax"] - j4["tentative_parallax_bias"]

    sky = coordinate(dr4)
    propagated = propagate(sky, j4["pmra"], j4["pmdec"], SOAR_EPOCH - j4["ref_epoch"])
    east, north = SOAR.spherical_offsets_to(propagated)
    position = {"l_astropy_deg": float(sky.galactic.l.deg), "b_astropy_deg": float(sky.galactic.b.deg),
                "soar_ra_deg": float(SOAR.ra.deg), "soar_dec_deg": float(SOAR.dec.deg),
                "epoch_jyear": SOAR_EPOCH, "ra_deg": float(propagated.ra.deg),
                "dec_deg": float(propagated.dec.deg),
                "separation_from_SOAR_arcsec": float(propagated.separation(SOAR).arcsec),
                "offset_east_from_SOAR_mas": float(east.mas),
                "offset_north_from_SOAR_mas": float(north.mas)}

    delta = np.array([j4[key] - j3[key] for key in ("pmra", "pmdec")])
    covariance = np.zeros((2, 2))
    for row in (j3, j4):
        era, edec = row["pmra_error"], row["pmdec_error"]
        cov = era * edec * row["pmra_pmdec_corr"]
        covariance += [[era**2, cov], [cov, edec**2]]
    delta_error = np.sqrt(np.diag(covariance))
    pm = {"DR4_minus_DR3_mas_per_year": delta.tolist(),
          "delta_norm_mas_per_year": float(np.linalg.norm(delta)),
          "quadrature_errors_mas_per_year": delta_error.tolist(),
          "component_formal_sigma": (delta / delta_error).tolist(),
          "formal_joint_mahalanobis": math.sqrt(delta @ np.linalg.solve(covariance, delta)),
          "summed_within_release_covariance": covariance.tolist()}

    details = indexed(read_csv(tap / "j1932_all_source_details.csv"))
    cones = {}
    for table, filename in (("gaia_source", "j_dr4_cone_gs.csv"),
                            ("all_source_astrometry", "j1932_all_source_cone.csv")):
        entries = []
        for row in read_csv(tap / filename):
            sid = row["source_id"]
            if sid == SOURCE_ID:
                continue
            entry = {"source_id": sid,
                     "separation_arcsec": float(sky.separation(coordinate(row)).arcsec),
                     "in_gaia_source": table == "gaia_source" or is_true(row["in_gaia_source"])}
            entry.update(numeric(row, "ra dec ref_epoch raw_g_mean_mag phot_g_mean_mag"))
            entry.update(numeric(details.get(sid, {}), "astrometric_params visibility_periods_used"))
            entries.append(entry)
        entries.sort(key=lambda row: row["separation_arcsec"])
        cones[table] = {"other_entries_in_query": len(entries), "nearest": entries[0],
                        "other_entries_within_13p8_arcsec": [
                            row for row in entries if row["separation_arcsec"] <= CONE_RADIUS]}
    faint_entries = cones["all_source_astrometry"]["other_entries_within_13p8_arcsec"]
    cones["approx_neighbour_flux_relative_to_J1932_DR4_G"] = sum(
        10**(-0.4 * (r["raw_g_mean_mag"] - j4["phot_g_mean_mag"])) for r in faint_entries
    )
    return {"DR3": j3, "DR4": j4, "position": position, "proper_motion_difference": pm, "cone": cones}


def target_peak():
    fit = json.loads(FIT_RESULTS.read_text(encoding="utf-8"))["fit"]
    fs_c = fit["datasets"]["ATLAS c 02a"]["source_fraction"]
    fs_o = fit["datasets"]["ATLAS o 02a"]["source_fraction"]
    amax = 10.17
    peak = {"source_fraction_c02a": fs_c, "source_fraction_o02a": fs_o,
            "pivot_angstrom": PIVOTS_ANGSTROM, "Amax_used": amax, "Amax_fit": fit["Amax_PSPL"]}
    for release in ("DR3", "DR4"):
        weight = ((PIVOTS_ANGSTROM[f"Gaia {release} G"] - PIVOTS_ANGSTROM["ATLAS c"]) /
                  (PIVOTS_ANGSTROM["ATLAS o"] - PIVOTS_ANGSTROM["ATLAS c"]))
        fs_g = fs_c + weight * (fs_o - fs_c)
        peak[f"{release}_source_fraction_G_proxy"] = fs_g
        peak[f"{release}_brightening_G_mag"] = 2.5 * math.log10(fs_g * amax + 1 - fs_g)
    return peak


def magnification(u_value):
    return (u_value**2 + 2) / (u_value * math.sqrt(u_value**2 + 4))


def model_magnitude(baseline, fs, u_value):
    return baseline - 2.5 * math.log10(1 + fs * (magnification(u_value) - 1))


def evaluate_models(model, observed, release):
    result = {}
    for level in (0, 1):
        prefix = f"paczynski{level}_"
        p = {k: number(model[prefix + k]) for k in ("g0", "u0", "u0_error", "te", "tmax", "chi2_dof")}
        p["fs"] = 1.0 if level == 0 else number(model[prefix + "fs_g"])
        u0, fs, tmax = p["u0"], p["fs"], p["tmax"]
        # Keep the raw algebraic peak in the audit even when it fails the screen.
        p["peak"] = (model_magnitude(p["g0"], fs, abs(u0))
                     if p["g0"] is not None and u0 and fs is not None and 0 < fs <= 1 else None)
        p["passes_screen"] = (
            p["peak"] is not None and p["te"] is not None and p["te"] > 0
            and abs(u0) >= MIN_U0 and p["u0_error"] is not None and 0 < p["u0_error"] < abs(u0)
            and tmax is not None and WINDOW[release][0] <= tmax <= WINDOW[release][1]
            and p["peak"] >= observed - MAX_PEAK_EXTRAPOLATION_MAG
        )
        result[f"L{level}"] = p
    return result


def catalogue(ml, astro, summary, names, release, d1=None):
    assert ml.keys() == astro.keys() == summary.keys() == names.keys()
    events = {}
    for sid, row in ml.items():
        obs = float(summary[sid]["min_mag_g_fov"])
        a = astro[sid]
        fields = numeric(a, "ra dec ref_epoch l b pmra pmdec")
        if d1 is not None:
            fields.update(l=float(d1[sid]["GLON"]), b=float(d1[sid]["GLAT"]))
        event = {"source_id": sid, "name": names[sid], "release": release, **fields,
                 "baseline_G": float(row["paczynski0_g0"]), "G_observed_min": obs,
                 "num_selected_g_fov": int(summary[sid]["num_selected_g_fov"]),
                 "Gmag_tabled1": float(d1[sid]["Gmag"]) if d1 is not None else None,
                 "models": evaluate_models(row, obs, release)}
        events[sid] = event
    return events


def merge_catalogues(dr3, dr4, matches):
    to_dr3 = {row["dr4_source_id"]: row["dr3_source_id"] for row in matches}
    both3 = set(to_dr3.values())
    union = []
    for sid4, event in dr4.items():
        sid3 = to_dr3.get(sid4)
        union.append(dict(event, membership="DR3+DR4" if sid3 else "DR4 only",
                          dr3_source_id=sid3, dr4_source_id=sid4,
                          dr3_name=dr3[sid3]["name"] if sid3 else None,
                          dr4_name=event["name"],
                          Gmag_tabled1=dr3[sid3]["Gmag_tabled1"] if sid3 else None,
                          alternate_G_observed_min=dr3[sid3]["G_observed_min"] if sid3 else None))
    for sid3 in dr3.keys() - both3:
        event = dr3[sid3]
        union.append(dict(event, membership="DR3 only", dr3_source_id=sid3,
                          dr4_source_id=None, dr3_name=event["name"], dr4_name=None,
                          alternate_G_observed_min=None))
    return sorted(union, key=lambda event: (event["baseline_G"], event["source_id"]))


def baseline_counts(samples, abs_b, j1932):
    result = {}
    for release, events in samples.items():
        bright_counts = {}
        for g in [*BASELINE_THRESHOLDS, j1932["DR4"]["phot_g_mean_mag"], j1932["DR3"]["phot_g_mean_mag"]]:
            bright = [e for e in events if e["baseline_G"] < g]
            bright_counts[str(g)] = {
                "brighter": len(bright),
                "both_brighter_and_high_latitude": sum(abs(e["b"]) >= abs_b for e in bright),
                "brighter_using_tabled1_where_selected": sum(
                    (e["Gmag_tabled1"] if e["release"] == "DR3" else e["baseline_G"]) < g for e in events
                ),
            }
        result[release] = {"total": len(events),
                           "latitude_at_least_J1932": sum(abs(e["b"]) >= abs_b for e in events),
                           "latitude_at_least_18p83": sum(abs(e["b"]) >= 18.83 for e in events),
                           "brightness_thresholds": bright_counts}
    return result


def high_latitude(union):
    result = []
    for event in union:
        if abs(event["b"]) < 18.83:
            continue
        location = SkyCoord(event["l"], event["b"], unit=u.deg, frame="galactic")
        info = {key: event[key] for key in ("name", "membership", "dr3_source_id", "dr4_source_id",
                                          "l", "b", "baseline_G", "Gmag_tabled1", "G_observed_min")}
        result.append(dict(info, separation_LMC_deg=float(location.separation(LMC).deg),
                           separation_SMC_deg=float(location.separation(SMC).deg)))
    return result


def preferred_model(event):
    for level in ("L1", "L0"):
        model = event["models"][level]
        if model["passes_screen"]:
            return level, model
    return None, None


def peak_comparison(events, threshold):
    observed, model_only = [], []
    for e in events:
        result = {k: e[k] for k in ("name", "source_id", "release", "b", "baseline_G", "G_observed_min")}
        result["membership"] = e.get("membership", e["release"])
        if e["G_observed_min"] < threshold:
            observed.append(result)
            continue
        level, p = preferred_model(e)
        if p is not None and p["peak"] < threshold:
            model_only.append(dict(result, fitted_model=level, G_model_peak=p["peak"],
                                   G_model_baseline=p["g0"], u0=p["u0"], u0_error=p["u0_error"],
                                   fs=p["fs"], te=p["te"], tmax=p["tmax"], chi2_dof=p["chi2_dof"]))
    return {
        "J1932_peak_G": threshold,
        "observed_brighter": sorted(observed, key=lambda r: r["G_observed_min"]),
        "model_only_brighter": sorted(model_only, key=lambda r: r["G_model_peak"]),
        "n_observed_brighter": len(observed),
        "n_model_only_brighter": len(model_only),
        "max_abs_b_observed_deg": max(abs(r["b"]) for r in observed),
        "max_abs_b_observed_or_model_deg": max(abs(r["b"]) for r in observed + model_only),
        "n_observed_brighter_either_release_minimum": sum(
            min(e["G_observed_min"], e.get("alternate_G_observed_min") or math.inf) < threshold
            for e in events),
        "n_L0_abs_u0_below_cut": sum(abs(e["models"]["L0"]["u0"] or 0) < MIN_U0 for e in events),
        "n_L1_abs_u0_below_cut": sum(abs(e["models"]["L1"]["u0"] or 0) < MIN_U0 for e in events),
    }


def target_epoch_photometry(data):
    observations = read_csv(data)
    assert observations and all(row["source_id"] == SOURCE_ID for row in observations)
    g_epochs = [(float(row["g_obs_time"]), float(row["g_mag"]))
                for row in observations if row["g_mag"]]
    times, mags = np.array(g_epochs).T
    first, last = Time(2455197.5 + np.array([min(times), max(times)]), format="jd",
                       scale="tcb").isot
    return {"n_finite_G_epochs": len(g_epochs), "first_G_epoch_iso_tcb": first,
            "last_G_epoch_iso_tcb": last, "brightest_G": float(mags.min()),
            "median_G": float(np.median(mags)), "faintest_G": float(mags.max())}


def threshold_sensitivity(union, thresholds):
    observed_mags = sorted(e["G_observed_min"] for e in union)
    rows = []
    for threshold in thresholds:
        summary = peak_comparison(union, threshold)
        n_brighter = summary["n_observed_brighter"]
        rows.append({
            "J1932_peak_G": threshold,
            "n_observed_brighter": n_brighter,
            "n_observed_brighter_using_either_release": summary["n_observed_brighter_either_release_minimum"],
            "max_abs_b_observed_deg": summary["max_abs_b_observed_deg"],
            "faintest_included_observed_G": observed_mags[n_brighter - 1],
            "brightest_excluded_observed_G": observed_mags[n_brighter],
            "n_screened_model_only_brighter": summary["n_model_only_brighter"],
            "screened_model_only_names": [row["name"] for row in summary["model_only_brighter"]],
        })
    return rows


def epoch_checks(epoch, comparisons):
    checks = {}
    for release, peak_summary in comparisons.items():
        if release not in ("DR3", "DR4"):
            continue
        for model in peak_summary["model_only_brighter"]:
            sid = model["source_id"]
            if release == "DR3":
                member = f"EPOCH_PHOTOMETRY_Gaia_DR3_{sid}.csv"
                with ZipFile(epoch / "dr3_peak_epoch.zip") as archive, archive.open(member) as data:
                    rows = list(csv.DictReader(io.TextIOWrapper(data, encoding="utf-8")))
                filtered = [row for row in rows if row["g_transit_mag"]
                            and not is_true(row["variability_flag_g_reject"])]
                g_col, t_col = "g_transit_mag", "g_transit_time"
                selection = "variability_flag_g_reject=false"
            else:
                photo = read_csv(epoch / f"dr4_epoch_{sid}.csv")
                g_col, t_col = "g_mag", "g_obs_time"
                filtered = [row for row in photo if row[g_col]]
                selection = "all finite G FoV epochs"
                flag_file = epoch / f"dr4_flags_{sid}.csv"
                if flag_file.is_file():
                    selected_transits = {row["transit_id"] for row in read_csv(flag_file)
                                         if "true" in row["g_rfov_ccd_used"].lower()}
                    filtered = [row for row in filtered if row["transit_id"] in selected_transits]
                    selection = "at least one g_rfov_ccd_used bit set"
            assert all(row["source_id"] == sid for row in filtered)
            times = np.array([float(row[t_col]) for row in filtered])
            mags = np.array([float(row[g_col]) for row in filtered])
            dt = times - model["tmax"]
            brightest = int(mags.argmin())
            fit_u = math.hypot(model["u0"], float(dt[brightest]) / model["te"])
            fit_mag = model_magnitude(model["G_model_baseline"], model["fs"], fit_u)
            checks[f"{release} {sid}"] = {
                "selection": selection, "n_G_epochs": len(filtered),
                "brightest_DataLink_G": float(mags[brightest]),
                "brightest_DataLink_epoch": float(times[brightest]),
                "G_model_at_brightest_DataLink_epoch": fit_mag,
                "G_DataLink_minus_vari_summary": float(mags[brightest]) - model["G_observed_min"],
                "tmax_bracket_before_days": float(-dt[dt < 0].max()) if any(dt < 0) else None,
                "tmax_bracket_after_days": float(dt[dt > 0].min()) if any(dt > 0) else None,
                "G_epochs_within_one_tE_of_tmax": int(sum(abs(dt) <= model["te"])),
            }
    return checks


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def flattened(event):
    row = {key: value for key, value in event.items() if key != "models"}
    for level, result in event["models"].items():
        row.update({f"{level}_{key}": value for key, value in result.items()})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--outdir", type=Path, default=DATA)
    parser.add_argument("--peak-thresholds", type=float, nargs=3,
                        metavar=("BRIGHT", "NOMINAL", "FAINT"),
                        default=(13.37268, 13.3999610, 13.43009),
                        help="J1932 peak G bootstrap endpoints and nominal from the blend analysis")
    args = parser.parse_args()
    data, research = args.data_dir, args.outdir
    tap = data / "tap"
    out = research
    out.mkdir(parents=True, exist_ok=True)

    d1 = indexed(read_table_d1(), "GaiaDR3")
    ml3 = indexed(read_csv(tap / "dr3_vari_microlensing_all_q.csv"))
    ml4 = indexed(read_csv(data / "dr4_vari_microlensing_all.csv"))
    a3 = indexed(read_csv(tap / "dr3gs_c0.csv"))
    v3 = indexed(read_csv(tap / "dr3vs_c0.csv"))
    a4 = indexed([row for p in sorted(tap.glob("dr4ml_asa_c*.csv")) for row in read_csv(p)])
    v4 = indexed([row for p in sorted(tap.glob("dr4ml_vs_c*.csv")) for row in read_csv(p)])
    flags4 = indexed([row for p in sorted(tap.glob("dr4ml_asf_c*.csv")) for row in read_csv(p)])
    ancillary = indexed(read_csv(data / "ancillary/GaiaDR4_microlensing_events.csv"))
    names3 = {sid: f"GaiaDR3-ULENS-{int(row['ID']):03d}" for sid, row in d1.items()}
    names4 = {sid: row["ulens_name"] for sid, row in ancillary.items()}
    assert len(d1) == len(ml3) == 363 and len(ml4) == 1360
    assert ml3.keys() == d1.keys() and ml4.keys() == ancillary.keys() == flags4.keys()
    assert all(is_true(row["has_epoch_photometry"]) for row in flags4.values())
    assert all(is_true(row["in_vari_microlensing"]) for row in v4.values())
    assert SOURCE_ID not in ml3 and SOURCE_ID not in ml4

    dr3 = catalogue(ml3, a3, v3, names3, "DR3", d1)
    dr4 = catalogue(ml4, a4, v4, names4, "DR4")
    d1_g_diff = [abs(e["baseline_G"] - e["Gmag_tabled1"]) for e in dr3.values()]
    assert all(round(e["baseline_G"], 2) == e["Gmag_tabled1"] for e in dr3.values())
    dr4_ancillary_delta = max(abs(float(ancillary[sid]["baseline_g_mag"]) - e["baseline_G"])
                              for sid, e in dr4.items())
    assert dr4_ancillary_delta < 1.1e-6

    matches, match_info = crossmatch(d1, a3, a4, read_csv(tap / "dr3nb_c0.csv"))
    union = merge_catalogues(dr3, dr4, matches)
    assert len(matches) == 246 and len(union) == 1477
    j1932 = j1932_astrometry(tap)
    abs_b = abs(j1932["position"]["b_astropy_deg"])
    j1932["abs_b_deg"] = abs_b
    j1932["DR4_epoch_photometry"] = target_epoch_photometry(data / "epoch/j1932_dr4_photometry.csv")
    j1932["peak"] = target_peak()
    peak = j1932["peak"]
    for release in ("DR3", "DR4"):
        peak[f"{release}_peak_G"] = j1932[release]["phot_g_mean_mag"] - peak[f"{release}_brightening_G_mag"]
    peak["peak_G_using_15p486"] = BASELINE_THRESHOLDS[0] - peak["DR4_brightening_G_mag"]
    peak["peak_G_using_15p466"] = BASELINE_THRESHOLDS[1] - peak["DR3_brightening_G_mag"]
    peak["DR4_peak_G_using_exact_Amax_fit"] = j1932["DR4"]["phot_g_mean_mag"] - 2.5 * math.log10(
        1 + peak["DR4_source_fraction_G_proxy"] * (peak["Amax_fit"] - 1))

    samples = {"DR3": list(dr3.values()), "DR4": list(dr4.values()), "union": union}
    stratified = baseline_counts(samples, abs_b, j1932)
    peaks = {release: peak_comparison(events, peak["DR4_peak_G"])
             for release, events in samples.items()}
    peaks["DR3_at_DR3_target_G"] = peak_comparison(samples["DR3"], peak["DR3_peak_G"])
    for sid in [e["source_id"] for e in peaks["DR3"]["model_only_brighter"] if e["source_id"] in dr4]:
        obs = dr4[sid]["G_observed_min"]
        _, model = preferred_model(dr4[sid])
        if obs >= peak["DR4_peak_G"] and (model is None or model["peak"] >= peak["DR4_peak_G"]):
            peaks.setdefault("DR3_model_only_but_fainter_in_DR4", {})[sid] = {
                "G_observed_min": dr4[sid]["G_observed_min"], "models": dr4[sid]["models"]}
    high_b = high_latitude(union)
    bright = [e for e in union if e["baseline_G"] < j1932["DR4"]["phot_g_mean_mag"]]
    next_faint = union[len(bright)]
    g4 = j1932["DR4"]["phot_g_mean_mag"]
    report = {
        "methods": {
            "baseline": "Published Level 0 Paczynski baseline G in each release. "
                        "TAP precision is used for DR3; Table D.1 Gmag is also retained.",
            "latitude": "DR3 Table D.1 and DR4 all_source_astrometry l and b; "
                        "J1932 transformed from its DR4 ICRS coordinates with Astropy.",
            "crossmatch": "Match exact IDs and sky positions within 1 arcsec after DR4 propagation "
                          "to J2016.0. Confirm changed IDs with probable matches in dr3_neighbourhood.",
            "union": "Use DR4 values for shared events.",
            "observed_peak": "Minimum magnitude of the selected G FoV time series in vari_summary.",
            "model_peak": "Screen Level 1, then Level 0 if Level 1 fails. Require a physical source fraction, "
                          "positive tE, abs(u0) >= 0.01, 0 < sigma(u0) < abs(u0), tmax within the release date "
                          "range, and a fitted peak no more than 1.0 mag brighter than the selected minimum.",
            "position_propagation": "Spherical tangent motion with catalogue pmra and pmdec, "
                                    "omitting annual parallax and radial perspective acceleration.",
            "proper_motion_difference": "Formal component errors assume independent releases. "
                                        "The joint distance includes the two within-release covariances.",
        },
        "catalogue_sizes": {"N_DR3": len(dr3), "N_DR4": len(dr4), "N_both": len(matches),
                            "N_union": len(union), "N_DR3_only": len(dr3) - len(matches),
                            "N_DR4_only": len(dr4) - len(matches)},
        "baseline_and_latitude_counts": stratified,
        "union_percent_brighter_than_DR4_target": 100 * len(bright) / len(union),
        "union_percent_at_least_target_latitude": 100 * sum(abs(e["b"]) >= abs_b for e in union) / len(union),
        "high_latitude_brightest_minus_target_G": high_b[0]["baseline_G"] - g4,
        "baseline_checks": {"max_abs_tabled1_Gmag_minus_tap_L0_G": max(d1_g_diff),
                            "DR3_tabled1_Gmag_equals_rounded_L0_n": len(d1),
                            "max_abs_DR4_L0_G_minus_ancillary_baseline_G": dr4_ancillary_delta,
                            "DR4_events_with_all_source_astrometry": len(a4),
                            "DR4_events_with_vari_summary": len(v4),
                            "DR4_events_with_epoch_photometry_flag": len(flags4),
                            "DR4_events_outside_gaia_source": [
                                sid for sid, row in a4.items() if not is_true(row["in_gaia_source"])]},
        "crossmatch": match_info,
        "closest_union_baselines_to_J1932": [
            {"name": event["name"], "source_id": event["source_id"], "G": event["baseline_G"]}
            for event in (bright[-1], next_faint)],
        "max_abs_b_among_union_baselines_brighter_than_J1932": max(abs(e["b"]) for e in bright),
        "high_latitude_events": high_b,
        "j1932": j1932,
        "peaks": peaks,
        "peak_epoch_checks": epoch_checks(data / "epoch", peaks),
        "peak_sensitivity": threshold_sensitivity(union, args.peak_thresholds),
        "citations": {
            "gaia_dr3_microlensing": "2023A&A...674A..23W",
            "gaia_dr4_microlensing": "2026arXiv261204044W",
            "gaia_mission": "2016A&A...595A...1G",
            "gaia_dr4_validation": "2026arXiv261202792F",
            "gaia_dr4_summary_arxiv": "2612.06191",
            "gaia_dr4_summary_ADS_bibcode": None,
            "gaia_dr4_summary_ADS_status": "No result in repeat ADS exact identifier and title searches "
                                           "through 2026-12-06 19:09:00 UTC.",
            "gaia_dr4_credit": "https://gea.esac.esa.int/archive/documentation/GDR4/"
                               "Miscellaneous/sec_credit_and_citation_instructions/",
        },
    }
    write_csv(out / "crossmatch.csv", matches)
    write_csv(out / "union_events.csv", [flattened(e) for e in union])
    write_csv(out / "high_latitude_events.csv", high_b)
    enriched = []
    for sid, event in dr4.items():
        cols = {k: event[k] for k in ("name", "ra", "dec", "ref_epoch", "l", "b", "pmra", "pmdec",
                                      "G_observed_min", "num_selected_g_fov")}
        level, model = preferred_model(event)
        enriched.append({"source_id": sid, **cols, "in_gaia_source": a4[sid]["in_gaia_source"],
                         "has_epoch_photometry": flags4[sid]["has_epoch_photometry"],
                         "screened_G_model_peak": model["peak"] if model is not None else None,
                         "screened_G_model_level": level,
                         **{k: value for k, value in ml4[sid].items() if k != "source_id"}})
    write_csv(out / "dr4_events.csv", enriched)
    (research / "gaia_union_comparison.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
