"""Survey exposure for explicitly specified microlensing templates and recovery laws."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from matplotlib.path import Path as Polygon
from scipy.spatial import cKDTree
from scipy.special import expit
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LENGTH_DAYS = 349.0  # 2025-12-23T00:00:00 through 2026-12-07T00:00:00 UTC.
EVENT = json.loads((ROOT / "model/fit_results.json").read_text())["fit"]
U0, TE = EVENT["u0"], EVENT["tE_days"]
FS = 0.635  # Transfer the measured ATLAS orange source fraction to unfiltered light.
PAIR_EFFICIENCY_14 = 0.90
PAIR_EFFICIENCY_13 = 0.95  # Separate bright-cut example in the companion note.
# Apply the heliocentric correction to the discovery midpoint JD_UTC=2461135.9395.
DISC_HJD = 2461135.9396953895


def flux_ratio(offset_days):
    u = np.hypot(U0, np.asarray(offset_days)/TE)
    amp = (u*u + 2) / (u*np.sqrt(u*u + 4))
    return 1 + FS*(amp-1)


def magnitude(base, offset_days):
    return base - 2.5*np.log10(flux_ratio(offset_days))


BRIGHT_BASE = 12.5 + 2.5*np.log10(flux_ratio(0))
DISC_BASE = 13.605 + 2.5*np.log10(flux_ratio(DISC_HJD-EVENT["t0_HJD_TDB"]))
NATIVE = EVENT["datasets"]["NMW"]
NATIVE_BASE = 16 - 2.5*np.log10(NATIVE["source_flux"] + NATIVE["blend_flux"])


def half_width(base, threshold, source_fraction=FS):
    """Time either side of maximum for which total magnitude passes threshold."""
    amp = 1 + (10**(0.4*(base-threshold))-1)/source_fraction
    amp = np.maximum(amp, 1 + 1e-12)
    u_sq = 2/(np.sqrt(amp*amp-1)*(amp+np.sqrt(amp*amp-1)))
    return TE*np.sqrt(np.maximum(0, u_sq-U0**2))


def unit_vectors(radec):
    ra, dec = np.deg2rad(radec).T
    return np.column_stack((np.cos(ra)*np.cos(dec), np.sin(ra)*np.cos(dec), np.sin(dec)))


def covered_points(edges, points, tree):
    edge = unit_vectors(edges)
    center = edge.mean(axis=0)
    center /= np.linalg.norm(center)
    east = np.array([-center[1], center[0], 0])
    east /= np.linalg.norm(east)
    axes = np.stack([east, np.cross(center, east)]).T
    polygon = Polygon((edge @ axes) / (edge @ center)[:,None])
    radius = np.max(np.linalg.norm(edge-center, axis=1)) + 0.0002
    candidates = np.asarray(tree.query_ball_point(center, radius), dtype=int)
    local = points[candidates]
    return candidates[polygon.contains_points((local @ axes)/(local @ center)[:,None])]


def recovery(m, field_limit, survey_case, shift):
    """Two measured Q1 curves, optionally translated with the search-pair depth."""
    # Numbers are from the survey's TTUQ1b1x1/detection_efficiency_plots.gnuplot.log.
    if survey_case == "boo":
        fmax, s, mid, width, anchor, original_limit = .998356,.00244094,15.1696,.0679551,10.76,15.5
    else:
        fmax, s, mid, width, anchor, original_limit = .974138,.00705181,14.3538,.137294,11.11,14.3
    equiv = m - (field_limit-original_limit) if shift else m
    crowding = fmax-s*np.maximum(0,equiv-anchor)**2
    return np.clip(crowding*expit((mid-equiv)/width),0,1)


def read_data():
    visits = defaultdict(list)
    start = datetime(2025,12,23)
    def as_day(s):
        return (datetime.fromisoformat(s)-start).total_seconds()/86400
    with gzip.open(HERE/"reference_pairs.csv.gz","rt") as stream:
        refs = {}
        for row in csv.DictReader(stream):
            key = row["log"].strip("./")
            refs[key] = [as_day(row[k]) for k in ["ref1_utc","ref2_utc","new1_utc","new2_utc"]]
    with gzip.open(HERE / "visits.csv.gz","rt") as stream:
        for row in csv.DictReader(stream):
            t, fid = float(row["day"]), int(row["footprint"])
            ref1,ref2,new1,new2 = refs.pop(row["log"])
            assert abs(new2-t) < .002 and new1 <= new2
            visits[fid].append((new2,float(row["limiting_magnitude"]),ref1,ref2,new1))
    assert not refs
    return np.load(HERE/"footprints.npz")["boundary"], {k: np.array(v) for k,v in visits.items()}


def hard_control(base, cut, dates, first, depths, peaks, variable_depth, source_fraction=FS):
    limits = np.minimum(cut,depths) if variable_depth else cut
    radius = half_width(base, limits, source_fraction)
    left = np.searchsorted(peaks, dates-radius)
    right = np.maximum(left,np.searchsorted(peaks, first+radius,side="right"))
    change = np.bincount(left,minlength=len(peaks)+1)-np.bincount(right,minlength=len(peaks)+1)
    return np.cumsum(change[:-1])


def impact_control(rows, peaks, impacts):
    """Recovery at 13 mag, at fixed baseline and uniformly distributed impact parameter."""
    amp_threshold = 1 + (10**(.4*(DISC_BASE - 13)) - 1)/FS
    u2 = 2/(np.sqrt(amp_threshold**2-1)*(amp_threshold+np.sqrt(amp_threshold**2-1)))
    max_offset = TE*np.sqrt(u2)
    left = np.searchsorted(peaks,rows[:,0]-max_offset)
    right = np.searchsorted(peaks,rows[:,4]+max_offset,side="right")
    counts = np.zeros(len(peaks),dtype=np.int16)
    for (second, _, _, _, first), lo, hi in zip(rows,left,right):
        if lo >= hi:
            continue
        worst = np.maximum(abs(second-peaks[lo:hi]),abs(first-peaks[lo:hi]))
        counts[lo:hi] += impacts[lo:hi]**2 + (worst/TE)**2 <= u2
    return counts


def soft_control(rows, peaks, base, use_references):
    # A quiescent reference and a >0.9 mag rise define eligible epochs in this
    # diagnostic. Real reference pairs, if supplied, use their mean modeled flux.
    duration = half_width(base,base-0.9)
    dates = rows[:,0]
    left = np.searchsorted(peaks, dates-duration)
    right = np.searchsorted(peaks, dates+duration,side="right")
    names = ["boo_fixed","vul_fixed","boo_depth","vul_depth"]
    if use_references:
        names += ["boo_ref","vul_ref"]
    log_miss = {name: np.zeros(len(peaks)) for name in names}
    for (t, limit, ref1, ref2, first), lo, hi in zip(rows,left,right):
        if lo == hi:
            continue
        ts = peaks[lo:hi]
        mag = np.maximum(magnitude(base, t-ts), magnitude(base, first-ts))
        # Instrumental maximum allowed candidate magnitude changed during 2026.
        cut = 14.5 if t < 88 else (15.0 if t < 188 else 15.5)
        eligible = (mag <= cut) & (base-mag > .9)
        if use_references and np.isfinite(ref1) and np.isfinite(ref2):
            ref_mag = base - 2.5*np.log10((flux_ratio(ref1-ts)+flux_ratio(ref2-ts))/2)
            ref_gate = eligible & (ref_mag-mag > .9)
        else:
            ref_gate = eligible
        for field in ["boo","vul"]:
            fixed = recovery(mag, limit, field, False)
            shifted = recovery(mag, limit, field, True)
            log_miss[field+"_fixed"][lo:hi] += np.log1p(-fixed*eligible)
            log_miss[field+"_depth"][lo:hi] += np.log1p(-shifted*eligible)
            if use_references:
                log_miss[field+"_ref"][lo:hi] += np.log1p(-shifted*ref_gate)
    return log_miss


def trial(exponent, seed, boundaries, visits, target=False):
    sample = qmc.Sobol(4,scramble=True,seed=seed).random_base2(exponent)
    ra, z = 2*np.pi*sample[:,0], 2*sample[:,1]-1
    r = np.sqrt(1-z*z)
    points = np.column_stack([r*np.cos(ra),r*np.sin(ra),z])
    peaks = LENGTH_DAYS*sample[:,2]
    if target:
        # For this sightline integrate on a regular one-dimensional grid instead.
        points = unit_vectors(np.array([[293.1820379,-22.6592163]]))
        peaks = (np.arange(2**exponent)+.5)*LENGTH_DAYS/2**exponent
    n = len(peaks)
    sort_step = np.argsort(peaks)
    peaks = peaks[sort_step]
    tree = cKDTree(points if target else points[sort_step])
    impacts = U0*sample[sort_step,3]
    at_13 = ("bright", "bright_depth", "disc13", "impact_population13")
    at_14 = ("disc14", "disc14_depth", "native14_depth")
    runs = {name: np.zeros(n, dtype=np.int16) for name in at_13 + at_14}
    log_miss = {}
    for fid, rows in visits.items():
        matched = covered_points(boundaries[fid],tree.data,tree)
        if not len(matched):
            continue
        ids = np.arange(n) if target else np.sort(matched)
        dates, depths = rows[:,:2].T
        local_t = peaks[ids]
        for name,base,cut,depth,fraction in [
            ("bright", BRIGHT_BASE, 13, False, FS), ("bright_depth", BRIGHT_BASE, 13, True, FS),
            ("disc13", DISC_BASE, 13, False, FS), ("disc14", DISC_BASE, 14, False, FS),
            ("disc14_depth", DISC_BASE, 14, True, FS),
            ("native14_depth", NATIVE_BASE, 14, True, NATIVE["source_fraction"]),
        ]:
            runs[name][ids] += hard_control(base, cut, dates, rows[:,4], depths, local_t, depth, fraction)
        runs["impact_population13"][ids] += impact_control(rows,local_t,impacts[ids])
        soft = soft_control(rows,local_t,DISC_BASE,True)
        for name,vals in soft.items():
            if name not in log_miss:
                log_miss[name] = np.zeros(n)
            log_miss[name][ids] += vals
    values = {name: np.mean(1 - (1-PAIR_EFFICIENCY_13)**runs[name]) for name in at_13}
    for name in at_14:
        values[name] = np.mean(1 - (1-PAIR_EFFICIENCY_14)**runs[name])
    has_pair = runs["disc14_depth"] > 0
    values["disc14_depth_geometric"] = np.mean(has_pair)
    values["disc14_depth_once_per_event"] = PAIR_EFFICIENCY_14 * np.mean(has_pair)
    if not target:
        gal_pole = unit_vectors(np.array([[192.85948,27.12825]]))[0]
        in_plane = abs(tree.data @ gal_pole) < np.sin(np.deg2rad(10))
        detected = 1 - (1-PAIR_EFFICIENCY_14)**runs["disc14_depth"]
        values["disc14_depth_inside_10deg"] = np.mean(detected[in_plane])
        values["disc14_depth_outside_10deg"] = np.mean(detected[~in_plane])
    values["bright_geometric"] = np.mean(runs["bright"]>0)
    values["disc14_geometric"] = np.mean(runs["disc14"]>0)
    values.update({name: np.mean(-np.expm1(vals)) for name,vals in log_miss.items()})
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--power",type=int,default=17)
    parser.add_argument("--seeds",type=int,default=4)
    parser.add_argument("--target",action="store_true")
    args=parser.parse_args()
    boundaries,visits=read_data()
    results=[trial(args.power,5263+i,boundaries,visits,args.target) for i in range(args.seeds)]
    output={}
    for k in results[0]:
        vals=[r[k] for r in results]
        output[k]={"mean_detection_probability":float(np.mean(vals)),"full_sky_years":float(np.mean(vals)*LENGTH_DAYS/365.25),
                   "replicate_min":float(min(vals)),"replicate_max":float(max(vals))}
    print(json.dumps({"days":LENGTH_DAYS,"draws_per_replicate":2**args.power,"seeds":args.seeds,"target_only":args.target,
                      "pair_efficiency_at_14":PAIR_EFFICIENCY_14,"pair_efficiency_at_13":PAIR_EFFICIENCY_13,
                      "bright_baseline":BRIGHT_BASE,"bright_peak":float(magnitude(BRIGHT_BASE,0)),
                      "disc_baseline":DISC_BASE,"disc_peak":float(magnitude(DISC_BASE,0)),
                      "bright_days_above_13":float(2*half_width(BRIGHT_BASE,13)),
                      "disc_days_above_14":float(2*half_width(DISC_BASE,14)),
                      "native_days_above_14":float(2*half_width(NATIVE_BASE,14,NATIVE["source_fraction"])),
                      "efficiencies":output},indent=2))


if __name__=="__main__":
    main()
