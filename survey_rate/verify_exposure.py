"""Independent directional integral, input reconciliation, and native-band bootstrap checks."""
import csv
import gzip
import json
from collections import Counter

import numpy as np
from scipy.optimize import nnls
from scipy.spatial import cKDTree
from scipy.stats import chi2

from control_time import (
    BRIGHT_BASE, DISC_BASE, EVENT, FS, HERE, LENGTH_DAYS, NATIVE, NATIVE_BASE,
    PAIR_EFFICIENCY_13, PAIR_EFFICIENCY_14, ROOT, covered_points, half_width,
    read_data, unit_vectors,
)


def exact_days(visits, base, cut, depth_limited, efficiency, source_fraction=FS):
    changes = []
    for last, depth, _, _, first in visits:
        radius = half_width(base, min(cut, depth) if depth_limited else cut, source_fraction)
        lo = max(0, last-radius)
        hi = min(LENGTH_DAYS, first+radius)
        if lo < hi:
            changes.extend(((lo, 1), (hi, -1)))
    active = 0
    effective = previous = 0.0
    for date, delta in sorted(changes):
        effective += (date-previous)*(1-(1-efficiency)**active)
        active += delta
        previous = date
    return effective


def native_fit():
    with (ROOT/"model/fitted_photometry.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    nights = np.unique([int(float(row["mjd_utc"])) for row in rows])
    data = [r for r in rows if r["dataset"] == "NMW"]
    t, mjd, flux, err = (np.array([float(r[k]) for r in data])
                         for k in ("hjd_tdb","mjd_utc","flux","adopted_error"))
    draws = np.loadtxt(ROOT/"model/bootstrap_samples.csv",delimiter=",",skiprows=1)
    rng = np.random.default_rng(19324367)
    peaks = []
    for t0, u0, te in draws:
        mult = Counter(rng.choice(nights,size=len(nights)))
        weight = np.array([mult[int(night)]**0.5 for night in mjd])/err
        u = np.hypot(u0,(t-t0)/te)
        mag = (u*u+2)/(u*np.sqrt(u*u+4))
        source, blend = nnls(np.c_[mag,np.ones(len(t))]*weight[:,None],flux*weight)[0]
        peak_amp = (u0*u0+2)/(u0*np.sqrt(u0*u0+4))
        peaks.append(16-2.5*np.log10(source*peak_amp+blend))
    source = EVENT["datasets"]["NMW"]["source_flux"]
    blend = EVENT["datasets"]["NMW"]["blend_flux"]
    actual = 16-2.5*np.log10(source*EVENT["Amax_PSPL"]+blend)
    assert len(peaks)==300 and min(peaks)>13
    print("Native unfiltered peak; bootstrap 16th and 84th percentiles:",actual,np.percentile(peaks,[16,84]))


def main():
    edges, by_footprint = read_data()
    with gzip.open(HERE/"visits.csv.gz","rt") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(set(r["log"] for r in rows)) == 59247
    fields = {int(r["footprint"]):r["field_camera"] for r in rows}
    point = unit_vectors(np.array([[293.1820379,-22.6592163]]))
    tree = cKDTree(point)
    nights, counts = [], Counter()
    for idx, visits in by_footprint.items():
        if len(covered_points(edges[idx],point,tree)):
            counts[fields[idx]] += len(visits)
            nights.extend(visits)
    assert set(n.split("-Q")[0] for n in counts)=={"Sgr-03","Sgr-05"}
    assert sum(counts.values()) == 550
    print("Successful pairs covering J1932:",dict(counts))
    results = json.loads((HERE/"target_results.json").read_text())["efficiencies"]
    for name, base, cut, capped, fraction in [
        ("bright", BRIGHT_BASE, 13, False, FS), ("disc13", DISC_BASE, 13, False, FS),
        ("disc14", DISC_BASE, 14, False, FS), ("disc14_depth", DISC_BASE, 14, True, FS),
        ("native14_depth", NATIVE_BASE, 14, True, NATIVE["source_fraction"]),
    ]:
        efficiency = PAIR_EFFICIENCY_14 if cut == 14 else PAIR_EFFICIENCY_13
        days = exact_days(nights, base, cut, capped, efficiency, fraction)
        print("Exact directional effective days and probability:",name,days,days/LENGTH_DAYS)
        assert abs(results[name]["mean_detection_probability"]-days/LENGTH_DAYS)<0.0001
    native_fit()
    geometric = exact_days(nights, DISC_BASE, 14, True, 1.0) / LENGTH_DAYS
    assert abs(results["disc14_depth_once_per_event"]["mean_detection_probability"] -
               PAIR_EFFICIENCY_14*geometric) < 0.0001
    full = json.loads((HERE/"control_time_results.json").read_text())["efficiencies"]
    e = full["disc14_depth"]["full_sky_years"]
    sampled = full["disc14_depth_geometric"]["full_sky_years"]
    once = full["disc14_depth_once_per_event"]["full_sky_years"]
    assert np.isclose(once, PAIR_EFFICIENCY_14*sampled) and once <= e <= sampled
    print("14-mag exposure (eligible sampling, per-pair efficiency, per-event efficiency):", sampled, e, once)
    print("One-event worked rate and central 95% counting interval:",
          1/e,chi2.ppf(.025,2)/(2*e),chi2.ppf(.975,4)/(2*e))
    assert full["disc13"]["full_sky_years"]==0


if __name__ == "__main__":
    main()
