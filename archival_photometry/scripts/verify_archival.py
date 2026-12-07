"""Independently reduce the fetched archives and compare the Letter's fit outputs."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
from decimal import Decimal
from hashlib import sha256
import json
from math import asin, cos, degrees, hypot, isfinite, log10, radians, sin, sqrt
from pathlib import Path
from statistics import median, stdev
import sys

import astropy.units as u
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time, TimeDelta
from astropy.utils import iers
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT.parent      # repository root
POINT = SkyCoord(293.18203794792, -22.65921630953, unit='deg')
D = Decimal
MAD_FACTOR = D('1.4826')
iers.conf.auto_download = False


def source(key):
    return ROOT / 'dl' / key / 'body'


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_bytes())


def isot(mjd):
    return Time(float(mjd), format='mjd', scale='utc', precision=6).isot


def bounds(mjds):
    lo, hi = min(mjds), max(mjds)
    return {'mjd_min': lo, 'mjd_max': hi, 'utc_min': isot(lo), 'utc_max': isot(hi)}


def robust(values):
    center = median(values)
    factor = MAD_FACTOR if isinstance(center, Decimal) else float(MAD_FACTOR)
    sigma = factor * median([abs(p - center) for p in values])
    return center, sigma


def summarize(values):
    center, sigma = robust(values)
    return {'n': len(values), 'median': center, 'robust_rms': sigma, 'sample_std': stdev(values),
            'min': min(values), 'max': max(values), 'min_minus_median': min(values) - center,
            'max_minus_median': max(values) - center}


def ztf():
    raw = read_csv(source('ztf_default'))
    good = [r for r in raw if r['catflags'] == '0']
    raw_default = source('ztf_default').read_bytes()
    assert raw_default == source('ztf_dr24').read_bytes()
    ans = {'n_raw': len(raw), 'n_catflags_0': len(good), 'csv_sha256': sha256(raw_default).hexdigest(),
           'unique_good_expid': len({r['expid'] for r in good}), 'programs': Counter(r['programid'] for r in good),
           'raw_span': bounds([D(r['mjd']) for r in raw]), 'good_span': bounds([D(r['mjd']) for r in good]), 'bands': {}}
    for band in ('zg', 'zr', 'zi'):
        rows = [r for r in good if r['filtercode'] == band]
        values = [D(r['mag']) for r in rows]
        flux = [10 ** (-0.4 * float(m - median(values))) for m in values]
        ans['bands'][band] = {
            **bounds([D(r['mjd']) for r in rows]), **summarize(values),
            'median_error_mag': median(D(r['magerr']) for r in rows),
            'relative_flux_robust_rms_percent': 100 * robust(flux)[1] / median(flux),
            'brightest_mjd': D(rows[values.index(min(values))]['mjd']),
            'named_oids': Counter(r['oid'] for r in rows),
        }
    return ans


def ps1():
    obj = '80802931820339288'
    raw = [r for r in read_csv(source('ps1_detection')) if r['objID'] == obj and float(r['psfFlux']) > 0]
    mean = read_csv(source('ps1_mean'))
    nearest = min(mean, key=lambda r: POINT.separation(SkyCoord(float(r['raMean']), float(r['decMean']), unit='deg')).arcsec)
    assert nearest['objID'] == obj
    flags1 = 0xe0001c98
    flags3 = 0x2006
    grp = {'raw': raw, 'clean': [r for r in raw if float(r['psfQfPerfect']) > .9 and
                                 int(r['infoFlag']) & flags1 == 0 and int(r['infoFlag3']) & flags3 == 0],
           'pipeline_mean': [r for r in raw if int(r['infoFlag3']) & 0x100000]}
    results = {'objID': obj, 'match_arcsec': POINT.separation(
        SkyCoord(float(nearest['raMean']), float(nearest['decMean']), unit='deg')).arcsec}
    for subset, selected in grp.items():
        bands = {}
        for band_id, band in enumerate('grizy', 1):
            rows = [r for r in selected if int(r['filterID']) == band_id]
            fluxes = [float(r['psfFlux']) for r in rows]
            mags = [-2.5 * log10(f / 3631.) for f in fluxes]
            bands[band] = {**bounds([D(r['obsTime']) for r in rows]), **summarize(mags),
                           'relative_flux_robust_rms_percent': 100 * robust(fluxes)[1] / median(fluxes)}
        results[subset] = {'n': len(selected), **bounds([D(r['obsTime']) for r in selected]), 'bands': bands}
    return results


def neowise():
    raw = sorted(read_csv(source('neo_post')), key=lambda r: D(r['mjd']))
    times = [D(r['mjd']) for r in raw]
    gap = [b - a for a, b in zip(times, times[1:])]
    group = [0, *np.cumsum([g > 30 for g in gap]).tolist()]
    all_ids = {r['allwise_cntr'] for r in raw}
    values = [D(r['w1mpro']) for r in raw]
    good = [int(r['qual_frame']) > 0 and float(r['qi_fact']) > 0 and float(r['saa_sep']) > 0
            and r['moon_masked'][0] == '0' and r['cc_flags'][0] == '0' and int(r['sso_flg']) == 0 for r in raw]
    strict = [keep and int(r['nb']) == 1 and int(r['na']) == 0 and r['ph_qual'][0] == 'A'
              and float(r['qi_fact']) == 1 and int(r['qual_frame']) == 10 for keep, r in zip(good, raw)]
    results = {'n': len(raw), **bounds(times), 'allwise_ids': sorted(all_ids),
               'max_in_visit_gap_days': max(g for g in gap if g < 30),
               'min_between_visit_gap_days': min(g for g in gap if g > 30),
               'single_exposure_w1': summarize(values), 'samples': {}}
    for label, mask in [('all', [True] * len(raw)), ('standard', good), ('strict', strict)]:
        visits = defaultdict(list)
        for keep, visit_id, t, val in zip(mask, group, times, values):
            if keep:
                visits[visit_id].append((t, val))
        medians = [{'visit': index + 1, 'n': len(rows), 'median_mjd': median([x[0] for x in rows]),
                    'w1_median': median([x[1] for x in rows])} for index, rows in visits.items()]
        results['samples'][label] = {'n_exposures': sum(mask), 'visit_medians_summary': summarize([m['w1_median'] for m in medians]),
                                     'visits': medians}
    return results


def utc_mjd(text):
    day, frac = text.split('.')
    return float((Time(day, scale='utc') + TimeDelta(float('0.' + frac), format='jd')).mjd)


def hjd_tdb(mjd):
    center = EarthLocation.from_geocentric(0, 0, 0, unit=u.m)
    utc = Time(mjd, format='mjd', scale='utc', location=center)
    return (utc.tdb + utc.light_travel_time(POINT, kind='heliocentric', ephemeris='builtin')).jd


def magnification(fit, mjd):
    sep = hypot(fit['u0'], (float(hjd_tdb(mjd)) - fit['t0_HJD_TDB']) / fit['tE_days'])
    return (2 + sep**2) / (sep * sqrt(sep**2 + 4))


def fit_check():
    stored = read_json(ANALYSIS / 'model/fit_results.json')
    replay = read_json(ROOT / 'out/fit_replay/fit_results.json')
    cols = ('t0_HJD_TDB', 't0_MJD_UTC', 't0_UTC', 'tE_days', 'u0', 'chi2', 'n', 'dof_nominal', 'Amax_PSPL')
    phot = read_csv(ANALYSIS / 'model/fitted_photometry.csv')
    model = stored['fit']
    t = np.array([float(r['hjd_tdb']) for r in phot])
    sep = np.hypot(model['u0'], (t - model['t0_HJD_TDB']) / model['tE_days'])
    a = (2 + sep**2) / (sep * np.sqrt(sep**2 + 4))
    fs = np.array([model['datasets'][r['dataset']]['source_flux'] for r in phot])
    fb = np.array([model['datasets'][r['dataset']]['blend_flux'] for r in phot])
    obs, sig = [np.array([float(r[col]) for r in phot]) for col in ('flux', 'adopted_error')]
    chi2 = np.sum(((obs - (fs*a + fb)) / sig)**2)
    return {'stored': {k: model[k] for k in cols}, 'replay': {k: replay['fit'][k] for k in cols},
            'analytic_chi2_with_stored_fluxes': float(chi2), 'retained_by_band': Counter(model['datasets'][r['dataset']]['band'] for r in phot),
            'replay_bootstrap_successful': replay['bootstrap']['successful']}


def grouped_nights(rows, medians, minimum_snr, minimum_n):
    nights = defaultdict(list)
    for key, t, flux, error in rows:
        if flux / error >= minimum_snr:
            nights[(key, int(t))].append(flux)
    return [{'series': key, 'night_mjd': night, 'n': len(vals), 'ratio': median(vals) / medians[key]}
            for (key, night), vals in nights.items() if len(vals) >= minimum_n]


def nights_summary(rows):
    return {'series_nights': len(rows), 'distinct_utc_nights': len({r['night_mjd'] for r in rows}),
            'n_over_1_15': sum(r['ratio'] > 1.15 for r in rows), 'n_over_1_5': sum(r['ratio'] > 1.5 for r in rows),
            'top': sorted(rows, key=lambda row: row['ratio'], reverse=True)[:12]}


def atlas(fit):
    groups, all_mjds, valid = defaultdict(list), [], []
    with (ANALYSIS / 'lightcurves/atlas.txt').open() as stream:
        _ = next(stream)
        for line in stream:
            mjd, mag, mag_error, flux, flux_error, band, flag, *other = line.split()
            mjd, flux, flux_error, mag5sig = map(D, (mjd, flux, flux_error, other[-3]))
            all_mjds.append(mjd)
            if mjd >= 61000 or band not in 'oc' or flag != '0' or mag5sig <= 0 or flux_error <= 0:
                continue
            key = f'{band} {other[-1][:3]}'
            record = key, mjd, flux, flux_error
            groups[key].append(record)
            valid.append(record)
    series = {}
    for key, rows in sorted(groups.items()):
        fluxes = [r[2] for r in rows]
        c, s = robust(fluxes)
        series[key] = {'n': len(rows), **bounds([r[1] for r in rows]), 'median_uJy': c,
                       'robust_rms_uJy': s, 'robust_rms_percent': 100 * s / c}
    n = grouped_nights(valid, {key: v['median_uJy'] for key, v in series.items()}, 10, 2)
    return {'n_raw': len(all_mjds), 'raw_span': bounds(all_mjds), 'n_pre_event': len(valid),
            'pre_event_span': bounds([r[1] for r in valid]), 'series': series,
            'A_at_fit_ATLAS_cutoff': magnification(fit, 61000), 'nightly_SNR10_minimum2': {
                'all_units': nights_summary(n), 'without_o_04a': nights_summary([r for r in n if r['series'] != 'o 04a']),
                'without_any_04a': nights_summary([r for r in n if not r['series'].endswith('04a')]),
            }}


def asas(fit):
    local = read_csv(ANALYSIS / 'lightcurves/export.csv')
    full = read_csv(source('asas_discovery_export'))
    local_by_date = sorted(local, key=lambda r: r['UT Date'])
    first, last = (local_by_date[n] for n in (0, -1))
    first_mjd, last_mjd = utc_mjd(first['UT Date']), utc_mjd(last['UT Date'])
    result = {'local': {'n': len(local), 'n_pre2026': sum(r['UT Date'] < '2026-01-01' for r in local),
                        'bands': Counter(r['Filter'] for r in local), **bounds([first_mjd, last_mjd]),
                        'first_row': first, 'last_row': last, 'first_recomputed_HJD_TDB': float(hjd_tdb(first_mjd)),
                        'first_model_A': magnification(fit, first_mjd)}}
    pre = [r for r in full if r['UT Date'] < '2026-01-01']
    used = defaultdict(list)
    for r in pre:
        f, e = D(r['flux(mJy)']), D(r['flux_err'])
        if not f.is_finite() or not e.is_finite() or e <= 0 or f == e == D('99.99'):
            continue
        key = f'{r["Filter"]} {r["Camera"]}'
        used[key].append((key, utc_mjd(r['UT Date']), f, e))
    med = {key: median([r[2] for r in grp]) for key, grp in used.items()}
    n = grouped_nights([row for grp in used.values() for row in grp], med, 5, 2)
    matched_peak = [r for r in full if r['UT Date'] >= '2026-04-04' and r['Filter'] == 'g' and
                    f'g {r["Camera"]}' in med and not r['mag'].startswith('>')]
    totals = {}
    for band in ('V', 'g'):
        rb = [r for r in pre if r['Filter'] == band]
        mg = [D(r['mag']) for r in rb if not r['mag'].startswith('>') and D(r['mag_err']) < 99]
        fb = [row for key, rows in used.items() if key.startswith(band + ' ') for row in rows]
        totals[band] = {'n_all': len(rb), 'same_band_date_min': min(r['UT Date'] for r in rb),
                        'same_band_date_max': max(r['UT Date'] for r in rb), 'n_valid_forced_flux': len(fb),
                        'detections_mag': summarize(mg), 'bright_rows_mag_lt_14_5': sum(m < D('14.5') for m in mg),
                        'brightest_pre2026_rows': sorted([r for r in rb if not r['mag'].startswith('>')], key=lambda r: D(r['mag']))[:8]}
    full_dates = sorted(r['UT Date'] for r in full)
    result['cbat_export'] = {'n_all': len(full), 'date_min': full_dates[0], 'date_max': full_dates[-1],
                             'n_pre2026': len(pre), 'band_stats': totals,
                             'pre2026_series': {key: summarize([x[2] for x in grp]) for key, grp in sorted(used.items())},
                             'nightly_SNR5_minimum2': nights_summary(n),
                             'pre2026_g_bright_nights': nights_summary([r for r in n if r['series'].startswith('g ')]),
                             'near_peak_brightest': min(matched_peak, key=lambda r: D(r['mag'])),
                             'near_peak_flux_ratios': [{**r, 'ratio': D(r['flux(mJy)']) / med[f'g {r["Camera"]}']} for r in matched_peak]}
    return result


def alerts(fit):
    obj = read_json(source('alerce_object'))
    lc = read_json(source('alerce_lightcurve'))
    ds = sorted(lc['detections'], key=lambda r: r['mjd'])
    ds2 = {str(row['candid']): row for row in read_json(source('alerce_detections'))}
    compare = ('mjd', 'magpsf', 'magpsf_corr', 'fid', 'has_stamp', 'parent_candid')
    assert all(all(r.get(k) == ds2[str(r['candid'])].get(k) for k in compare) for r in ds)
    keys = ('candid', 'mjd', 'fid', 'magpsf', 'sigmapsf', 'magpsf_corr', 'sigmapsf_corr', 'has_stamp',
            'parent_candid', 'rb', 'drb', 'distnr')
    prob = sorted(read_json(source('alerce_probabilities')),
                  key=lambda d: (d['classifier_name'], d['ranking']))
    fink = read_json(source('fink'))
    antares = read_json(source('antares_direct'))['data']
    assert (obj['firstmjd'], obj['lastmjd'], obj['ndet']) == (ds[0]['mjd'], ds[-1]['mjd'], len(ds))
    assert {int(r['candid']) for r in ds if r['has_stamp']} == {f['i:candid'] for f in fink}
    return {'detections': [{**{k: r.get(k) for k in keys}, 'utc': isot(r['mjd']),
                            'days_before_stored_fit_peak_UTC': fit['t0_MJD_UTC'] - r['mjd']} for r in ds],
            'n_detections': len(ds), 'n_with_stamps': sum(r['has_stamp'] for r in ds), 'all_probabilities': prob,
            'non_detections': [{**r, 'utc': isot(r['mjd'])} for r in lc['non_detections']],
            'antares': {'locus': antares['id'], 'n_records': len(antares['attributes']['lightcurve'].strip().splitlines()) - 1,
                        'tags': antares['attributes']['tags']},
            'fink': {'n_records': len(fink), 'classes': Counter(r['v:classification'] for r in fink),
                     'mulens': Counter(r['d:mulens'] for r in fink), 'tns': Counter(r['d:tns'] for r in fink)},
            'cbat_to_peak_utc_days': utc_mjd('2026-04-05.4395') - fit['t0_MJD_UTC']}


def gnomonic(ra, dec, center_ra, center_dec):
    a, d, a0, d0 = map(radians, (ra, dec, center_ra, center_dec))
    denom = sin(d)*sin(d0) + cos(d)*cos(d0)*cos(a-a0)
    if denom <= 0:
        return None
    return cos(d)*sin(a-a0)/denom, (sin(d)*cos(d0)-cos(d)*sin(d0)*cos(a-a0))/denom


def point_in_polygon(point, polygon):
    # Gnomonic projection maps great-circle edges to straight lines.
    if point is None:
        return False
    x, y = point
    inside = False
    for (ax, ay), (bx, by) in zip(polygon, polygon[1:] + polygon[:1]):
        if (ay > y) != (by > y) and x < ax + (bx - ax)*(y-ay)/(by-ay):
            inside = not inside
    return inside


def tess():
    all_cone = read_json(source('galex_position'))['data']  # Independent all-collection MAST cone.
    ffis = read_json(source('tess_ffi_wide'))['data']
    result = {'tesscut': read_json(source('tesscut'))['results'],
              'caom_at_position': [{k: r[k] for k in ('obs_id','t_min','t_max','t_exptime')}
                                   for r in all_cone if r['obs_collection'] == 'TESS'], 'sectors': {}}
    for r in ffis:
        center = r['s_ra'], r['s_dec']
        coords = [float(s) for s in r['s_region'].split()[1:] if s.upper() != 'ICRS']
        vertices = list(zip(coords[::2], coords[1::2]))
        poly = [gnomonic(ra, dec, *center) for ra, dec in vertices]
        inside = point_in_polygon(gnomonic(POINT.ra.deg, POINT.dec.deg, *center), poly)
        dist = POINT.separation(SkyCoord(*center, unit='deg')).deg
        sect = result['sectors'].setdefault(r['sequence_number'], {'n_ccd': 0, 'contains': [], 'nearest_ccd': None})
        sect['n_ccd'] += 1
        if inside:
            sect['contains'].append(r['obs_id'])
        if sect['nearest_ccd'] is None or sect['nearest_ccd']['distance_deg'] > float(dist):
            sect['nearest_ccd'] = {'ccd': r['obs_id'], 'distance_deg': float(dist), 't_min': r['t_min'], 't_max': r['t_max']}
    assert sorted(result['sectors']) == list(range(88, 111))
    assert all(s['n_ccd'] == 16 for s in result['sectors'].values())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, default=ROOT)
    args = parser.parse_args()
    fit = fit_check()
    data = {'ztf_dr24': ztf(), 'ps1_dr2': ps1(), 'neowise': neowise(), 'tess': tess(), 'fit': fit,
            'atlas': atlas(fit['stored']), 'asas_sn': asas(fit['stored']), 'ztf_alerts': alerts(fit['stored'])}
    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / 'archival_verification_tables_2026-12-06.json'
    out.write_text(json.dumps(data, indent=2, default=str) + '\n')
    print(out)


if __name__ == '__main__':
    main()
