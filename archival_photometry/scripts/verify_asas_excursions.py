"""Check conspicuous historical ASAS-SN measurements in neighboring archival epochs."""
import argparse
from collections import defaultdict
from decimal import Decimal as D
import json
from math import floor
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_archival import ANALYSIS, ROOT, bounds, isot, read_csv, read_json, source, summarize, utc_mjd


def records():
    phot = read_csv(source('asas_discovery_export'))
    by_night = defaultdict(list)
    by_camera = defaultdict(list)
    for r in phot:
        if r['UT Date'] >= '2026-01-01':
            continue
        mjd = utc_mjd(r['UT Date'])
        flux, err = D(r['flux(mJy)']), D(r['flux_err'])
        if not flux.is_finite() or not err.is_finite() or err <= 0 or flux == err == D('99.99'):
            continue
        key = r['Filter'] + ' ' + r['Camera']
        record = {'mjd': mjd, 'night': floor(mjd), 'key': key, 'flux': flux, 'err': err,
                  'mag': r['mag'], 'mag_err': r['mag_err']}
        by_camera[key].append(record)
        by_night[floor(mjd)].append(record)
    for group in by_camera.values():
        base = median(r['flux'] for r in group)
        for r in group:
            r['relative_flux'] = r['flux'] / base
            r['snr'] = r['flux'] / r['err']
    return by_night


def median_flux_by_night(by_night):
    daily = {}
    for night, group in by_night.items():
        by_band = defaultdict(list)
        for r in group:
            if r['snr'] >= 5:
                by_band[r['key'].split()[0]].append(r)
        daily[night] = {band: {'n_SNR5': len(rows), 'rel_flux_median': median(r['relative_flux'] for r in rows),
                              'cameras': sorted({r['key'].split()[1] for r in rows})} for band, rows in by_band.items()}
    return daily


def ztf_rows(tables):
    good = [r for r in read_csv(source('ztf_default')) if r['catflags'] == '0']
    for r in good:
        med = D(tables['ztf_dr24']['bands'][r['filtercode']]['median'])
        r['mjd'] = float(r['mjd'])
        r['dm'] = D(r['mag']) - med
    return good


def atlas_rows(tables):
    with (ANALYSIS / 'lightcurves/atlas.txt').open() as f:
        next(f)
        out = []
        for line in f:
            t, _, _, flux, err, band, flag, *_unused, mag5, _sky, obs = line.split()
            key = f'{band} {obs[:3]}'
            if D(t) >= 61000 or flag != '0' or D(mag5) <= 0 or D(err) <= 0 or D(flux) / D(err) < 10:
                continue
            if key in tables['atlas']['series']:
                out.append({'mjd': float(t), 'key': key, 'relative_flux': D(flux) / D(tables['atlas']['series'][key]['median_uJy'])})
    return out


def comparison(label, d, records, days):
    mids = [r for r in records if (r['mjd'] >= d - days and r['mjd'] < d + 1 + days)]
    key = 'dm' if label == 'ztf' else 'relative_flux'
    return {'n': len(mids), 'mjd_distinct_nights': sorted({floor(r['mjd']) for r in mids}),
            'range': [min(r[key] for r in mids), max(r[key] for r in mids)] if mids else None,
            'nearest_before_or_on_day': max((r for r in records if r['mjd'] < d + 1), key=lambda r: r['mjd'], default=None),
            'nearest_after_day': min((r for r in records if r['mjd'] >= d + 1), key=lambda r: r['mjd'], default=None)}


def corroboration(tables):
    by_night = records()
    daily = median_flux_by_night(by_night)
    ztf, atlas = ztf_rows(tables), atlas_rows(tables)
    selected = []
    for date, rows in sorted(by_night.items()):
        bright = [r for r in rows if not r['mag'].startswith('>') and D(r['mag']) < D('14.5')]
        if bright:
            selected.append({'night_mjd': date, 'utc_date': isot(date)[:10], 'ASAS_SNeach': rows,
                             'ASAS_SNbright_pre2026': bright,
                             'ASAS_SN_daily_10days': {i: daily[i] for i in range(date-10,date+11) if i in daily},
                             'ztf_same_utc_night': [r for r in ztf if floor(r['mjd']) == date],
                             'atlas_same_utc_night': [r for r in atlas if floor(r['mjd']) == date],
                             'ztf_5day': comparison('ztf', date, ztf, 5), 'atlas_5day': comparison('atlas', date, atlas, 5)})
    static = read_csv(source('asas_static_v_export'))
    static_mag = [D(r['mag']) for r in static]
    static_hjd = [D(r['hjd']) for r in static]
    return {'bright_night_count': len(selected), 'bright_measurement_count': sum(len(r['ASAS_SNbright_pre2026']) for r in selected),
            'dates': selected,
            'static_vband': {'mag_stats': summarize(static_mag), 'hjd_min': min(static_hjd), 'hjd_max': max(static_hjd)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, default=ROOT)
    args = parser.parse_args()
    tables = read_json(args.outdir / 'archival_verification_tables_2026-12-06.json')
    result = corroboration(tables)
    out = args.outdir / 'archival_asas_excursions_2026-12-06.json'
    out.write_text(json.dumps(result, indent=2, default=str) + '\n')
    print(out)


if __name__ == '__main__':
    main()
