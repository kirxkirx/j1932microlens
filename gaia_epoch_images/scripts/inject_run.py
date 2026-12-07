#!/usr/bin/env python3
"""Blind held-out Gaia window injection. One transactional checkpoint per transit/split."""
import argparse
import csv
from collections import defaultdict
import json
import multiprocessing as mp
import os
from pathlib import Path
import sqlite3

# Each process does small independent fits; avoid nested BLAS parallelism.
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MPLBACKEND"] = "Agg"

import numpy as np
from img_load_all import good_window, load_all
from lsf_tools import build_lsf, fit_double_free, fit_window_2pass, lsf_stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
T0 = 2017.5
D0 = 126.45 * np.array([np.sin(np.deg2rad(226)), np.cos(np.deg2rad(226))])
MU = np.array([10.63, 10.11])
CASES = {"S": (0.49, False), "M": (0.49, True), "Mq44": (0.44, True), "Mq54": (0.54, True)}
TRANSITS = {}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--realizations", type=int, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 10), default=9,
                        help="worker processes, in addition to the coordinating process")
    args = parser.parse_args()
    if args.realizations < 1 or args.seed < 0:
        parser.error("require positive realization count and nonnegative seed")
    return args


def read_inputs():
    targets, calibrators, _ = load_all()
    rows = defaultdict(list)
    with (OUT / "imfit_allrow_windows.csv").open() as fp:
        for r in csv.DictReader(fp):
            rows[int(r['transit_id'])].append(r)
    for t in targets:
        tid = t["transit_id"]
        if tid not in rows:
            continue
        items = [(c, k) for c in calibrators[tid] for k in range(2, 10) if good_window(c, k)]
        TRANSITS[tid] = t, items, rows[tid]
    assert set(TRANSITS) == set(rows)


def replay(tid):
    """Repeat single, fixed-q and free-q fits, including the angle-less transit."""
    t, items, rows = TRANSITS[tid]
    lsf, fits, _ = build_lsf([c['wins'][k-1] for c, k in items], n_iter=5)
    stats = lsf_stats(lsf)
    cal_chi = np.median([f['chi2'] / 15 for f in fits])
    result = []
    for r in rows:
        k = int(r['af'])
        samples = t['wins'][k-1]
        single = fit_window_2pass(samples, lsf)
        fixed = fit_double_free(samples, lsf, q_fixed=0.5)
        free = fit_double_free(samples, lsf, q_fixed=None)
        values = {name + '_' + suffix: fit[name]
                  for suffix, fit in [('1', single), ('q', fixed), ('f', free)]
                  for name in ('chi2', 'c', 'F', 'b')}
        values.update(s_q=fixed['s'], s_f=free['s'], q_f=free['q'],
                      lsf_fwhm=stats['fwhm'], cal_chi2red=cal_chi)
        result.append(dict(tid=tid, af=k, **values))
    return result


def nearest(donors, desired):
    """Closest ordered pair; nearest integer is optimal for each centroid difference."""
    best = None
    for a in donors:
        for b in donors:
            if a['sid'] == b['sid']:
                continue
            difference = b['c'] - a['c']
            shift = int(np.rint(desired - difference))
            separation = difference + shift
            if abs(shift) >= len(b['pixels']):
                continue
            error = abs(separation - desired)
            if best is None or error < best[0]:
                best = error, a, b, shift, separation
    return best


def shifted(pixels, shift):
    result = np.zeros_like(pixels)
    if shift >= 0:
        result[shift:] = pixels[:len(pixels)-shift]
    else:
        result[:shift] = pixels[-shift:]
    return result


def inject(seed, rep, tid):
    t, items, rows = TRANSITS[tid]
    year, psi = (float(rows[0][key]) for key in ("year", "psi"))
    direction = np.array([np.sin(np.deg2rad(psi)), np.cos(np.deg2rad(psi))])
    rng = np.random.default_rng([seed, rep, tid])
    retries = []
    for attempt in range(100):
        stars = sorted({c['source_id'] for c, k in items})
        rng.shuffle(stars)
        cut = len(stars) // 2
        template = set(stars[:cut])
        train = [c['wins'][k-1] for c, k in items if c['source_id'] in template]
        held = [(c, k) for c, k in items if c['source_id'] not in template]
        stage = 'template'
        try:
            if len(train) < 25:
                raise ValueError('fewer than 25 clean template windows')
            lsf, _, _ = build_lsf(train, n_iter=5)
            stage = 'donor'
            if len(held) < 25:
                raise ValueError('fewer than 25 clean donor windows')
            donor_lsf, _, _ = build_lsf([c['wins'][k-1] for c, k in held], n_iter=5)
        except ValueError as exc:
            retries.append(dict(rep=rep, tid=tid, attempt=attempt, stage=stage,
                                templates=json.dumps(sorted(template)), donors=json.dumps(sorted(stars[cut:])),
                                reason=str(exc)))
            continue
        break
    else:
        raise RuntimeError(f"Could not build both LSFs after 100 splits: rep={rep}, tid={tid}")
    by_strip = defaultdict(list)
    for c, k in held:
        pixels = c['wins'][k-1]
        f = fit_window_2pass(pixels, donor_lsf)
        if f['F'] > 0:
            by_strip[k].append(dict(sid=c['source_id'], row=c['row'], c=f['c'], b=f['b'],
                                    F=f['F'], pixels=pixels))
    split = dict(rep=rep, tid=tid, templates=json.dumps(sorted(template)),
                 donors=json.dumps(sorted(stars[cut:])), ntrain=len(train), nheld=len(held))
    windows, examples = [], []
    for r in rows:
        k, n = int(r['af']), int(r['n'])
        dw = float(r['dw'])
        donors = by_strip[k]
        rng.shuffle(donors)  # break exact distance ties without preferring catalogue order
        for case, (q, moving) in CASES.items():
            desired = (D0 + (year-T0) * MU * moving) @ direction
            match = nearest(donors, desired/dw)
            row = dict(rep=rep, case_name=case, tid=tid, af=k, year=year, psi=psi,
                       dw=dw, n=n, requested=desired)
            windows.append(row)
            if match is None:
                row['status'] = 'no_pair'
                continue
            error, a, b, shift, separation = match
            row.update(primary_id=a['sid'], secondary_id=b['sid'], primary_row=a['row'],
                       secondary_row=b['row'], c1=a['c'], c2=b['c'], F1=a['F'], F2=b['F'],
                       b2=b['b'], shift=shift, injected=separation*dw)
            if error > 0.2:
                row['status'] = 'outside_tolerance'
                continue
            # Cross-measurement only for diagnostics, never used to choose or construct the pair.
            for star in (a, b):
                if 'cross' not in star:
                    star['cross'] = fit_window_2pass(star['pixels'], lsf)
            cross = (b['cross']['c'] + shift - a['cross']['c']) * dw
            primary = a['pixels']
            secondary = shifted(b['pixels'] - b['b'], shift) * (q*a['F']/b['F'])
            start = (len(primary) - n)//2
            primary = primary[start:start+n]
            secondary = secondary[start:start+n]
            samples = primary + secondary
            fit = fit_double_free(samples, lsf, q_fixed=0.5)
            row.update(status='ok', cross_sep=cross, fitted=fit['s']*dw, chi2=fit['chi2'],
                       cfit=fit['c'], target_primary_phase=float(r['c_q']) % 1)
            if rep == 0 and case == 'M' and k == int(rows[0]['af']):
                examples.append(dict(tid=tid, af=k, primary=json.dumps(primary.tolist()),
                                     secondary=json.dumps(secondary.tolist()),
                                     model=json.dumps(fit['model'].tolist())))
    return split, windows, examples, retries


def work(job):
    seed, rep, tid = job
    if rep < 0:
        return rep, tid, replay(tid)
    return rep, tid, inject(seed, rep, tid)


def database(seed):
    return OUT / f"inject_seed{seed}.sqlite"


SCHEMA = """
CREATE TABLE IF NOT EXISTS done(rep INTEGER, tid INTEGER, PRIMARY KEY(rep,tid));
CREATE TABLE IF NOT EXISTS split_retry(rep INTEGER, tid INTEGER, attempt INTEGER,
 stage TEXT, templates TEXT, donors TEXT, reason TEXT, PRIMARY KEY(rep,tid,attempt));
CREATE TABLE IF NOT EXISTS split(rep INTEGER, tid INTEGER, templates TEXT, donors TEXT,
 ntrain INTEGER,nheld INTEGER, PRIMARY KEY(rep,tid));
CREATE TABLE IF NOT EXISTS window(rep INTEGER, case_name TEXT, tid INTEGER, af INTEGER,
 year REAL, psi REAL, dw REAL, n INTEGER, requested REAL, status TEXT,
 primary_id INTEGER, secondary_id INTEGER, primary_row INTEGER,secondary_row INTEGER,
 c1 REAL,c2 REAL,F1 REAL,F2 REAL,b2 REAL,shift INTEGER,injected REAL,cross_sep REAL,
 fitted REAL,chi2 REAL,cfit REAL,target_primary_phase REAL, PRIMARY KEY(rep,case_name,tid,af));
CREATE TABLE IF NOT EXISTS example(tid INTEGER, af INTEGER, primary_pixels TEXT,
 secondary TEXT, model TEXT, PRIMARY KEY(tid,af));
CREATE TABLE IF NOT EXISTS replay(tid INTEGER, af INTEGER,
 chi2_1 REAL,c_1 REAL,F_1 REAL,b_1 REAL,chi2_q REAL,c_q REAL,F_q REAL,b_q REAL,
 chi2_f REAL,c_f REAL,F_f REAL,b_f REAL,s_q REAL,s_f REAL,q_f REAL,lsf_fwhm REAL,
 cal_chi2red REAL, PRIMARY KEY(tid,af));
"""


def insert(db, table, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(k for row in rows for k in row))
    params = ','.join('?' for k in columns)
    db.executemany(f"INSERT INTO {table} ({','.join(columns)}) VALUES ({params})",
                   ([row.get(k) for k in columns] for row in rows))


def main():
    args = arguments()
    read_inputs()
    with sqlite3.connect(database(args.seed)) as db:
        db.executescript(SCHEMA)
        done = set(db.execute("SELECT rep,tid FROM done"))
    jobs = [(args.seed, rep, tid) for rep in range(-1, args.realizations) for tid in TRANSITS
            if (rep, tid) not in done and
            (rep == -1 or np.isfinite(float(TRANSITS[tid][2][0]['psi'])))]
    print(f"{len(jobs)} transit jobs remaining", flush=True)
    # Fork after loading the data; the parent is the sole database writer.
    db.close()
    with mp.get_context('fork').Pool(args.workers) as pool, sqlite3.connect(database(args.seed)) as db:
        for i, (rep, tid, result) in enumerate(pool.imap_unordered(work, jobs, chunksize=1), 1):
            with db:
                if rep == -1:
                    insert(db, 'replay', result)
                else:
                    split, rows, examples, retries = result
                    insert(db, 'split_retry', retries)
                    insert(db, 'split', [split])
                    insert(db, 'window', rows)
                    for e in examples:
                        e['primary_pixels'] = e.pop('primary')
                    insert(db, 'example', examples)
                db.execute("INSERT INTO done VALUES (?,?)", (rep, tid))
            if i % 41 == 0 or i == len(jobs):
                print(f"Committed {i}/{len(jobs)} jobs from this invocation", flush=True)


if __name__ == '__main__':
    main()
