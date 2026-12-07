#!/usr/bin/env python3
"""Reduce the completed window trials; all trajectory columns are in mas and Julian years."""
from collections import defaultdict
import csv
import json
import os
from itertools import groupby
import sqlite3
import sys

from inject_run import arguments, CASES, database, D0, MU, OUT, ROOT, T0
import numpy as np


def average(values):
    values = np.asarray(values)
    median = np.median(values)
    mad = 1.4826 * np.median(np.abs(values-median))
    keep = np.abs(values-median) <= max(3*mad, 3.0)
    selected = values[keep]
    sem = selected.std(ddof=1)/np.sqrt(len(selected)) if len(selected) > 1 else 99.
    return selected.mean(), sem, keep


def solve(transits, prefix, response=None):
    selected = [t for t in transits if t[prefix+'_selected']]
    years = np.array([t['year'] for t in selected])
    psi = np.deg2rad([t['psi'] for t in selected])
    y = np.array([t[response or prefix+'_mean'] for t in selected])
    error = np.hypot([t[prefix+'_sem'] for t in selected], 1.5)
    east, north = np.sin(psi), np.cos(psi)
    design = np.column_stack((east, north, east*(years-T0), north*(years-T0)))
    weighted = design/error[:, None]
    if np.linalg.matrix_rank(weighted) != 4:
        raise ValueError("Insufficient independent scans for a trajectory")
    cov = np.linalg.inv(weighted.T @ weighted)
    p = cov @ weighted.T @ (y/error)
    chi2 = np.sum(((y-design@p)/error)**2)
    return dict(**derived(*p), nsel=len(y), chi2=chi2, reduced=chi2/(len(y)-4))


def derived(dE, dN, muE, muN):
    speed = np.hypot(muE, muN)
    angle = np.rad2deg(np.arctan2(muE, muN)) % 360 if speed else np.nan
    date = T0 - (dE*muE+dN*muN)/speed**2 if speed else np.nan
    miss = (dE*muN-dN*muE)/speed if speed else np.nan
    return dict(dE=dE, dN=dN, muE=muE, muN=muN, speed=speed, PA=angle, date=date, miss=miss)


def summarize_transit(rep, case, rows):
    row = rows[0]
    transit = dict(rep=rep, case_name=case, tid=row['tid'], year=row['year'], psi=row['psi'],
                   tried=len(rows))
    ok = [r for r in rows if r['status'] == 'ok']
    transit['accepted'] = len(ok)
    transit['truth_on_fitted_strips'] = np.nan
    keys = ('fitted', 'injected', 'cross_sep') if rep >= 0 else ('fitted', 'injected')
    for key in keys:
        if ok:
            mean, sem, keep = average([r[key] for r in ok])
            strips = ' '.join(str(r['af']) for r, flag in zip(ok, keep) if flag)
            if key == 'fitted':
                transit['truth_on_fitted_strips'] = np.mean([r['injected'] for r, flag in zip(ok, keep) if flag])
        else:
            mean, sem, strips = np.nan, np.nan, ''
        selected = transit['year'] > 2014.75 and abs(mean) > 40 and np.isfinite(transit['psi'])
        transit.update({key+'_mean': mean, key+'_sem': sem,
                        key+'_strips': strips, key+'_selected': int(selected)})
    return transit


def write_csv(path, rows):
    with path.open('w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay_check(db):
    with (OUT / 'imfit_allrow_windows.csv').open() as fp:
        source = {(int(r['transit_id']), int(r['af'])): r for r in csv.DictReader(fp)}
    replay = {(r['tid'], r['af']): r for r in db.execute("SELECT * FROM replay")}
    if set(source) != set(replay):
        raise ValueError("Incomplete real-target replay")
    per_transit = defaultdict(list)
    maxdiff = defaultdict(float)
    for key, old in source.items():
        new = replay[key]
        for field in new.keys():
            if field not in ('tid', 'af'):
                diff = abs(float(old[field]) - new[field])
                if not np.isfinite(diff):
                    raise ValueError(f"Nonfinite replay discrepancy for {key} {field}")
                maxdiff[field] = max(maxdiff[field], diff)
        if np.isfinite(float(old['psi'])):
            dw = float(old['dw'])
            per_transit[key[0]].append(dict(tid=key[0], af=key[1], year=float(old['year']),
                                            psi=float(old['psi']), status='ok',
                                            fitted=new['s_q']*dw, injected=float(old['s_q'])*dw))
    real = solve([summarize_transit(-1, 'real', v) for v in per_transit.values()], 'fitted')
    if maxdiff['s_q'] > 0.001 or maxdiff['lsf_fwhm'] > 0.005:
        raise ValueError(f"Real-target replay failed: {dict(maxdiff)}")
    return source, dict(maxdiff), real


def analyze(db, seed, count):
    source, replay_diff, real = replay_check(db)
    expected = {(tid,k) for (tid,k), r in source.items() if np.isfinite(float(r['psi']))}
    completed = set(db.execute("SELECT rep,tid FROM done WHERE rep>=0 AND rep<?", (count,)))
    if {tuple(r) for r in completed} != {(rep, tid) for rep in range(count) for tid, k in expected}:
        raise ValueError("Injection is incomplete; resume inject_run.py before analysis")
    # Check membership independently of the synthesis loop.
    splits = {}
    for r in db.execute("SELECT * FROM split WHERE rep<?", (count,)):
        a, b = set(json.loads(r['templates'])), set(json.loads(r['donors']))
        assert not a & b and min(r['ntrain'], r['nheld']) >= 25
        splits[(r['rep'], r['tid'])] = b
    windows = []
    transits = []
    results = []
    for rep in range(count):
        for case, (q, moving) in CASES.items():
            entries = [dict(r) for r in db.execute(
                "SELECT * FROM window WHERE rep=? AND case_name=? ORDER BY tid,af", (rep, case))]
            assert {(r['tid'], r['af']) for r in entries} == expected
            for r in entries:
                ref = source[r['tid'], r['af']]
                assert r['year'] == float(ref['year']) and r['psi'] == float(ref['psi'])
                assert r['dw'] == float(ref['dw']) and r['n'] == int(ref['n'])
                ang = np.deg2rad(r['psi'])
                e, n = D0 + MU * moving * (r['year']-T0)
                assert abs(r['requested'] - e*np.sin(ang) - n*np.cos(ang)) < 1e-9
                if r['status'] != 'no_pair':
                    assert r['primary_id'] != r['secondary_id']
                    assert {r['primary_id'], r['secondary_id']} <= splits[rep, r['tid']]
                    assert abs(r['injected']-(r['c2']+r['shift']-r['c1'])*r['dw']) < 1e-9
                    assert (abs(r['requested']-r['injected'])/r['dw'] <= 0.2) == (r['status']=='ok')
                if r['status'] == 'ok':
                    assert np.isfinite([r['fitted'], r['injected'], r['cross_sep'], r['chi2']]).all()
            epochs = [summarize_transit(rep, case, list(group)) for _, group in
                      groupby(entries, lambda r: r['tid'])]
            fit = solve(epochs, 'fitted')
            truth = solve(epochs, 'injected')
            result = dict(rep=rep, case_name=case, q=q)
            cross = solve(epochs, 'cross_sep')
            matched = solve(epochs, 'fitted', response='truth_on_fitted_strips')
            for name, values in [('fit', fit), ('truth', truth), ('cross', cross), ('matched', matched)]:
                result.update({name+'_'+k:v for k,v in values.items()})
            for key in derived(*D0, *MU):
                d = fit[key]-truth[key]
                result['delta_'+key] = (d+180) % 360-180 if key == 'PA' else d
            result['selected_only_fit'] = sum(t['fitted_selected'] and not t['injected_selected'] for t in epochs)
            result['selected_only_truth'] = sum(t['injected_selected'] and not t['fitted_selected'] for t in epochs)
            transits.extend(epochs)
            windows.extend(entries)
            results.append(result)
    write_csv(OUT / f'inject_transits_{seed}.csv', transits)
    write_csv(OUT / f'inject_trajectories_{seed}.csv', results)
    return source, replay_diff, real, windows, transits, results


def window_stats(rows):
    fit = np.array([r['fitted'] for r in rows])
    truth = np.array([r['injected'] for r in rows])
    err = fit-truth
    zero = abs(fit) < 1e-6
    wrong = fit*truth < 0
    sd = err.std(ddof=1) if len(err) > 1 else np.nan
    return dict(n=len(rows), mean=err.mean(), sd=sd, median=np.median(err),
                rms=np.sqrt(np.mean(err**2)), min=err.min(), max=err.max(),
                abs68=np.percentile(abs(err), 68), wrong=int(sum(wrong & ~zero)),
                zero=int(sum(zero)), raw_opposite=int(sum(wrong)))


def bin_windows(windows):
    bins = defaultdict(list)
    for r in windows:
        if r['status'] != 'ok':
            continue
        s = abs(r['injected'])
        labels = ('<20', '20–<40', '40–<70', '70–<100', '≥100')
        sep = labels[np.searchsorted((20,40,70,100), s, side='right')]
        year = str(int(r['year']))
        for x, y in [(sep, 'all'), ('all', year), (sep, year), ('all', 'all')]:
            bins[(r['case_name'], x, y)].append(r)
    return [dict(case_name=k[0], abs_s=k[1], epoch=k[2], **window_stats(v)) for k,v in bins.items()]


def plot_examples(db, windows, path):
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT.parent / '.mpl'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    examples = {(r['tid'], r['af']): r for r in db.execute("SELECT * FROM example")}
    candidates = [r for r in windows if r['case_name'] == 'M' and r['rep'] == 0 and
                  (r['tid'], r['af']) in examples and r['status']=='ok']
    # Two central cases and the worst residual; choices for illustration, outside inference.
    low = min(candidates, key=lambda r: abs(abs(r['injected'])-15))
    high = min(candidates, key=lambda r: abs(abs(r['injected'])-120))
    worst = max(candidates, key=lambda r: abs(r['fitted']-r['injected']))
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.25), layout='constrained')
    for ax, r in zip(axes, [low, high, worst]):
        ex = examples[r['tid'],r['af']]
        primary, secondary, model = (np.array(json.loads(ex[key])) for key in
                                     ('primary_pixels', 'secondary', 'model'))
        samples = primary+secondary
        x = np.arange(len(samples))
        ax.plot(x, primary, color='#407176', label='primary')
        ax.plot(x, secondary, color='#d89234', label='shifted secondary')
        ax.plot(x, model, color='#7c3985', label='blind fit')
        ax.scatter(x, samples, s=13, color='black', zorder=4, label='injected pixels')
        ax.set_title(f"{r['year']:.2f}, AF{r['af']}\ninjected {r['injected']:+.1f}, fit {r['fitted']:+.1f} mas")
        ax.set_xlabel('Along-scan sample')
        ax.grid(False)
    axes[0].set_ylabel('Window signal (electrons)')
    axes[0].legend(fontsize=8, frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return [low, high, worst]



def audit_target_metadata(transits):
    """Check the complete list of target strips and the metadata copied into the baseline CSV."""
    from parse_astrom import load
    astrometry = {r['transit_id']:r for r in load(ROOT/'downloads/target/EPOCH_ASTROMETRY.csv')}
    for tid, (target, items, rows) in transits.items():
        assert len(items) >= 25
        n = 18 if target['g_class']==2 else 12
        expected = {k for k in range(2,10)
                    if target['wins'][k-1] is not None and len(target['wins'][k-1])==n
                    and np.all(np.isfinite(target['wins'][k-1]))
                    and (k >= len(target['ccd_acq']) or target['ccd_acq'][k]==64)}
        assert expected == {int(r['af']) for r in rows}
        for r in rows:
            k = int(r['af'])
            astro = astrometry.get(tid)
            metadata = dict(transit_id=tid, af=k, n=n, fov=target['fov'], row=target['row'],
                            year=astro['year'] if astro else np.nan,
                            psi=target['psi'][4] if len(target['psi'])>4 else np.nan,
                            w0=target['w0'][k], dw=target['dw'][k],
                            cen_astro=astro['w'][k] if astro else np.nan)
            for key, value in metadata.items():
                if isinstance(value, int):
                    assert int(r[key]) == value
                else:
                    assert float(r[key]) == value or (np.isnan(value) and np.isnan(float(r[key])))


def audit_examples(db, windows, illustrated):
    """Independently enumerate shifts and index the raw donor pixels for the examples."""
    from inject_run import read_inputs, TRANSITS
    from lsf_tools import build_lsf, fit_window_2pass
    sample = list(illustrated)
    examples = {(x['tid'], x['af']) for x in db.execute("SELECT tid,af FROM example")}
    short = next((r for r in windows if r['rep']==0 and r['case_name']=='M'
                  and r['n']==12 and (r['tid'], r['af']) in examples
                  and r['status']=='ok'), None)
    if short is not None and short not in sample:
        sample.append(short)
    read_inputs()
    audit_target_metadata(TRANSITS)
    for r in sample:
        tid, af = r['tid'], r['af']
        ids = json.loads(db.execute("SELECT donors FROM split WHERE rep=0 AND tid=?", (tid,)).fetchone()[0])
        held = [(c,k) for c,k in TRANSITS[tid][1] if c['source_id'] in ids]
        template = build_lsf([c['wins'][k-1] for c,k in held], n_iter=5)[0]
        pixel = {c['source_id']:c['wins'][k-1] for c,k in held if k==af}
        fits = {sid:fit_window_2pass(data, template) for sid,data in pixel.items()}
        centers = [f['c'] for f in fits.values() if f['F']>0]
        shifts = np.arange(-17,18)
        # Here every possible shift with any overlap is tried, independently of nearest().
        nearest_error = min(np.min(np.abs((b-a+shifts)*r['dw']-r['requested']))
                            for i,a in enumerate(centers) for j,b in enumerate(centers) if i!=j)
        assert abs(nearest_error-abs(r['injected']-r['requested'])) < 1e-9
        a,b = r['primary_id'],r['secondary_id']
        n = r['n']
        i = np.arange(n)+(18-n)//2
        j = i-r['shift']
        inside = (0 <= j) & (j < 18)
        component = np.zeros(n)
        component[inside] = ((pixel[b][j[inside]]-fits[b]['b']) *
                             (CASES['M'][0]*fits[a]['F']/fits[b]['F']))
        ex = db.execute("SELECT * FROM example WHERE tid=? AND af=?", (tid,af)).fetchone()
        np.testing.assert_array_equal(json.loads(ex['primary_pixels']), pixel[a][i])
        np.testing.assert_allclose(json.loads(ex['secondary']), component, atol=1e-9, rtol=0)
    return len(sample)


def plot_errors(results, path):
    import matplotlib.pyplot as plt
    cases = ['Mq44', 'M', 'Mq54']
    panels = [('speed', 'Speed error (mas/yr)', 0.5), ('PA', 'Direction error (deg)', 4.0),
              ('date', 'Closest-epoch error (yr)', 0.3), ('miss', 'Signed miss error (mas)', 7.0)]
    fig, axes = plt.subplots(2, 2, figsize=(7.8, 5.8), sharex=True, layout='constrained')
    for ax, (key, label, scale) in zip(axes.flat, panels):
        values = np.array([[r['delta_'+key] for r in results if r['case_name']==case]
                           for case in cases])
        ax.axhspan(-scale, scale, color='#d8e5e4', zorder=0)
        ax.axhline(0, color='#728482', lw=0.7)
        for i, series in enumerate(values.T):
            x = np.arange(3) + 0.12 * ((i + 0.5)/values.shape[1] - 0.5)
            ax.plot(x, series, '-', color='#455467', alpha=0.28, lw=0.7)
            ax.scatter(x, series, color='#253e55', s=11, alpha=0.8, linewidths=0)
        ax.set_ylabel(label)
        ax.set_xlim(-0.3, 2.3)
        ax.set_xticks([0, 1, 2], labels=['0.44', '0.49', '0.54'])
        ax.grid(False)
    for ax in axes[-1]:
        ax.set_xlabel('Injected flux ratio')
    fig.savefig(path, dpi=180)
    plt.close(fig)

def main():
    args = arguments()
    if not database(args.seed).exists():
        sys.exit("Missing checkpoint. Run inject_run.py first.")
    with sqlite3.connect(f"file:{database(args.seed)}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        source, diff, real, windows, transits, results = analyze(db, args.seed, args.realizations)
        bins = bin_windows(windows)
        write_csv(OUT / f'inject_window_errors_{args.seed}.csv', bins)
        path = OUT / f'inject_examples_{args.seed}.png'
        ex = plot_examples(db, windows, path)
        n_audited = audit_examples(db, windows, ex)
        retries = [dict(r) for r in db.execute(
            'SELECT * FROM split_retry WHERE rep<? ORDER BY rep,tid,attempt', (args.realizations,))]
    plot_errors(results, OUT / f'inject_motion_errors_{args.seed}.png')
    from inject_report import write_report
    write_report(args, source, diff, real, windows, transits, results, bins, ex, derived(*D0, *MU), n_audited, retries)


if __name__ == '__main__':
    main()
