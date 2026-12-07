"""Render the numerical report from completed, audited injection trials."""
from collections import Counter
import sys
import scipy
import numpy as np
from inject_run import CASES, D0, ROOT


def table(header, rows):
    def line(cells):
        return '| ' + ' | '.join(map(str, cells)) + ' |'
    return '\n'.join([line(header), line(['---']*len(header)), *(line(row) for row in rows)])


def dist(values, places=2):
    x = np.asarray(values)
    sd = x.std(ddof=1) if len(x) > 1 else np.nan
    return f"{x.mean():.{places}f} ± {sd:.{places}f} [{x.min():.{places}f}, {x.max():.{places}f}]"


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def column(rows, key):
    return np.array([r[key] for r in rows])


UNITS = {'dE':'mas','dN':'mas','muE':'mas/yr', 'muN':'mas/yr', 'speed':'mas/yr',
         'PA':'deg', 'date':'yr', 'miss':'mas'}
QUOTED = dict(speed=0.5, PA=4., date=0.3, miss=7.)


def write_report(args, source, diff, real, windows, transits, results, bins, examples, params, n_audited, retries):
    seed, count = args.seed, args.realizations
    case_rows = {k:[r for r in results if r['case_name']==k] for k in CASES}
    attempts = {k:[r for r in windows if r['case_name']==k] for k in CASES}
    accepted = {k:[r for r in v if r['status']=='ok'] for k,v in attempts.items()}
    moving = case_rows['M']
    static = case_rows['S']
    report = []
    add = report.append

    add('# Held-out Gaia trajectory recovery for J1932')
    add(f"{count} random realizations per case, seed {seed}. All separations below refer to B minus A. "
        "Position angles increase east of north. The primary comparison uses the trajectory fitted to "
        "the separations actually deposited in the images.")
    add('## What the test says about the quoted uncertainties')
    metrics = [column(moving, 'delta_'+k) for k in QUOTED]
    add("At the target flux ratio (M), the RMS errors in speed, direction, closest epoch and signed miss "
        f"are **{rms(metrics[0]):.2f} mas/yr, {rms(metrics[1]):.2f}°, {rms(metrics[2]):.2f} yr "
        f"and {rms(metrics[3]):.2f} mas**. The quoted scales are 0.5 mas/yr, 4°, 0.3 yr and 7 mas. "
        f"The static pair exceeds 3 mas/yr in {sum(column(static,'fit_speed')>3)}/{count} realizations.")
    add("The absolute-error 68th percentile measures the central error scale. RMS also includes bias and "
        "large failures. The fraction within each quoted scale is empirical single-parameter coverage "
        "on this field sequence.")
    coverage = []
    for case in ('M','Mq44','Mq54'):
        for key, scale in QUOTED.items():
            v = column(case_rows[case], 'delta_'+key)
            coverage.append([case, f"{key} ({UNITS[key]})", f"{scale:g}", f"{np.percentile(abs(v),68):.2f}",
                             f"{rms(v):.2f}", f"{sum(abs(v)<=scale)}/{count}"])
    add(table(['Case','Quantity','Quoted','68th pct. absolute error','RMS error','Within quoted'], coverage))
    add(f"![Errors in recovered moving trajectories](out/inject_motion_errors_{seed}.png)")
    add("Each line joins the three flux ratios for one split realization. Shading spans the "
        "quoted ±1σ scale around zero recovery error in each panel.")
    central = {k:np.percentile(abs(v),68) for k,v in zip(QUOTED,metrics)}
    largest = sorted(QUOTED, key=lambda k:central[k]/QUOTED[k], reverse=True)[:2]
    names = {'speed':'speed', 'PA':'direction', 'date':'closest epoch', 'miss':'signed miss'}
    if all(central[k] > QUOTED[k] for k in largest):
        add(f"The test weakens the quoted precision most clearly for **{names[largest[0]]} and "
            f"{names[largest[1]]}**. Their central absolute errors are "
            f"{central[largest[0]]/QUOTED[largest[0]]:.2f} and "
            f"{central[largest[1]]/QUOTED[largest[1]]:.2f} times the quoted uncertainties.")
    add(f"The static controls reached at most {max(column(static,'fit_speed')):.2f} mas/yr, "
        f"compared with {real['speed']:.2f} mas/yr in the real fit. At the target q, the central "
        f"speed and closest-epoch error scales are {central['speed']:.2f} mas/yr and "
        f"{central['date']:.2f} yr against the quoted 0.5 mas/yr and 0.3 yr. The mean epoch "
        f"error is {column(moving,'delta_date').mean():+.2f} yr. The tails and flux-ratio "
        "dependence matter for interpreting these as total uncertainties.")
    good = [r for r in moving if r['fit_reduced'] <= 2]
    if good:
        core = [rms(column(good,'delta_'+k)) for k in QUOTED]
        add(f"In the {len(good)} M trials with reduced χ² ≤ 2, RMS errors are "
            f"{core[0]:.2f} mas/yr, {core[1]:.2f}°, {core[2]:.2f} yr and {core[3]:.2f} mas. "
            f"The real target has reduced χ² = {real['reduced']:.2f}. The conditional result "
            "supports using fit quality when interpreting the uncertainty of this particular "
            "target. These controls alone cannot establish replacement confidence intervals.")
    add("Relative to M at q = 0.49, changing only the injected flux ratio shifts the recovered "
        "closest epoch by a median of "
        f"{np.median(column(case_rows['Mq44'],'fit_date')-column(moving,'fit_date')):+.2f} yr at q = 0.44 and "
        f"{np.median(column(case_rows['Mq54'],'fit_date')-column(moving,'fit_date')):+.2f} yr at q = 0.54. "
        f"With {count} draws, a fraction near 0.68 has a binomial standard error of "
        f"{np.sqrt(.68*.32/count):.2f}, conditional on these field data. Realizations reuse the "
        "same scans and stars, which limits inference about other fields and about the exact coverage "
        "of the published intervals for J1932.")

    add('## Injection and blind recovery')
    add("For every target transit we matched field stars with the original same-FoV, 30 s rule and "
        "applied the existing clean-window criteria to AF2–AF9. We shuffled source IDs having usable "
        "windows, assigned the first half (rounded down) to the template, and held out the rest as "
        "donors across all strips of that transit. Both groups had their own five-iteration "
        "all-row empirical LSF. On the donor side we refitted each single window with the final "
        "donor-only LSF to estimate its centroid, flux and constant background. This yields positions "
        "in the pixel coordinates actually shifted, with a common centroid origin that cancels in "
        "the difference. No donor pixels enter the recovery template.")
    fails = Counter(r['stage'] for r in retries)
    nsplit = len({(r['rep'], r['tid']) for r in transits})
    add(f"Constructing both LSFs for {nsplit:,} transit/realization combinations required "
        f"{len(retries)} additional partition draw{'s' if len(retries)!=1 else ''} ({fails['template']} template, "
        f"{fails['donor']} donor construction failures). A group with fewer than 25 clean windows "
        "or a builder ValueError triggers a new random split before synthesis. Failed source lists, "
        "builder side and exception are in the split_retry table. Accuracy is conditional on being "
        "able to construct both profiles.")
    add("At each listed epoch and scan angle we projected the sky offset on (sin ψ, cos ψ) and "
        "divided by the target strip’s recorded sample size. For every ordered pair of distinct "
        "donors in that strip we tried the nearest integer to the desired shift after subtracting "
        "their centroid difference. We took the closest reachable separation, rejecting a "
        "discrepancy above 0.2 sample. The injected separation in mas is "
        "(secondary centroid + integer shift − primary centroid) × target sample size. "
        "The primary kept its original pixels and background. We subtracted the secondary’s fitted "
        "background, scaled its signal by q × primary flux / secondary flux, shifted it with zero "
        "padding and added it to the primary. The flux ratio refers to component amplitudes before "
        "window truncation. Seven real windows from the 2015.304 transit have 12 samples, so we "
        "centrally cropped their summed 18-sample donor windows to 12.")
    add(f"Cases share the splits within a realization. M, Mq44 and Mq54 also share donor pairs, "
        f"integer shifts and injected truth, giving paired comparisons of q = 0.49, 0.44 and 0.54. "
        f"S uses q = 0.49. At 2017.5 the requested (E,N) offset is ({D0[0]:.3f}, {D0[1]:.3f}) mas. "
        f"The moving cases use (+10.63, +10.11) mas/yr, giving {params['speed']:.3f} mas/yr toward "
        f"{params['PA']:.3f}°, closest epoch {params['date']:.3f}, signed miss {params['miss']:+.3f} mas. "
        "Only the summed pixel array and the independently built template reach the recovery fitter. "
        "The original fit_double_free function fixes q at 0.5, searches the default signed grid "
        "(−3.6 to +3.6 in 0.15-sample steps) and refines the best solution with Nelder–Mead.")
    add("We applied the relmotion.py estimator independently to the recovered and the injected series. "
        "Within a transit we kept strips within max(3 × scaled MAD, 3 mas) of the median, using "
        "1.4826 × MAD for the scaled MAD. The transit estimate is the arithmetic mean, its SEM the "
        "sample SD divided by √N (99 mas for a single strip). We added 1.5 mas in quadrature, "
        "required year > 2014.75 and absolute transit mean > 40 mas, and fitted the four linear "
        "coefficients by weighted least squares. The two pre-cut transits were injected and fitted "
        "at window level. Truth has its own clipping, weights and selection. Trajectory differences "
        "therefore include changes in which transits are selected. Nonlinear outputs use point "
        "estimates. Closest epoch is 2017.5 − (d·μ)/|μ|² and signed miss is "
        "(dE μN − dN μE)/|μ|. PA differences are wrapped to [−180°, 180°).")

    add('## Replay, achieved trajectories and phases')
    add(f"Rebuilding the LSF from every eligible reference and refitting all {len(source)} real "
        f"windows in 83 transits gives a maximum absolute difference of {max(diff.values()):.3g} "
        f"across all {len(diff)} single, fixed-q, free-q and LSF diagnostic columns. "
        "The raw target windows and astrometry independently reproduced the strip list and the other ten CSV fields. "
        f"The real point fit selects {real['nsel']} transits and gives χ² = {real['chi2']:.3f} "
        f"for {real['nsel']-4} degrees of freedom. The point estimates are ({real['muE']:.4f}, "
        f"{real['muN']:.4f}) mas/yr, {real['speed']:.4f} mas/yr toward {real['PA']:.3f}°, "
        f"closest epoch {real['date']:.4f}, signed miss {real['miss']:+.3f} mas. relmotion.py "
        "quotes medians from Gaussian sampling around the fitted coefficients, accounting for the small difference "
        "from these point estimates.")
    checks = []
    for case in CASES:
        w = accepted[case]
        status = Counter(r['status'] for r in attempts[case])
        e = column(w,'injected')-column(w,'requested')
        checks.append([case,len(attempts[case]),status['ok'],status['no_pair'],status['outside_tolerance'],
                       f"{100*(1-len(w)/len(attempts[case])):.2f}%",f"{e.mean():+.3f}",f"{rms(e):.3f}",
                       f"{max(abs(e)):.3f}", f"{max(abs(e)/column(w,'dw')):.4f}"])
    add("The table compares achieved and requested projections before fitting any motion. The no-pair "
        "column counts strips with fewer than two usable distinct donor stars. All accepted windows "
        "passed an independent recomputation of the projection, source membership, recorded "
        "centroid separation, and 0.2-sample bound.")
    add(table(['Case','Tried','Accepted','No pair','Beyond 0.2','Rejected','Mean Δ (mas)',
               'RMS Δ (mas)','Max abs. Δ (mas)','Max abs. Δ (samples)'], checks))
    add("Motion fitted to the deposited separations gives the following truth distributions "
        "(mean ± sample SD [min, max]). The moving cases have identical truth by construction.")
    add(table(['Quantity','S truth','M / Mq truth'],
              [[f"{k} ({UNITS[k]})",dist(column(static,'truth_'+k)),dist(column(moving,'truth_'+k))]
               for k in ('dE','dN','muE','muN','speed','PA','date','miss')]))
    shifts = [np.max(abs(column(moving,'matched_'+k)-column(moving,'truth_'+k))) for k in QUOTED]
    add("As a selection check, refitting the deposited M separations on exactly the recovered "
        "strips and transits with the recovery weights changes the truth trajectory by at most "
        f"{shifts[0]:.2f} mas/yr in speed, {shifts[1]:.2f}° in direction, "
        f"{shifts[2]:.2f} yr in closest epoch and {shifts[3]:.2f} mas in miss across realizations. "
        "The matched columns in the trajectory CSV give this secondary comparison.")
    w = accepted['M']
    alt = abs(column(w,'cross_sep')-column(w,'injected'))
    phase = (column(w,'c1') - column(w,'target_primary_phase')+.5)%1-.5
    add("As an independent diagnostic after pair selection, we also measured both single donors "
        "with the recovery template. The median, 95th percentile and maximum absolute change in "
        f"the M pair separation are {np.median(alt):.2f}, {np.percentile(alt,95):.2f} and "
        f"{max(alt):.2f} mas. This checks the stability of the assigned positions against changing "
        "the LSF. Both measurements use the same noisy donor pixels. Extreme disagreements limit "
        "the accuracy of the assigned truth for individual windows. Refitting the alternate "
        "centroid separations changes the *truth trajectory* by the following amounts.")
    add(table(['M truth, alternate minus donor-only','Mean ± SD [min, max]'],
              [[f"{k} ({UNITS[k]})", dist((column(moving,'cross_'+k)-column(moving,'truth_'+k)+180)%360-180
                if k=='PA' else column(moving,'cross_'+k)-column(moving,'truth_'+k))] for k in QUOTED]))
    add("The donor-only convention gives a reproducible injected baseline, independent of the "
        "profile used to recover it. The typical centroid discrepancy is small on the scale of "
        "one sample (58.933 mas). The shifts in the table quantify a separate limitation on "
        "assigning astrophysical truth at the much finer quoted trajectory precision. An "
        "alternate centroid fit includes noise and model error of its own.")
    add("Whole-sample shifts preserve both observed donor phases. The closest-pair criterion "
        "reproduces the differential phase for the requested projection up to the discrepancy "
        "above. Absolute primary phases follow the selected field windows. Relative to the real "
        "target’s fitted primary phase on the same strip, the median and 90th percentile wrapped "
        f"absolute phase differences are {np.median(abs(phase)):.3f} and {np.percentile(abs(phase),90):.3f} "
        "sample in M. Exact replay of the target’s absolute primary phase or CCD row would require "
        "additional constraints on donor choice.")

    add('## Recovered minus deposited trajectory')
    add("Each cell is the mean ± sample SD [minimum, maximum] over realizations. The first two rows "
        "are the offset errors at the reference epoch. All four campaigns include every completed "
        "realization, including poor fits.")
    add(table(['Difference','S','M','Mq44','Mq54'],
              [[f"{k} ({unit})",*(dist(column(case_rows[c],'delta_'+k)) for c in CASES)]
               for k,unit in UNITS.items()]))
    add("For a physically static pair the direction of motion, unique closest epoch and signed "
        "miss are undefined. Their S entries above compare the two tiny, finite fitted motions "
        "that arise from donor matching and recovery. These formal differences are ill-conditioned. "
        "The S velocity components and absolute recovered speed test spurious motion directly.")
    nums = column(static,'fit_speed')
    add(f"**Static recovered speed** is {dist(nums)} mas/yr. Counts strictly above "
        "3, 5 and 10 mas/yr are " + ', '.join(f"{sum(nums>v)}/{count}" for v in (3,5,10)) +
        ", respectively. Each realization uses the same observing sequence.")
    add('## Transit selection and fit quality')
    add(table(['Quantity','S','M','Mq44','Mq54'],
              [[label,*(dist(column(case_rows[c],key),2) for c in CASES)] for key,label in
               [('fit_nsel','Selected (recovery)'),('truth_nsel','Selected (truth)'),
                ('selected_only_fit','Selected only by recovery'),('selected_only_truth','Selected only by truth'),
                ('fit_chi2','Recovery χ²'),('fit_reduced','Recovery χ² / dof'),('truth_chi2','Truth χ²')]]))
    add("Degrees of freedom equal the selected count minus four. A sign reversal shared by several "
        "strips can survive median clipping and yield a small within-transit SEM. The following "
        "counts use recovered-selected transits with a mean separation opposite in sign to the "
        "deposited transit mean. The final columns give a diagnostic subset with reduced χ² ≤ 2. "
        "This extra cut is used only in this table.")
    quality = []
    for case in CASES:
        rr = case_rows[case]
        ts = [t for t in transits if t['case_name']==case and t['fitted_selected']]
        inv = [t for t in ts if t['injected_mean']*t['fitted_mean']<0]
        good = [r for r in rr if r['fit_reduced']<=2]
        quality.append([case,f"{len(inv)}/{len(ts)}",f"{len(set(t['rep'] for t in inv))}/{count}",
                        f"{len(good)}/{count}",
                        *(f"{rms(column(good,'delta_'+k)):.2f}" if good and case!='S' else '—' for k in QUOTED)])
    add(table(['Case','Opposite-sign selected transits','Draws with ≥1','Draws with χ²/dof ≤2',
               'Subset RMS speed (mas/yr)','PA (deg)','Epoch (yr)','Miss (mas)'],quality))

    m_by_rep = {r['rep']:r for r in moving}
    extreme = None
    for t in transits:
        if t['case_name'] != 'M' or not t['fitted_selected']:
            continue
        p = m_by_rep[t['rep']]
        dt = t['year'] - 2017.5
        angle = np.deg2rad(t['psi'])
        projected = ((p['fit_dE'] + dt*p['fit_muE'])*np.sin(angle) +
                     (p['fit_dN'] + dt*p['fit_muN'])*np.cos(angle))
        contribution = ((t['fitted_mean']-projected)/np.hypot(1.5,t['fitted_sem']))**2
        if extreme is None or contribution > extreme[0]:
            extreme = contribution, t
    chi, t = extreme
    add(f"The largest single-transit contribution to M χ² is {chi:.1f} (realization {t['rep']}, "
        f"transit {t['tid']}, year {t['year']:.4f}). Its deposited transit mean is "
        f"{t['injected_mean']:+.2f} mas. Recovery gives {t['fitted_mean']:+.2f} mas "
        f"from {len(t['fitted_strips'].split())}/{t['accepted']} strips, with a pre-floor SEM "
        f"of {t['fitted_sem']:.2f} mas.")

    add('## Window errors, including sign reversals')
    add("These distributions use every successfully constructed window, before transit averaging "
        "or selection. Δs is fitted minus deposited separation in mas. Separation bins use the "
        "absolute deposited value. Epoch bins are integer parts of the Julian years. An opposite "
        "sign counts as wrong if the recovered magnitude is at least 10⁻⁶ mas. Fits closer to zero "
        "are counted separately because the nominal zero start is floating-point negative. "
        "All fits enter the error statistics, including zero and wrong-sign fits. The machine-readable "
        "table also contains strict arithmetic opposite-sign counts, extrema, medians and joint "
        "separation-by-epoch bins.")
    def window_table(axis, levels, other):
        z = {(r['case_name'], r[axis]):r for r in bins if r[other]=='all'}
        data = []
        for case in CASES:
            for level in levels:
                s = z.get((case, level))
                if s:
                    data.append([case,level,s['n'],*(f"{s[k]:.2f}" for k in ('mean','sd','rms','abs68')),
                                 f"{s['wrong']} ({100*s['wrong']/s['n']:.1f}%)", s['zero']])
        return table(['Case','Absolute s (mas)' if axis=='abs_s' else 'Year','N','Mean Δs','SD','RMS',
                      '68th pct. abs. Δs','Wrong sign','Zero'],data)
    add(window_table('abs_s',['<20','20–<40','40–<70','70–<100','≥100'],'epoch'))
    add(window_table('epoch',[str(y) for y in range(2014,2020)],'abs_s'))
    add('## Sample windows and limits of inference')
    add(f"![Donor components, summed pixels and blind fitted profiles](out/inject_examples_{seed}.png)")
    add(f"For {n_audited} M windows we independently enumerated all donor pairs and all overlapping integer "
        "shifts. The recorded pair attained the global minimum in each case. Indexing the raw donor "
        "pixels directly also reproduced both saved component arrays to 10⁻⁹ electron. "
        "Shown are first-available-strip examples from M realization 0, chosen nearest to 15 and "
        "120 mas in absolute deposited separation and at the largest absolute error among those strips. "
        "The three deposited → recovered separations (mas) are " +
        ', '.join(f"{e['injected']:+.1f} → {e['fitted']:+.1f}" for e in examples) +
        ". A blended profile can give a close-looking fit with the wrong order of the components.")
    add("Each realization conditions on this field’s donors, scan sequence, pixel noise, and the "
        "adopted linear relative motion. Template splits use fewer stars than the real all-reference "
        "fit. Donors can come from different CCD rows, with different profile shapes, backgrounds, "
        "brightnesses and colours. The scaled sum of two observed noise realizations has different "
        "variance from a single Gaia observation of a pair with the same total flux. Zero padding "
        "truncates the secondary wings, and cropping 18 samples cannot reproduce the acquisition "
        "of a native 12-sample window. Any real acceleration "
        "lies outside the linear-motion test. Only a near-zero-miss moving trajectory was tested.")

    add('## Reproduction and data products')
    add(f"From the root of the repository, the following commands use nine fitting "
        f"workers and one coordinator. The run used Python {sys.version.split()[0]}, NumPy "
        f"{np.__version__}, and SciPy {scipy.__version__}.")
    add(f'''```sh
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$PWD/.mpl" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=${{PYTHON:-python3}}
"$PY" gaia_epoch_images/scripts/inject_run.py --seed {seed} --realizations {count} --workers 9
"$PY" gaia_epoch_images/scripts/inject_analyze.py --seed {seed} --realizations {count}
"$PY" gaia_epoch_images/scripts/relmotion.py gaia_epoch_images/out/imfit_allrow_windows.csv
```''')
    add(f"Re-running the first command resumes complete transit/split transactions in "
        f"gaia_epoch_images/out/inject_seed{seed}.sqlite. A fresh checkout without this generated "
        "database rebuilds all trials. Its window table stores one row for every attempted strip "
        "and case, with donor IDs, centroids, shift, backgrounds and flux scaling inputs, requested, "
        "deposited and recovered separations, and status. The split, example and replay tables "
        "preserve the star partitions, representative component pixels and real-window fits. "
        f"The companion CSVs inject_trajectories_{seed}.csv, inject_transits_{seed}.csv and "
        f"inject_window_errors_{seed}.csv contain per-realization trajectories, per-transit estimates "
        "and retained strips, and binned window residuals. The seed, realization index and transit ID "
        "determine the random stream independently of worker scheduling.")
    (ROOT/'INJECTION_TEST.md').write_text('\n\n'.join(report)+'\n')
