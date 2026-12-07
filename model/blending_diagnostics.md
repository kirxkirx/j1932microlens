# J1932 blending diagnostics

The imported fit reproduces χ² = 1378.102305773499 on 1218 points from 17 series. The retained rows, eight outliers, error scales and historical medians match the saved reference.

## Zero-blend fits

The primary comparisons retain the reference nonnegative flux constraints. The signed-blend fits allow the constant terms to take either sign.

| Flux constraints | χ² | Δχ² vs. reference | HJD TDB peak | u₀ | t_E (d) |
|---|---:|---:|---:|---:|---:|
| Reference | 1378.102305773499 | 0.0 | 2461134.722024131 | 0.0987160419199822 | 29.83378901839577 |
| ATLAS blend fixed at zero | 1636.551406606517 | 258.44910083301806 | 2461134.9342941428 | 0.15465407575574222 | 22.781564052410545 |
| Every blend fixed at zero | 1651.143164845609 | 273.0408590721099 | 2461134.9329936546 | 0.15467595963668934 | 22.779303120827294 |
| Signed blends | 1377.5218846624634 | -0.5804211110355482 | 2461134.723330167 | 0.09906879060082137 | 29.766704373040955 |
| ATLAS blend fixed at zero, other blends signed | 1532.644046307409 | 154.54174053391012 | 2461134.9116796777 | 0.15550429861916198 | 22.650092569969956 |

The penalty relative to the signed-blend model is Δχ² = 155.12216164494566. An ATLAS-only fit gives Δχ² = 139.79417677702065 on setting all its blends to zero.

## Fixed-u₀ profile

Each grid point refits the peak epoch, timescale and all nonnegative flux coefficients.
Source fractions use the historical ATLAS baselines.

| u₀ | Δχ² | t_E (d) | Orange source fraction | Cyan source fraction |
|---:|---:|---:|---:|---:|
| 0.07 | 64.88021423909868 | 36.58899023619292 | 0.4580843962416011 | 0.4762366407026695 |
| 0.075 | 41.53328936222897 | 35.09083332782829 | 0.4885291635440751 | 0.5048088784347571 |
| 0.08 | 24.35100277656875 | 33.75934513824164 | 0.5190899922218609 | 0.5332013850590613 |
| 0.085 | 12.353817411627915 | 32.56524992757306 | 0.5497999032055277 | 0.5614752211820937 |
| 0.09 | 4.733423737606472 | 31.486664343745336 | 0.580679767093609 | 0.5896668586957157 |
| 0.095 | 0.8251367595401007 | 30.506272365846517 | 0.6117470365230585 | 0.6178072092591563 |
| 0.0987160419199822 | -6.821210263296962e-13 | 29.833789041787075 | 0.6349572930141791 | 0.6386801077359265 |
| 0.1 | 0.09469729762713541 | 29.611774542685254 | 0.642999061708438 | 0.6458785870877487 |
| 0.105 | 2.150645753633171 | 28.79084375771829 | 0.6744566688759642 | 0.673923479252107 |
| 0.11 | 6.588436485365719 | 28.032843875111812 | 0.7061460318364987 | 0.702000386933204 |
| 0.115 | 13.350720249535925 | 27.345716909378304 | 0.7378660904380774 | 0.7294894931324793 |
| 0.12 | 22.43625178155594 | 26.706312903855967 | 0.769825201932333 | 0.7570078101970805 |
| 0.125 | 33.642389540705835 | 26.111003059735463 | 0.8020133686924926 | 0.7846219722903645 |
| 0.13 | 46.85809186976553 | 25.553247400440377 | 0.8344629074070381 | 0.8123291914757625 |
| 0.135 | 63.32877450632577 | 25.036423281523206 | 0.8670922863988781 | 0.8402614786906183 |
| 0.14 | 86.58309723758885 | 24.55541328418384 | 0.8999482182390441 | 0.8686744761598965 |
| 0.145 | 117.50325624614106 | 24.12722133072829 | 0.9325490329208983 | 0.8952474305362684 |
| 0.15 | 157.88680399646682 | 23.740729957255937 | 0.9643751357496423 | 0.9205632038640721 |
| 0.15465407575574222 | 206.05779956423453 | 23.403617316990953 | 0.9939803019651013 | 0.9437584224021122 |
| 0.15467595963668934 | 206.30684091024955 | 23.40207345197197 | 0.9941198830546503 | 0.9438671399182101 |
| 0.155 | 210.01823004162043 | 23.379256329235865 | 0.996187126925797 | 0.9454766480130435 |
| 0.157 | 236.19021044927922 | 23.330396627002884 | 1.0037229086673825 | 0.9491755492407357 |
| 0.16 | 306.85784104153527 | 23.28347381544599 | 1.0089062446978427 | 0.9584247540634613 |
| 0.165 | 514.6400887264069 | 23.191464633493915 | 1.0174472919951385 | 0.9741305116778868 |
| 0.17 | 826.6247363492428 | 23.194798987504303 | 1.0221197387471297 | 0.9818155315300103 |

## ATLAS and Gaia component photometry

Use the inverse conditional variance of each fitted Fs/F_history at the reference geometry. Apply the same weights to historical fluxes to set the band scale. The physical blend is historical total minus source, including the difference between fitted and historical total. ATLAS c 01a is kept in the fit, with no weight in the band average because it contributes only weakly magnified points.

Draw global UTC nights with replacement as in fit_microlensing.bootstrap, preserve all intra-night and cross-survey correlations, keep the errors and mask fixed, and refit the geometry and fluxes for every draw. Joint and survey-only fits use the same draws. Historical ATLAS medians, catalogue magnitudes and combination weights stay fixed.

Successful joint resamples: 300. The maximum differences from the saved geometry samples are [0.0, 0.0, 0.0] in t₀, u₀ and t_E.

| Measurement | Best fit | 16th percentile | Median | 84th percentile | Valid draws |
|---|---:|---:|---:|---:|---:|
| Orange source fraction | 0.6349572932518647 | 0.5469239566992999 | 0.6057723676851716 | 0.6616500522726646 | 300 |
| Cyan source fraction | 0.638680106277585 | 0.5541536330892508 | 0.6182565570616206 | 0.6771418211557845 | 300 |
| Orange source (AB mag) | 15.840097296163087 | 15.795387805771677 | 15.891184963707705 | 16.00214128968838 | 300 |
| Cyan source (AB mag) | 16.243519277315414 | 16.180028726640717 | 16.27880612771116 | 16.397652484409324 | 300 |
| Orange blend (AB mag) | 16.44109939600554 | 16.2065309417629 | 16.357590991784004 | 16.52354367548134 | 300 |
| Cyan blend (AB mag) | 16.86199806498546 | 16.633764973314886 | 16.802299324262798 | 16.984198576776688 | 300 |
| Source c−o (mag) | 0.4034219811523272 | 0.3484924194584499 | 0.38855809191891844 | 0.42169484353791714 | 300 |
| Blend c−o (mag) | 0.4208986689799197 | 0.38827879646290286 | 0.44148078103114763 | 0.5012722210446218 | 300 |
| Blend minus source c−o (mag) | 0.017476687827592485 | -0.033664585777185105 | 0.05225208214061183 | 0.15338068854792772 | 300 |
| Gaia DR4 G blend fraction | 0.3637825678447676 | 0.3333362600194888 | 0.3909076945190351 | 0.4457029214286645 | 300 |
| DR4 blend G (mag) | 16.584263289502207 | 16.36375464666073 | 16.506182816944918 | 16.679162214500305 | 300 |
| Gaia DR3 G blend fraction | 0.3637921511298092 | 0.3333388715280434 | 0.39094053638107096 | 0.4457106597275227 | 300 |
| DR3 blend G (mag) | 16.56349968785001 | 16.34300076392379 | 16.48535661933428 | 16.658418533822097 | 300 |

Interpolate log source fraction in log pivot wavelength from ATLAS c and o to release-specific Gaia G, then scale by each release's native total G. The broad G throughput extends beyond both ATLAS bands. [SVO filter profiles](https://svo2.cab.inta-csic.es/theory/fps/)

## ASAS-SN flux scale

Use the ATLAS-only event fit to measure the source c flux and c-o. Transform the composite PS1 gri to c and o via Tonry et al. (2018), Eq. 2. The source g minus catalogue g is -2.5 log10(f_s,c) plus 0.67 times the source minus composite difference in c-o. For the Gaia synthetic SDSS g anchor add the differential PS1-to-SDSS correction from Tonry et al. (2012), Table 6, using delta(g-r) = delta(c-o)/0.73. The absolute ATLAS-only PS1 g transformation is a cross-check. [ATLAS colour transformation](https://arxiv.org/abs/1802.00879), [PS1 and SDSS colour transformation](https://arxiv.org/abs/1203.0297)

Average Fs and the fitted baseline over the same cameras with Amax >= 2.5, using fixed inverse conditional variances of Fs. A single gain term predicts Fs_measured/Fs_predicted = Fbase_measured/Fbase_catalogue. A constant flux offset changes Fbase without changing Fs. The offsets are phenomenological, and the change in flux scale can include passband and calibration differences.

| Measurement | Best fit | 16th percentile | Median | 84th percentile | Valid draws |
|---|---:|---:|---:|---:|---:|
| Predicted source in PS1 g (mJy) | 0.8794544523744855 | 0.7219147205916173 | 0.8554654339934864 | 0.960363059401025 | 300 |
| Predicted source in SDSS g (mJy) | 0.8418671491966179 | 0.6940788617089483 | 0.8203655145890199 | 0.9251035353886476 | 300 |
| Direct ATLAS to PS1 source (mJy) | 0.8951122655771628 | 0.7347676953110774 | 0.8706961465456284 | 0.9774613700073926 | 300 |
| Source flux, Joint fit (mJy) | 0.8312749978561305 | 0.7338185554071707 | 0.7970139441595607 | 0.8635821766584019 | 300 |
| Source flux, ASAS-SN-only fit (mJy) | 0.8686992636207413 | 0.7378813944948506 | 0.8378677441338737 | 0.9153066518625512 | 300 |
| Source flux / prediction with PS1 anchor | 0.9877706131059936 | 0.8075055509383184 | 0.9805214647315277 | 1.1784193349781316 | 300 |
| Baseline / catalogue with PS1 anchor | 0.7780295315210054 | 0.7622275130011941 | 0.7762010182746408 | 0.7869130765328682 | 300 |
| Difference between the two ratios with PS1 anchor | 0.20974108158498816 | 0.03772687683269997 | 0.1987668127183232 | 0.4068747656279457 | 300 |
| Additive offset after fitting gain (mJy) with PS1 anchor | -0.2923904177649166 | -0.5672054411131273 | -0.27709169309762505 | -0.05259330787616304 | 300 |
| Source flux / prediction with GSPC anchor | 1.031872148057718 | 0.8431955783338891 | 1.0241286274140515 | 1.2486937406249274 | 300 |
| Baseline / catalogue with GSPC anchor | 0.8124332969206323 | 0.7959325273689245 | 0.8105239284647809 | 0.8217096642947873 | 300 |
| Difference between the two ratios with GSPC anchor | 0.21943885113708572 | 0.04085744401977167 | 0.20685548627331568 | 0.4440392283938161 | 300 |
| Additive offset after fitting gain (mJy) with GSPC anchor | -0.29295540888649185 | -0.5928015619918104 | -0.2761563563042728 | -0.05454553355910418 | 300 |

| Camera | Joint source (mJy) | ASAS-SN-only source (mJy) | Joint baseline (mJy) | PS1 baseline deficit (mag) | GSPC baseline deficit (mag) |
|---|---:|---:|---:|---:|---:|
| ASAS-SN g bA | 0.5034014363263402 | 0.5359438720653661 | 1.050985254628084 | 0.30670752417279346 | 0.25972844275189644 |
| ASAS-SN g bE | 0.8412197382229905 | 0.8767240310039301 | 1.0661909733669768 | 0.2911115780173468 | 0.24413249659644976 |
| ASAS-SN g bF | 0.8625827723807274 | 0.8971351194631503 | 0.948848196953958 | 0.4177072397591175 | 0.3707281583382205 |
| ASAS-SN g bi | 0.8430949041332113 | 0.8827613083290994 | 1.0948640457814305 | 0.26229859588387683 | 0.2153195144629798 |
| ASAS-SN g bj | 0.8280946605326893 | 0.8662688963485727 | 1.0969553052215446 | 0.2602267492459376 | 0.21324766782504057 |
| ASAS-SN g bm | 0.8650943038654013 | 0.9013492906655683 | 1.0141469611971083 | 0.34544684725034003 | 0.298467765829443 |
| ASAS-SN g bn | 0.7949804306828737 | 0.8259368179059898 | 1.0874495053497468 | 0.2696763312785819 | 0.2226972498576849 |
| ASAS-SN g bq | 0.6755799832912521 | 0.7013296421220849 | 1.0571488618841407 | 0.3003587149905229 | 0.2533796335696259 |
| ASAS-SN g br | 1.0628858111957784 | 1.0674947106334312 | 1.0628858111957784 | 0.2944825575335237 | 0.24750347611262669 |

There is no independently measured quiescent NMW baseline in the input. The fit uses unfiltered, detection-only fluxes with a V-based zero point. The fitted source fraction is 0.1327654882779792.

## Neighbours and alignment

- The nearest distinct DELVE DR2 entry is 7.272651014335426 arcsec from the adopted event position, with mag_auto_i = 22.390184.
- The nearest distinct NSC DR2 entry is 13.320743984987667 arcsec from the adopted event position, with gmag = 23.125.
- The nearest distinct VHS entry is 13.179367938032282 arcsec from the adopted event position, with japermag3 = 18.315107.
- The nearest distinct DR4 entry is 13.81117222410795 arcsec from the adopted event position, with phot_g_mean_mag = 20.76098.
- The nearest distinct DR3 entry is 13.819971004198376 arcsec from the adopted event position, with phot_g_mean_mag = 20.713493.

The DR4 count has 13892 entries with G ≤ 16.584263289502207 within one degree after removing J1932. The exact spherical-cap area is 3.141512905745537 deg² and the surface density is 4422.073191102547 deg⁻². Under a locally uniform Poisson distribution, the chance of one or more such stars is 0.0010713664676572064 within 1 arcsec and 0.0002679492929134347 within 0.5 arcsec. [Gaia archive documentation](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_archive/sec_cu9arch_intro/ssec_cu9arch_TAP.html)

## Paper text

- Fixing the ATLAS blend fluxes to zero increases χ² by 258.4 and changes the Einstein timescale from 29.8 to 22.8 days on the same data and errors. Fixing all blend fluxes to zero increases χ² by 273.0.
- The fitted source supplies 63.5% of the historical ATLAS orange flux and 63.9% of the cyan flux. The source and blend have c−o = 0.40 and 0.42 mag, with respective 16th–84th percentile intervals 0.35–0.42 and 0.39–0.50 mag from resampling nights.
- Interpolating the ATLAS source fractions to Gaia G gives a blend contribution of about 36% and G ≈ 16.58.
- The Gaia DR4 main source table lists no distinct source within 13.8 arcsec of the adopted event position.
- The density of Gaia DR4 sources at least as bright as the blend gives a chance alignment probability of 0.0011 within 1 arcsec and 0.00027 within 0.5 arcsec.
- Sec. 3.1 replacement — A common magnification curve fits both surveys with independent flux coefficients. The ASAS-SN source flux (0.87 mJy in an ASAS-SN-only fit) agrees with the 0.84–0.88 mJy predicted from an ATLAS-only fit and catalogue colours. The ASAS-SN baselines are 0.26–0.42 mag fainter than the PS1 g counterpart, consistent with additive baseline offsets that change the observed magnitude amplitudes.
- The fitted ASAS-SN and NMW flux ratios describe the individual survey photometry. The unfiltered NMW light curve has no independent quiescent baseline measurement.

Raw download paths, ADQL, mirror fallbacks, exact fit parameters and the per-series uncertainties are in the JSON report.
