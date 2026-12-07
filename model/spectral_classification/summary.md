# J1932 SOAR/Goodman spectral classification

The normalized Goodman spectrum is consistent with a G/K photosphere. A dwarf gives the lowest template loss. The block comparisons give no robust two-standard-error separation of dwarf, subgiant, and giant templates.

## Single-template fits

| v9.1 gravity bin | MILES | Teff (K) | log g | [Fe/H] | χ² |
|---|---|---:|---:|---:|---:|
| dwarf (log g ≥ 4.0) | s0415 (HD101227) | 5421.0 | 4.68 | -0.4 | 1483.5969259683043 |
| subgiant (3.5 ≤ log g < 4.0) | s0026 (HD003795) | 5355.0 | 3.88 | -0.3 | 1673.0745365750045 |
| giant (log g ≤ 3.0) | s0679 (HD170737) | 5150.0 | 3.0 | -0.67 | 1818.3378895502537 |
| intermediate (3.0 < log g < 3.5) | s0266 (BD-011792) | 4948.0 | 3.05 | -1.05 | 1676.3870836272836 |

| First minus second | Δχ² | Jackknife SE | Δχ² / SE | Interior CV ratio |
|---|---:|---:|---:|---:|
| giant-dwarf | 334.7409635819495 | 284.25508609458063 | 1.1776076487531013 | -0.6767865262166733 |
| subgiant-dwarf | 189.47761060670018 | 158.42500168124215 | 1.1960082600342161 | -0.9867371544667931 |
| giant-subgiant | 145.2633529752493 | 221.82005685538596 | 0.6548702359676732 | 0.434072197706762 |
| intermediate-dwarf | 192.7901576589793 | 237.81304396560316 | 0.8106794919410061 | -1.1283460718871297 |

In each delete-one-block trial the continuum and best template are refitted within each gravity bin. The folds have equal numbers of retained pixels to within one pixel. For cross-validation the held-out region is scored with the training-only coefficients and template choice. The interior folds avoid extrapolating the response at the wavelength limits. The common LSF, shift, and pixel weights are held fixed during the resampling. The ratios describe empirical variation over wavelength, and their maximum values across sensitivity checks do not constitute calibrated Gaussian significances.

The P11 relabeling chooses s0087 as the best giant and gives a giant–dwarf jackknife ratio of 1.3621663272545639.
The GP21 relabeling chooses s0349 as the best giant and gives a giant–dwarf jackknife ratio of 1.7136445121998216.

## 74% source + 26% blend

With |ΔTeff| ≤ 500 K, the minimum-loss pair among 205987 ordered pairs is s0415 + s0962. Their catalog temperatures are 5421.0 K and 4976.0 K. The red-light-weighted template temperature is 5305.3 K.
The 11720 compatible pairs span 3950.54–6201.48 K in red-light-weighted template temperature and 3891.0–6072.0 K in the source template temperature. The giant–dwarf source comparison has a jackknife ratio of 0.7999110926248368.

With |ΔTeff| ≤ 300 K, the minimum-loss pair among 126907 ordered pairs is s0415 + s0960. Their catalog temperatures are 5421.0 K and 5123.0 K. The red-light-weighted template temperature is 5343.52 K.
The 8712 compatible pairs span 3950.54–6144.28 K in red-light-weighted template temperature and 3891.0–6072.0 K in the source template temperature. The giant–dwarf source comparison has a jackknife ratio of 0.7187599309457953.

Each pair is a sum of two resolution-matched MILES spectra with the same wavelength alignment. Each component is scaled by its mean flux over 5600–7150 Å before mixing. The 26% value and band are an approximation for the unresolved blend in the optical red. The two temperature cuts bracket choices for similar stellar colors. The intervals are descriptive library coverage under the 2-SE deletion criterion. The composite temperature is a red-light-weighted mean of template labels. The component temperatures, gravities and abundances depend on the library sampling, temperature cut, adopted light ratio, and the use of a common response and shift.

## Extraction, normalization, and features

The template grid gives FWHM 6.5 Å at 5500 Å and R = 846.1538461538462. Use this stellar LSF for the template comparison. The separate sky-line fits describe slit illumination and include the weak 6364 Å diagnostic.

The templates were convolved from their native 2.50 Å FWHM and integrated over the Goodman wavelength bins. The per-template multiplicative degree-10 Legendre fit accounts for the unknown response, reddening, and continuum shape. The fit uses 4000–7150 Å with the recorded atmospheric, sky-line, and Na D masks. The blue filter edge and far-red bands are outside the fit window. The fractional residual floor is 0.007977923797422109, fitted from the residuals and added in quadrature to the extraction errors. The residual lag-one correlation is 0.6597003958903794. The wavelength-block results account for variation over much larger scales than one pixel.

| Window center (Å) | IRAF S/N per pixel | S/N from differentiated template residuals |
|---|---:|---:|
| 5500 | 118.88751583401641 | 113.08317649295091 |
| 6500 | 133.7578091754782 | 122.35791455471761 |

Each S/N is measured in a ±50 Å window. The first column uses the median ratio of the optimal flux to IRAF sigma. The second divides the median flux by the robust second-difference noise estimate from residuals of the best fit. The residual RMS estimate is tabulated in the JSON.

| Diagnostic window | Giant minus dwarf contribution to χ² at the full fit |
|---|---:|
| Sr II 4077 and Fe I | 2.5212884949015333 |
| CN 4216 and Ca I 4227 | -3.5373383618552907 |
| MgH and Mg I b | 144.32575048095657 |
| Fe and Ca blends | 1.6405316412084545 |
| Ca I 6162 blend | 27.40591511481833 |

Mg b has a pseudo-equivalent width of 3.553762757110718 Å. Na D has a measured blended width of 1.639665674287766 Å. Its interstellar contribution is unresolved, so the Na D cores were masked for all fits. The Sr II core ratio and CN 4216 and Ca I indices sample blends at Goodman resolution. results.json provides per-class index predictions, the spread among nearby library stars, and the shifts when the continuum is estimated from different best class templates. Index Monte Carlo dispersions use the IRAF sigma band and describe measurement noise only.

## Suggested citations and wording

Moderate Balmer absorption together with strong Mg I b indicates a G- or K-type photosphere in the unresolved light. Cite the G- and K-type chapter of Gray & Corbally (2009, `2009ssc..book.....G`) and the empirical low-resolution sequence of Jacoby, Hunter & Christian (1984, `1984ApJS...56..257J`). [Stellar Spectral Classification](https://doi.org/10.1515/9781400833368) [A Library of Stellar Spectra, Figure 2](https://adsabs.harvard.edu/pdf/1984ApJS...56..257J#page=3)

The single-template minimum favors a dwarf, but the spectrum does not distinguish dwarf, subgiant, and giant templates at the 2σ level once residuals are compared by wavelength block and unresolved blending is considered. Cite Sánchez-Blázquez et al. (2006, `2006MNRAS.371..703S`) and Falcón-Barroso et al. (2011, `2011A&A...532A..95F`) for the fits. [MILES library](https://academic.oup.com/mnras/article/371/2/703/1031506) [MILES v9.1](https://doi.org/10.1051/0004-6361/201116842)

The exact atmospheric labels and test statistics are diagnostics. The empirical fits do not determine a source-only MK subtype, calibrated gravity error, or a physical radial velocity.

## Reproduction

Run `python classify_soar_spectrum.py` with `MPLBACKEND=Agg` set if no display is available. Point `--download-dir` to a writable cache and `--outdir` to the desired output directory. The script fetches missing library files into separate cache subdirectories. Set `ADS_API_TOKEN` or pass a previously downloaded raw response with `--ads-json`. The recorded hashes identify all inputs.
