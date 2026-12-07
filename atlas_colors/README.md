# Synthetic ATLAS colors for K and M dwarfs

The fitted blend has $c-o=0.4209$ mag and a 16th–84th percentile interval of about 0.39–0.50 mag. In the Pickles atlas, the K0 V and K2 V templates give 0.39965 and 0.47574 mag. K5 V gives 0.72746 mag, M0 V gives 0.92233 mag, and M2 V gives 1.10214 mag. The fitted blend is bluer than a single ordinary M dwarf. A faint M dwarf can still contribute to the blend. Reddening would increase the synthetic colors, and the templates describe ordinary stars near solar composition. [Pickles (1998)](https://doi.org/10.1086/316197) [STScI Pickles atlas](https://www.stsci.edu/hst/instrumentation/reference-data-for-calibration-and-tools/astronomical-catalogs/pickles-atlas)

The reference colors use the CCD system response in Table 1 of Tonry et al. (2018). The computation weights the flux per wavelength by wavelength times throughput, then divides by the same integral for a flat AB reference spectrum. The script also tests both photon and energy conventions against the SVO profiles. The tabulated SVO detector flag indicates an energy counter, whereas Tonry et al. describe a response derived from CCD quantum efficiency. For the listed dwarfs, the SVO profiles give photon-weighted colors within 0.002 mag of the Tonry passbands. The choice of convention has no bearing on the M-dwarf comparison. [Tonry et al. (2018), Table 1](https://arxiv.org/html/1802.00879#S4.T1) [SVO cyan profile](https://svo2.cab.inta-csic.es/theory/fps/fps.php?ID=Misc%2FAtlas.cyan) [SVO orange profile](https://svo2.cab.inta-csic.es/theory/fps/fps.php?ID=Misc%2FAtlas.orange)

To reproduce, run the following with the project Python interpreter.

```bash
python atlas_dwarf_colors.py /path/to/pickles/dat_uvk cyan.xml orange.xml
```

The Pickles FITS files are in STScI's `dat_uvk` directory and indexed by spectral type in the script. The two SVO links above return the XML input profiles. The Tonry table is included in the analysis directory with wavelength converted from nm to Angstrom and the filters aligned on a common wavelength grid. [STScI Pickles FITS download directory](https://ssb.stsci.edu/trds/grid/pickles/dat_uvk/)
