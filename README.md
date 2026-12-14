# zet2Ret — limits to giant planets around ζ² Reticuli

Analysis code for:

> A. Suárez Mascareño (2025), *In space there will be no need to scream: Limits to
> the presence of giant planets in the ζ² Ret system*,
> [arXiv:2510.26483](https://arxiv.org/abs/2510.26483).

The code models 29 years of radial velocities (CES, UCLES, HARPS, PFS) and HARPS
activity indicators (FWHM, dTEMP) of ζ² Ret with nested sampling (dynesty) and
Gaussian processes (spleaf). It tests the RV signal expected from the fictional planet
Calpamos, runs a blind search, and computes detection limits.

## Repository layout

```
.
├── 01_prepare_data.py              # data/SPEC + data/PHOT -> data/rvdata.dat, data/activity.dat
├── 02_habitable_zone.py            # habitable-zone limits (Kopparapu et al. 2014), Table 1
├── 03_fit_activity_model.py        # null model: activity cycle + double-SHO GP, no planets
├── 04_plot_activity_model.py       # Figs. 2, 3, A.1, A.2
├── 05_fit_calpamos.py              # Calpamos test: sinusoid with P ~ N(409, 41) d
├── 06_fit_blind_search.py          # blind search: two sinusoids, 2-3500 d
├── 07_plot_blind_search.py         # Fig. 5 (FIP periodogram)
├── 08_compute_detection_limits.py  # detection limits on a 0.9-4020 d grid (1000 windows)
├── 09_plot_detection_limits.py     # Fig. 6, Table 3
├── 10_injection_recovery.py        # injection-recovery of Calpamos-like signals
├── 11_plot_injection_recovery.py   # Fig. 4
├── routines/
│   ├── prepare_data.py             # readers of the raw data files (used by 01)
│   ├── prepare_data_plots.py       # quick-look plots of the raw data (used by 01)
│   ├── sampler_run_resources.py    # priors for dynesty (prepare_priors)
│   ├── fasterscipydists.py         # fast uniform/normal prior distributions
│   ├── fused_covariance.py         # fast, compiled (numba) set_param of the spleaf covariance
│   ├── fit_outputs.py              # outputs of the fits: diagnostics, histograms, PARAMS/SAMPLES, corner
│   ├── plot_tools.py               # axis style and GLS periodogram panel
│   └── planet_tools.py             # K <-> planet mass conversions
├── data/
│   ├── SPEC/                       # RVs and activity indicators per instrument
│   └── PHOT/                       # TESS and ASAS-SN photometry
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

`results/` and `plots/` are created by the scripts and are not tracked by git.

## Installation

```bash
git clone https://github.com/asmasca/zet2Ret.git
cd zet2Ret
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The code was tested with Python 3.10 and the package versions pinned in
`requirements.txt`. Keep `spleaf` at the pinned version: `routines/fused_covariance.py`
reads its internal structure.

Linux (or WSL on Windows) is recommended for the fits. On Windows the worker
processes are started with "spawn": each one re-imports the script, so start-up
is slower, especially in 08 and 10, which start a new pool for every test.
The scripts work in both cases.

## Reproducing the paper

Run the scripts from the repository root, in numerical order:

```bash
python 01_prepare_data.py
python 02_habitable_zone.py
python 03_fit_activity_model.py
python 04_plot_activity_model.py
python 05_fit_calpamos.py
python 06_fit_blind_search.py
python 07_plot_blind_search.py
python 08_compute_detection_limits.py
python 09_plot_detection_limits.py
python 10_injection_recovery.py
python 11_plot_injection_recovery.py
```

Where each script writes:

| Script | Output |
|---|---|
| 01 | `data/rvdata.dat`, `data/activity.dat`, quick-look plots in `plots/first_look/` |
| 03, 05, 06 | `results/model/<date>/<step>/` (`activity_model`, `calpamos`, `blind_search`): `SAMPLES.dat`, `PARAMS.dat` (median, +err, -err per parameter; last row logZ, logZerr, logZerr), `RUNPLOT.png`, `TRACEPLOT.png`, `SAMPLES_COMP.pdf`, `SAMPLES.pdf/png` |
| 04 | figures in the folder of the most recent `activity_model` run |
| 07 | `fip_2p.pdf/png` in the folder of the most recent `blind_search` run |
| 08 | `results/model/<date>/detection_limits/periods_local_plsub.dat` |
| 10 | `results/model/<date>/injection_recovery/meas_amp_incl.dat` |
| 09, 11 | figures in `plots/` |

The "most recent run" of a step is the newest `results/model/<date>/<step>/` that
contains its results file, so an unfinished run is skipped. `08` and `10` use the
medians of the activity model (first column of `PARAMS.dat` of the most recent `03`
run). Steps 05 and 06 are independent of 08 and 10, which only need 03.

Steps 03 to 10 are CPU-intensive and use `multiprocessing` with all cores but two.
The fits use `routines/fused_covariance.py`, compiled with numba the first time it
is used; each fit script compiles it once before creating the worker pool, so the
workers find it in numba's cache.

All random draws are seeded (`SEED = 42` at the top of each script that uses
random numbers; in 08 and 10, test `i` uses `SEED + i`), so a run can be
repeated exactly with the same package versions.

`08` computes the limits in 1000 period windows, equal in log10, from 0.9 to
4020 d. Check this grid against the one described in the paper before comparing
with Fig. 6.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## License

MIT, see `LICENSE`.
