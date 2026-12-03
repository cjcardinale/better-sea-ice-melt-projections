# Reproducing Figures from Regional Biases in Arctic Melt Ponds Between CMIP6 Models and Satellite Observations

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24786102.svg)](https://doi.org/10.5281/zenodo.24786102)

Code repository for the paper:

> Smith, M. M., Cardinale, C. J., Petty, A. A., & Niehaus, H. (2026). *Regional Biases in Arctic Melt Ponds Between CMIP6 Models and Satellite Observations*. Submitted to *JGR: Oceans*. Preprint: ESS Open Archive, https://doi.org/10.22541/essoar.15001935/v1

## Overview

This repository contains the data loading, processing, analysis, and figure generation code used to compare Arctic melt pond concentrations from six CMIP6 models against satellite observations from the Melt Pond Detection Algorithm version 2 (MPD2) applied to Sentinel-3 OLCI data for 2017–2025. The analysis quantifies regional biases in modeled melt pond coverage and examines their implications for sea ice–albedo feedbacks and summer sea ice projections.

Regional bias, 2017–2025 (multi-model mean minus MPD2 observations):

June
![CMIP6 melt pond concentration bias vs. MPD2 observations, June 2017–2025](figures/CMIP6-melt-pond-diff_2017-2025_June_obs-unc.png)

July
![CMIP6 melt pond concentration bias vs. MPD2 observations, July 2017–2025](figures/CMIP6-melt-pond-diff_2017-2025_July_obs-unc.png)

Plausibility index, 2018–2025: sea ice state and melt pond area for each model and the multi-model means, relative to observations (outlined cells exceed ±3)
![Plausibility index of sea ice state variables and melt pond area for CMIP6 models, 2018–2025](figures/plausibility_combined.png)

## Environment Setup

### JupyterHub / existing conda environment

If you are working in a shared JupyterHub where the base environment already has most scientific packages (`numpy`, `xarray`, `dask`, `geopandas`, etc.), install the missing packages with pip:

```bash
pip install cf-xarray xesmf esgf-pyclient intake-esgf globus-sdk cmocean xmip beautifulsoup4
```

### Fresh install: conda/mamba (recommended)

`xesmf` and `cartopy` have binary dependencies that conda resolves more reliably than pip. Mamba is a faster drop-in replacement for conda.

```bash
mamba env create -f environment.yml   # or: conda env create -f environment.yml
conda activate better-sea-ice-melt-projections
python -m ipykernel install --user --name better-sea-ice-melt-projections --display-name "better-sea-ice-melt-projections"
```

Then restart JupyterHub/JupyterLab and select the `better-sea-ice-melt-projections` kernel.

### Fresh install: pip/uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
python -m ipykernel install --user --name better-sea-ice-melt-projections --display-name "better-sea-ice-melt-projections"
```

## Repository Structure

```
.
├── load.py                       # Data loading module (CMIP6, CESM2, grids, derived variables)
├── functions.py                  # Analysis utilities (spatial averaging, ensemble statistics, regridding, plotting)
├── CMIP6_load.ipynb              # Notebook: load and regrid CMIP6 model output
├── CESM_load.ipynb               # Notebook: load and regrid CESM2 Large Ensemble output
├── Obs_load.ipynb                # Notebook: load and regrid MPD2, CPOM, SWJTU, and ASI observations
├── CMIP6_MPD2_comp_figures.ipynb # Notebook: generate paper figures (CMIP6 vs. MPD2 comparisons)
├── Obs_melt_comp_figures.ipynb   # Notebook: observational dataset comparisons
├── save_upload_datasets.py       # Script: prepare datasets and save locally or publish to S3 as zarr
├── environment.yml               # Conda/mamba environment specification
├── requirements.txt              # Pip/uv package requirements
├── files/                        # Supporting grid, area, and region mask files
└── figures/                      # Figures used in the paper and supplement (see Figures below)
```

`extra_notebooks/`, `extra_scripts/`, and `extra_figures/` hold exploratory notebooks, scripts, and figures that are not part of the paper (local only; not tracked in git). This includes `extra_scripts/CMIP6_MPD2_prep.ipynb`, a not-yet-used notebook that saves reduced (climatology, Arctic-total, and spatially averaged) data for the figures to `files/prep/`.

### `load.py`

Core data loading module. Key components:

- **`CMIP6` class** — loads CMIP6 model output from the Pangeo cloud catalog (streamed; preferred) and ESGF, applies preprocessing (coordinate standardization, time conversion, chunking), and handles regridding to common analysis grids. ESGF searches are restricted to `project='CMIP6'`, since the ESGF index now also contains CMIP7 data.
  - ESGF files are downloaded to a local cache, `/tmp/esgf_manual` by default (server-local disk, cleared on restart). Set the `ESGF_CACHE_DIR` environment variable before importing `load.py` to use another location, and call `clear_esgf_cache()` to delete the downloads once the regridded output has been saved.
  - `prefer_opendap=True` streams ESGF files with OPeNDAP instead of downloading them (falling back to downloading if OPeNDAP fails); `end_year` skips ESGF files that start after that year. Both are off by default.
- **`CESM` class** — specialized loader for CESM2 Large Ensemble data, either from CryoCloud shared storage or streamed via THREDDS OPeNDAP (`opendap_experiment`, `opendap_time_range`).
- **Derived variable registry** — computes additional variables on-the-fly: sea ice freeboard (`sifb_d`, `sifb_d2`, `sifb_d3`), true ice thickness (`sit_d`), and ice density (`rhoi`, `rhoi2`).
- **Grid references** — pre-loaded OSISAF EASE2 NH/SH grids, ATL20 polar stereographic grids, NSIDC sea ice regions, and NSIDC cell-area files.
- **`calc_areacello`** — computes grid cell areas from lat/lon corner coordinates.

### `functions.py`

Analysis utility functions. Key components:

- **`spatial_average`** — area-weighted spatial averaging with optional sector selection and regional masking.
- **`composite_coverage_fraction`** — computes time-windowed coverage fraction composites (e.g., 8-day) for sparse datasets.
- **`region_mask`** — applies NSIDC-0780 sea ice region masks (e.g., `Inner_Arctic`, `Beaufort_Sea`).
- **`add_corners`** — adds lat/lon corner coordinates needed for conservative regridding with xESMF.
- **`regrid`** — regrids datasets between grids using xESMF (default: conservative normalized).
- **`scale_coords_to_meters`** — converts `x`/`y` coordinates from km to m for plotting.
- **`calc_anom`** — computes anomalies from climatology with optional standardization and linear detrending.
- **`linear_detrend_xarray`** — removes a linear trend along a dimension using least-squares fitting.
- **`ensemble_mean` / `ensemble_std` / `ensemble_count`** — compute ensemble statistics across models/members.
- **`int_variability`** — estimates internal variability from multi-member ensembles.
- **`sel_model`, `sel_models`, `first_member`, `find_models`** — utilities for selecting specific models or members from multi-model datasets.
- **`normalize_ids`, `drop_sel`, `add_model_coord`** — helpers for managing model/member coordinate labels.
- **`preferred_load_list`, `merge_model_dicts`** — utilities for combining ESGF and Pangeo catalog entries.
- **`to_monthly`** — resamples daily data to monthly frequency.
- **MODIS helpers** (`add_time_from_filename`, `time_from_modis_fname`, `open_modis_mp`) — parse filenames and open MODIS melt pond datasets.
- **`compute_stats`** — mean, interquartile range, and count of melt pond concentration per model and sea ice concentration bin.
- **`bootstrap_point_slope`, `bootstrap_obs_slope`** — bootstrap (resampling with replacement) distributions of regression slopes for models and observations, using a fixed sample size matching the observational record so models and observations are comparable.
- **`mae`, `mean_bias`, `plot_mpc_diff_maps`** — error metrics and maps of model minus observed melt pond concentration.
- **`fill_nan`** — fills NaNs from the mean of valid neighbouring cells (used for a line of missing cells in UKESM1-0-LL).
- **`save_prep`** — saves a DataArray/Dataset as compressed float32 netCDF (used by `extra_scripts/CMIP6_MPD2_prep.ipynb`).
- **`flatten_pair_to_df`, `add_sic_bins`, `percent_series`** — reshape and bin melt pond / SIC data for grouped analysis.
- **Plotting utilities** (`plot_group`, `plot_bootstrap_slope_grid`, `fill_between_bootstrap`, `plot_raw_panel`, `plot_anomaly_panel`, `darken`) — reusable figure components used in the figures notebooks.

### `CMIP6_load.ipynb`

Loads and preprocesses CMIP6 model output:

- Connects to ESGF and Pangeo cloud catalogs to retrieve CMIP6 model output.
- Checks variable and model availability for SSP2-4.5 across ESGF and Pangeo.
- Loads melt pond variables (`simpconc`, `simpmass`), freshwater flux terms (`siflfwbot`, `siflfwdrain`), sea ice melt budget terms, and shortwave flux variables.
- Regrids all model output to the EASE2 25 km Northern Hemisphere grid.

### `CESM_load.ipynb`

Loads and preprocesses CESM2 Large Ensemble output:

- Loads melt pond concentration (`apeff_ai`), sea ice thickness, concentration, snow thickness, and shortwave flux variables, either from CryoCloud shared storage (`load_locally = True`) or streamed via THREDDS OPeNDAP (`load_opendap = True`).
- Regrids to the EASE2 25 km Northern Hemisphere grid.

### `Obs_load.ipynb`

Loads and preprocesses observational melt pond and sea ice datasets for a given `year`:

- Downloads and regrids MPD2 (Sentinel-3 OLCI) daily melt pond data from the native 12.5 km polar stereographic grid to the EASE2 25 km NH grid. MPD1 loading code is retained in a commented block but is no longer used.
- Downloads and regrids ASI-AMSR2 sea ice concentration from the native 6.25 km polar stereographic grid to the EASE2 25 km NH grid.
- Loads and regrids CPOM MODIS melt pond observations.
- Loads and regrids Southwest Jiaotong University (SWJTU) MODIS melt pond observations.

Each dataset has its own sub-section — run only the sub-section(s) you need.

### `CMIP6_MPD2_comp_figures.ipynb`

Generates the main paper figures comparing CMIP6 models with MPD2 satellite observations. Reads the published, regridded datasets directly from S3 (anonymous access) rather than local files — see [`save_upload_datasets.py`](#save_upload_datasetspy) below.

An options cell after the imports sets the MPD2 coverage threshold (`DAILY_FRACTION_THRESHOLD`, default 0.2: a grid cell is kept in a month if MPD2 has data on more than 20% of days), whether to include the optional CPOM and SWJTU MODIS products in the 2017–2022 comparison (`INCLUDE_CPOM`, `INCLUDE_SWJTU`; MPD2 is always used), which grid cells that comparison uses (`MASK_CHOICE`: the main MPD2 mask for every dataset, or each dataset's own coverage), and whether to save the paper figures (`SAVE_FIGS`).

- Spatial maps of melt pond observations and multi-model mean (Figure 1).
- Plausibility index (Figure 2).
- Mean annual cycles of melt pond area, sea ice volume, and snow volume (Figures 3, S13, S14), including the MPD2 melt pond area uncertainty.
- Maps of melt pond concentration differences (model bias) vs. MPD2 (Figures 4, 5, S4) and vs. CPOM and SWJTU for 2017–2022 (Figures S5, S6).
- Bias histograms of sea ice concentration and thickness (Figures 6, S7).
- Binned melt pond vs. sea ice concentration (Figures 7, S8, S9, S10).
- Albedo and transmittance anomaly relationships (Figure 8).
- Melt pond area vs. seasonal melt, with bootstrapped slopes (Figures 9, S12).
- Melt pond anomalies and seasonal sea ice area loss (Figure S11).

Some cells produce supporting plots that are not in the paper (e.g. comparison of MPD2 uncertainty methods, an albedo slope bootstrap plot, and a commented-out version of Figure 8 with raw values).

**Resource requirements:** takes ~15 minutes to run end-to-end on a CryoCloud instance with 16 vCPUs and a ~60 GB memory allocation, and uses roughly 30 GB of memory at peak, since it `.compute()`s full multi-model, multi-member CMIP6/CESM2 ensembles into memory rather than operating lazily on Dask arrays. Running this notebook and `Obs_melt_comp_figures.ipynb` at the same time (or alongside other memory-heavy notebooks) in one session can exceed available memory — run them one at a time, or restart the kernel between them.

### `Obs_melt_comp_figures.ipynb`

Generates figures comparing multiple melt pond observation datasets (MPD2, CPOM MODIS, SWJTU MODIS), including spatial masking for data quality and cross-dataset consistency checks (Figures S1–S3). Like the CMIP6 comparison notebook, it reads the published datasets from S3 rather than local files.

### `save_upload_datasets.py`

Prepares all datasets used in the figures notebooks and saves or uploads them:

- Loads MPD2, MODIS CPOM, MODIS SWJTU, and ASI-AMSR2 SIC (produced by `Obs_load.ipynb`) and per-model CMIP6/CESM2 melt variables (produced by `CMIP6_load.ipynb` and `CESM_load.ipynb`) from CryoCloud shared storage.
- Sets standardized metadata attributes (title, dataset, time period, grid, regridding method, source references) on each dataset.
- Can save the finished datasets locally as `.nc`, and/or publish them to S3 as consolidated Zarr stores — this is what the comparison figures notebooks read from.

```bash
python save_upload_datasets.py --save           # save locally as .nc
python save_upload_datasets.py --upload         # upload to S3 as consolidated zarr
python save_upload_datasets.py --save --upload  # both

# Override paths/bucket:
python save_upload_datasets.py --melt-path /path/to/melt/ --local-save-path /path/to/out/
python save_upload_datasets.py --upload --bucket my-bucket --profile my-aws-profile
```

Requires active AWS credentials for `--upload`; run `aws sso login --profile smdc-sso` first. Run with no flags to just build the datasets in memory without saving/uploading (e.g., for interactive use).

## CMIP6 Models

Six models with explicit melt pond schemes are analyzed:

| Model | Institution | Melt Pond Scheme |
|---|---|---|
| ACCESS-CM2 | CSIRO / ARCCSS | Topographic |
| HadGEM3-GC31-LL | Met Office Hadley Centre | Topographic |
| UKESM1-0-LL | Met Office / MOHC | Topographic |
| CESM2 (Large Ensemble; SSP3-7.0, 50 CMIP6-forcing members) | NCAR | Level ice |
| NorESM2-LM | NCC | Level ice |
| NorESM2-MM | NCC | Level ice |

All other models use SSP2-4.5 for 2015 onward.

## Observational Datasets

- **MPD2** — Melt Pond Detection Algorithm version 2 applied to Sentinel-3 OLCI imagery, 2017–2025 (Niehaus et al.). Loaded from CryoCloud shared public storage.
- **CPOM MODIS** — MODIS-based melt pond dataset from the Centre for Polar Observation and Modelling.
- **SWJTU MODIS** — MODIS-based melt pond dataset from Southwest Jiaotong University.
- **ASI-AMSR2** — University of Bremen sea ice concentration, used as the observed sea ice concentration (e.g. melt pond area, binned comparisons, and seasonal sea ice area loss).
- **ICESat-2** — total freeboard (ATL20 polar stereographic grid, Nov 2018–Apr 2025), used for the observed freeboard–albedo relationship (Figure 8).

All observations and model output are regridded to the OSI-SAF EASE2 25 km Northern Hemisphere grid (`files/OSISAF_nh_grid.nc`).

## Figures (`figures/`)

`figures/` contains only the figures used in the paper and supplement (PNGs are tracked; PDF copies are local only). Running `CMIP6_MPD2_comp_figures.ipynb` with `SAVE_FIGS = True` (the default) regenerates Figures 1–9 and S4–S14, overwriting the existing files; `Obs_melt_comp_figures.ipynb` regenerates Figures S1–S3.

| Figure | File | Notebook |
|---|---|---|
| 1 | `multi-model-mean_mpd2_melt-pond_2017-2025` | `CMIP6_MPD2_comp_figures` |
| 2 | `plausibility_combined` | `CMIP6_MPD2_comp_figures` |
| 3 | `mpa_comparison_cmip6_mpd2_2017-2025` | `CMIP6_MPD2_comp_figures` |
| 4, 5, S4 | `CMIP6-melt-pond-diff_2017-2025_{June,July,August}_obs-unc` | `CMIP6_MPD2_comp_figures` |
| 6, S7 | `sic_hist_bias_July_sic_mask_8`, `sit_hist_bias_July_sic_mask_8` | `CMIP6_MPD2_comp_figures` |
| 7, S8, S9 | `lineplot_monthly_{July,June,August}_2panel` | `CMIP6_MPD2_comp_figures` |
| 8 | `albedo_transmittance_anom_corr_detrend_JJA_alt2` | `CMIP6_MPD2_comp_figures` |
| 9 | `melt_pond_vs_melt` | `CMIP6_MPD2_comp_figures` |
| S1 | `mpd2_fraction_days` | `Obs_melt_comp_figures` |
| S2, S3 | `mp_mpd2_cpom_diff_sea_ice`, `mp_mpd2_modis_diff_sea_ice` | `Obs_melt_comp_figures` |
| S5, S6 | `CMIP6-melt-pond-diff_2017-2022_July_{CPOM,SWJTU}` | `CMIP6_MPD2_comp_figures` |
| S10 | `lineplot_monthly_July_2panel_all-obs_2017-2022` | `CMIP6_MPD2_comp_figures` |
| S11 | `mpc_sia_melt_corr` | `CMIP6_MPD2_comp_figures` |
| S12 | `bootstrap_slope_violin` | `CMIP6_MPD2_comp_figures` |
| S13, S14 | `sea-ice-volume_cmip6_2017-2025`, `snow-volume_cmip6_2017-2025` | `CMIP6_MPD2_comp_figures` |

Figures S15 and S16 (sea ice and snow mass budgets) are not yet generated by the code in this repository.

## Supporting Files (`files/`)

| File | Description |
|---|---|
| `NSIDC-0780_SeaIceRegions_NH_v1.0.*` | NSIDC NH sea ice region shapefile |
| `NSIDC-0780_SeaIceRegions_SH-NASA_v1.0.*` | NSIDC SH sea ice region shapefile |
| `NSIDC-0780_SeaIceRegions_PS-N12.5km_v1.0.nc` | NH sea ice regions on 12.5 km polar stereographic grid |
| `NSIDC0771_CellArea_PS_N25km_v1.0.nc` | NH 25 km polar stereographic grid cell areas |
| `NSIDC0771_CellArea_PS_S25km_v1.0.nc` | SH 25 km polar stereographic grid cell areas |
| `OSISAF_nh_grid.nc` / `OSISAF_sh_grid.nc` | OSI-SAF EASE2 grid coordinates |
| `IS2_grid.nc` | ATL20 / ICESat-2 polar stereographic grid |
| `ATL20_grid.nc` | ATL20 grid coordinates |
| `CESM2_grid.nc` | CESM2 native grid |
| `landmask_Arctic_6.250km.nc` | Arctic land mask at 6.25 km resolution |
| `PolStereo_GridCellArea_n6.25km_Arctic.nc` | Arctic 6.25 km polar stereographic cell areas |
| `plausibility-index_2018-2025_subset_7yr-window.nc` | Plausibility index for model subset (2018–2025) |
| `plausibility_petty-2025_melt-models-subset.nc` | Plausibility index from Petty et al. (2025) for model subset |
| `min_members_per_member_id.nc` | Minimum ensemble member counts per model |
