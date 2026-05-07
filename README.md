# Regional Biases in Arctic Melt Ponds Between CMIP6 Models and Satellite Observations

Code repository for the paper:

> Smith, M. M., Cardinale, C. J., Petty, A. A., & Niehaus, H. (2026). *Regional Biases in Arctic Melt Ponds Between CMIP6 Models and Satellite Observations*. Manuscript submitted to *JGR: Oceans*. https://doi.org/10.22541/essoar.15001935/v1

## Overview

This repository contains the data loading, processing, analysis, and figure generation code used to compare Arctic melt pond concentrations from six CMIP6 models against satellite observations from the Melt Pond Detection Algorithm version 2 (MPD2) applied to Sentinel-3 OLCI data for 2017–2025. The analysis quantifies regional biases in modeled melt pond coverage and examines their implications for sea ice–albedo feedbacks and summer sea ice projections.

## Getting Started

> **Full setup instructions coming soon.**
> This will cover conda/mamba and pip (uv) environment setup, Jupyter kernel registration, and CryoCloud-specific notes.

In the meantime, see the [**Environment**](#environment) section for key dependencies. Each notebook also installs required packages at runtime via `%pip install`.

## Repository Structure

```
.
├── load.py                       # Data loading module (CMIP6, CESM2, grids, derived variables)
├── functions.py                  # Analysis utilities (spatial averaging, ensemble statistics, regridding)
├── CMIP6_load.ipynb              # Notebook: load and regrid CMIP6 model output
├── CESM_load.ipynb               # Notebook: load and regrid CESM2 Large Ensemble output
├── Obs_load.ipynb                # Notebook: load and regrid MPD2, CPOM, SWJTU, and ASI observations
├── CMIP6_MPD2_comp_figures.ipynb # Notebook: generate paper figures (CMIP6 vs. MPD2 comparisons)
├── Obs_melt_comp_figures.ipynb   # Notebook: observational dataset comparisons
├── save_upload_datasets.ipynb    # Notebook: prepare datasets and upload to S3 as NetCDF or zarr
├── upload_nc_to_s3.py            # Script: upload a local .nc file to S3 as NetCDF or zarr
└── files/                        # Supporting grid, area, and region mask files
```

### `load.py`

Core data loading module. Key components:

- **`CMIP6` class** — loads CMIP6 model output from ESGF (via OPeNDAP) and the Pangeo cloud catalog, applies preprocessing (coordinate standardization, time conversion, chunking), and handles regridding to common analysis grids.
- **`CESM` class** — specialized loader for CESM2 Large Ensemble data.
- **Derived variable registry** — computes additional variables on-the-fly: sea ice freeboard (`sifb_d`, `sifb_d2`, `sifb_d3`), true ice thickness (`sit_d`), and ice density (`rhoi`, `rhoi2`).
- **Grid references** — pre-loaded OSISAF EASE2 NH/SH grids, ATL20 polar stereographic grids, NSIDC sea ice regions, and NSIDC cell-area files.
- **`add_corners`** — adds lat/lon corner coordinates needed for conservative regridding with xESMF.
- **`interpolate_na`** — fills NaN values along a dimension using nearest-neighbor or linear interpolation via `scipy.griddata`.
- **`calc_areacello`** — computes grid cell areas from lat/lon corner coordinates.

### `functions.py`

Analysis utility functions. Key components:

- **`load_osisaf`** — loads OSI-SAF monthly sea ice concentration data for the Northern or Southern Hemisphere via OPeNDAP.
- **`spatial_average`** — area-weighted spatial averaging with optional sector selection and regional masking.
- **`composite_coverage_fraction`** — computes time-windowed coverage fraction composites (e.g., 8-day) for sparse datasets.
- **`region_mask`** — applies NSIDC-0780 sea ice region masks (e.g., `Inner_Arctic`, `Beaufort_Sea`).
- **`regrid`** — regrids datasets between grids using xESMF (default: conservative normalized).
- **`calc_anom`** — computes anomalies from climatology with optional standardization and linear detrending.
- **`linear_detrend_xarray`** — removes a linear trend along a dimension using least-squares fitting.
- **`ensemble_mean` / `ensemble_std` / `ensemble_count`** — compute ensemble statistics across models/members.
- **`int_variability`** — estimates internal variability from multi-member ensembles.
- **`sel_model`, `sel_models`, `first_member`, `find_models`** — utilities for selecting specific models or members from multi-model datasets.
- **`normalize_ids`, `drop_sel`, `add_model_coord`** — helpers for managing model/member coordinate labels.
- **`preferred_load_list`, `merge_model_dicts`** — utilities for combining ESGF and Pangeo catalog entries.
- **`to_monthly`** — resamples daily data to monthly frequency.
- **MODIS helpers** (`add_time_from_filename`, `time_from_modis_fname`, `open_modis_mp`) — parse filenames and open MODIS melt pond datasets.
- **`compute_stats`, `bootstrap_point_slope`, `bootstrap_obs_slope`** — slope statistics and bootstrap significance testing for model–observation comparisons.
- **`flatten_pair_to_df`, `add_sic_bins`, `percent_series`** — reshape and bin melt pond / SIC data for grouped analysis.
- **Plotting utilities** (`plot_group`, `plot_bootstrap_slope_grid`, `fill_between_bootstrap`, `plot_model_annual_cycle`, `plot_bias_histogram`, `get_pond_scheme`, `darken`) — reusable figure components used in the figures notebooks.

### `CMIP6_load.ipynb`

Loads and preprocesses CMIP6 model output:

- Connects to ESGF and Pangeo cloud catalogs to retrieve CMIP6 model output.
- Checks variable and model availability for SSP2-4.5 across ESGF and Pangeo.
- Loads melt pond variables (`simpconc`, `simpmass`), freshwater flux terms (`siflfwbot`, `siflfwdrain`), sea ice melt budget terms, and shortwave flux variables.
- Regrids all model output to the EASE2 25 km Northern Hemisphere grid.

### `CESM_load.ipynb`

Loads and preprocesses CESM2 Large Ensemble output:

- Loads melt pond concentration (`apeff_ai`), sea ice thickness, concentration, snow thickness, and shortwave flux variables from CryoCloud shared storage.
- Regrids to the EASE2 25 km Northern Hemisphere grid.

### `Obs_load.ipynb`

Loads and preprocesses observational melt pond and sea ice datasets:

- Downloads ASI-AMSR2 sea ice concentration and regrids to the EASE2 25 km NH grid.
- Loads and regrids CPOM MODIS melt pond observations.
- Loads and regrids Southwest Jiaotong University (SWJTU) MODIS melt pond observations.
- Provides commented-out code for regenerating regridded MPD2 and MPD1 files from native grids.

### `CMIP6_MPD2_comp_figures.ipynb`

Generates the main paper figures comparing CMIP6 models with MPD2 satellite observations:

- Spatial maps of melt pond observations and multi-model mean.
- Mean annual cycles of snow (over sea ice), ice volume, and melt pond area.
- Spatial maps of melt pond concentration differences (model bias).
- Bias histograms and binned comparisons against sea ice concentration.
- Melt pond anomaly correlations and bootstrap significance testing.
- Plausibility Index evaluation.
- Albedo and transmittance correlations.
- Melt pond anomalies and their relationship to seasonal sea ice area loss.

### `Obs_melt_comp_figures.ipynb`

Generates figures comparing multiple melt pond observation datasets (MPD2, CPOM MODIS, SWJTU MODIS), including spatial masking for data quality and cross-dataset consistency checks.

### `save_upload_datasets.ipynb`

Prepares all datasets used in the figures notebooks and publishes them to S3:

- Loads MPD2, MODIS CPOM, MODIS SWJTU, and ASI-AMSR2 SIC from CryoCloud shared storage.
- Loads CMIP6 melt variables per model (melt pond concentration, sea ice thickness, snow thickness, transmittance, albedo).
- Sets standardized metadata attributes (title, dataset, time period, grid, regridding method, source references) on each dataset.
- Saves datasets locally as `.nc` (`save_nc_locally = True`) or uploads directly to S3 as consolidated Zarr stores (`upload_zarr_to_s3 = True`).
- Requires active AWS credentials; use `aws sso login --profile smdc-sso` before running the upload cells.

### `upload_nc_to_s3.py`

Command-line script for uploading a local `.nc` file to S3:

```
# Upload as raw NetCDF
python upload_nc_to_s3.py files/data.nc s3://bucket/path/data.nc

# Convert and upload as zarr store
python upload_nc_to_s3.py files/data.nc s3://bucket/path/data.zarr --zarr
```

- `--zarr` — converts the file to a consolidated Zarr store before uploading.
- `--profile` — AWS credentials profile to use (default: `temp-session`).
- Requires active AWS credentials; on CryoCloud run `./get_aws_temp_creds.sh` first.

## CMIP6 Models

Six models with explicit melt pond schemes are analyzed:

| Model | Institution | Melt Pond Scheme |
|---|---|---|
| ACCESS-CM2 | CSIRO / ARCCSS | Topographic |
| HadGEM3-GC31-LL | Met Office Hadley Centre | Topographic |
| UKESM1-0-LL | Met Office / MOHC | Topographic |
| CESM2 (Large Ensemble) | NCAR | Level ice |
| NorESM2-LM | NCC | Level ice |
| NorESM2-MM | NCC | Level ice |

## Observational Datasets

- **MPD2** — Melt Pond Detection Algorithm version 2 applied to Sentinel-3 OLCI imagery, 2017–2025 (Niehaus et al.). Loaded from CryoCloud shared public storage.
- **CPOM MODIS** — MODIS-based melt pond dataset from the Centre for Polar Observation and Modelling.
- **SWJTU MODIS** — MODIS-based melt pond dataset from Southwest Jiaotong University.
- **OSI-SAF** — EUMETSAT Ocean and Sea Ice Satellite Application Facility sea ice concentration CDR v3.0 (EASE2 250 km grid), loaded via OPeNDAP from the Norwegian Meteorological Institute.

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

## Environment

The notebooks are designed to run on [CryoCloud](https://cryointhecloud.com/), a JupyterHub environment for cryosphere science. Each notebook installs required packages at the top via `%pip install`.

Key dependencies:

- `xarray`, `numpy`, `pandas`, `dask`
- `xesmf` — regridding
- `cf_xarray` — CF convention handling
- `xmip` — CMIP6 preprocessing
- `intake`, `intake-esm`, `intake-esgf` — CMIP6 catalog access
- `esgf-pyclient` — ESGF search
- `regionmask`, `geopandas` — spatial masking
- `cartopy`, `matplotlib`, `cmocean`, `seaborn` — visualization
- `scipy`, `pyproj` — interpolation and projections
