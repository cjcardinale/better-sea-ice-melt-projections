"""
Prepare and upload datasets to S3.

Loads all .nc files produced by the load notebooks, sets publication-quality
attributes, then saves locally as .nc or uploads to S3 as zarr.

Usage:
    python save_upload_datasets.py --save           # save locally as .nc
    python save_upload_datasets.py --upload         # upload to S3 as zarr
    python save_upload_datasets.py --save --upload  # both

    # Override paths:
    python save_upload_datasets.py --melt-path /path/to/melt/ --local-save-path /path/to/out/
    python save_upload_datasets.py --upload --bucket my-other-bucket

Requires:
    Active AWS credentials: aws sso login --profile smdc-sso --use-device-code
"""

import argparse
import glob
import os

import s3fs
import xarray as xr
from zarr import consolidate_metadata

# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(description='Save or upload regridded datasets.')
parser.add_argument('--save',   action='store_true',
                    help='Save datasets locally as .nc')
parser.add_argument('--upload', action='store_true',
                    help='Upload datasets to S3 as zarr')
parser.add_argument('--melt-path', default='/home/jovyan/shared-public/ICESat-2-sea-ice/better_output/melt/',
                    help='Path to directory containing regridded .nc files')
parser.add_argument('--local-save-path', default=None,
                    help='Output directory for local .nc saves (default: <melt-path>/melt_paper/)')
parser.add_argument('--bucket', default='cmip6-meltponds-regridded-460212563287-us-west-2-an',
                    help='S3 bucket name')
parser.add_argument('--profile', default='smdc-sso',
                    help='AWS credentials profile (default: smdc-sso)')
args = parser.parse_args()

melt_path       = args.melt_path
local_save_path = args.local_save_path or os.path.join(melt_path, 'melt_paper/')
bucket          = args.bucket

save_nc_locally   = args.save
upload_zarr_to_s3 = args.upload

# ---------------------------------------------------------------------------
# AWS credentials (required only when upload_zarr_to_s3 = True)
# ---------------------------------------------------------------------------

s3 = s3fs.S3FileSystem(profile=args.profile)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def to_float32_data_vars(ds):
    return ds.astype({v: 'float32' for v in ds.data_vars})

def save_local(ds, filename, path=None):
    path = path or local_save_path
    out = os.path.join(path, filename)
    print(f'Saving {out} ...')
    ds = to_float32_data_vars(ds)
    ds.to_netcdf(out)
    print(f'  Done ({os.path.getsize(out)/1e6:.1f} MB)')

def upload_zarr(ds, s3_path, s3, chunks=None):
    store = s3fs.S3Map(root=s3_path, s3=s3)
    ds = to_float32_data_vars(ds)
    if chunks:
        ds = ds.chunk(chunks)
    print(f'Uploading {s3_path} ...')
    ds.to_zarr(store=store, mode='w')
    consolidate_metadata(store)
    print('  Done.')

# ---------------------------------------------------------------------------
# Load observational datasets
# (files produced by Obs_load.ipynb)
# ---------------------------------------------------------------------------

mpd2_regrid = xr.open_mfdataset(melt_path + 'mpd2_daily_regrid*.nc')
mpd2_regrid = mpd2_regrid[['mpf', 'ocf', 'alb_ntbc']]

modis_cpom_regrid = xr.open_dataset(
    melt_path + 'modis/MODIS_Meltpond_Fraction_CPOM_daily_2017-2022_regrid.nc'
)

modis_swjtu_regrid = xr.open_dataset(
    melt_path + 'modis/MODIS_Meltpond_Fraction_SWJTU_8-day_2017-2022_regrid.nc'
)
modis_swjtu_regrid['mpf'] = (
    modis_swjtu_regrid['mpf'] / (modis_swjtu_regrid['sic'] / 100)
).where(lambda x: x <= 1)
modis_swjtu_regrid = modis_swjtu_regrid.drop_vars(['lon_b', 'lat_b'])

asi_regrid = xr.open_mfdataset(
    melt_path + 'asi_daily_regrid_*.nc', join='outer', compat='no_conflicts'
).compute()

# ---------------------------------------------------------------------------
# Attributes — observational datasets
# ---------------------------------------------------------------------------

mpd2_regrid.attrs = {
    'title': 'Daily Arctic melt pond fraction (MPD2) regridded to EASE2 25 km NH',
    'dataset': 'MPD2 – Melt Pond Detection Algorithm v2 (Sentinel-3 OLCI)',
    'time-period': '2017–2025',
    'grid': 'NSIDC EASE-Grid 2.0 Northern Hemisphere (EPSG:6931), 25 km resolution',
    'regridding': 'Conservative (normed) regridding performed using xESMF',
    'source_reference': 'Niehaus et al. (2024), The Cryosphere, https://doi.org/10.5194/tc-18-933-2024',
    'processing_reference': 'Smith et al. (submitted), JGR: Oceans, https://doi.org/10.22541/essoar.15001935/v1',
}
mpd2_regrid['mpf'].attrs = {
    'long_name': 'melt pond fraction',
    'description': 'Fraction of the ice-covered portion of a grid cell that contains melt ponds',
    'units': '1',
}
mpd2_regrid['ocf'].attrs = {
    'long_name': 'open ocean fraction',
    'description': 'Fraction of grid cell covered by open ocean',
    'units': '1',
}
mpd2_regrid['alb_ntbc'].attrs = {
    'long_name': 'broadband albedo',
    'description': 'Broadband surface albedo of Arctic sea ice, representing the fraction of incident shortwave radiation reflected',
    'units': '1',
}

modis_cpom_regrid.attrs = {
    'title': 'Daily Arctic melt pond fraction (MODIS CPOM) regridded to EASE2 25 km NH',
    'dataset': 'CPOM MODIS – Centre for Polar Observation and Modelling, MODIS-based',
    'time-period': '2017–2022',
    'grid': 'NSIDC EASE-Grid 2.0 Northern Hemisphere (EPSG:6931), 25 km resolution',
    'regridding': 'Conservative (normed) regridding performed using xESMF',
    'source_reference': 'Lee et al. (2020), Remote Sensing of Environment, https://doi.org/10.1016/j.rse.2020.111919',
    'processing_reference': 'Smith et al. (submitted, JGR: Oceans, https://doi.org/10.22541/essoar.15001935/v1)',
}
modis_cpom_regrid['mpf'].attrs = {
    'long_name': 'melt pond fraction',
    'description': 'Fraction of the ice-covered portion of a grid cell that contains melt ponds',
    'units': '1',
}

modis_swjtu_regrid.attrs = {
    'title': '8-day Arctic melt pond fraction (MODIS SWJTU) regridded to EASE2 25 km NH',
    'dataset': 'SWJTU MODIS – Southwest Jiaotong University, MODIS-based, 8-day composites',
    'time-period': '2017–2022',
    'grid': 'NSIDC EASE-Grid 2.0 Northern Hemisphere (EPSG:6931), 25 km resolution',
    'note': 'mpf corrected from per-grid-cell to per-sea-ice-area: mpf / (sic/100), capped at 1',
    'regridding': 'Conservative (normed) regridding performed using xESMF',
    'source_reference': 'Xiong & Ren (2023), ISPRS Journal of Photogrammetry and Remote Sensing, https://doi.org/10.1016/j.isprsjprs.2023.01.023',
    'processing_reference': 'Smith et al. (submitted, JGR: Oceans, https://doi.org/10.22541/essoar.15001935/v1)',
}
modis_swjtu_regrid['mpf'].attrs = {
    'long_name': 'melt pond fraction',
    'description': 'Fraction of the ice-covered portion of a grid cell that contains melt ponds (corrected from per-grid-cell)',
    'units': '1',
}
modis_swjtu_regrid['sic'].attrs = {
    'long_name': 'sea ice concentration',
    'description': 'Fraction of grid cell covered by sea ice',
    'units': '1',
}

asi_regrid.attrs = {
    'title': 'Daily Arctic sea ice concentration (ASI-AMSR2) regridded to EASE-Grid 2.0, 25 km Northern Hemisphere',
    'dataset': 'ASI (ARTIST Sea Ice) concentration from AMSR2 (GCOM-W1) passive microwave observations',
    'time_period': '2017–2025',
    'grid': 'NSIDC EASE-Grid 2.0 Northern Hemisphere (EPSG:6931), 25 km resolution',
    'regridding': 'Conservative (normed) regridding performed using xESMF',
    'source_reference': 'Spreen et al. (2008), Journal of Geophysical Research: Oceans, https://doi.org/10.1029/2005JC003384',
    'data_provider': 'University of Bremen sea ice remote sensing group (https://seaice.uni-bremen.de/)',
    'processing_reference': 'Smith et al. (submitted), JGR: Oceans',
}
asi_regrid['sic'].attrs = {
    'long_name': 'sea ice concentration',
    'description': 'Fractional sea ice area per grid cell derived from passive microwave observations using the ASI algorithm',
    'units': 'percent',
}

# ---------------------------------------------------------------------------
# Save / upload observational datasets
# ---------------------------------------------------------------------------

if save_nc_locally:
    os.makedirs(local_save_path, exist_ok=True)
    save_local(mpd2_regrid,       'MPD2_daily_2017-2025.nc')
    save_local(modis_cpom_regrid, 'MODIS_CPOM_daily_2017-2022.nc')
    save_local(modis_swjtu_regrid,'MODIS_SWJTU_8day_2017-2022.nc')
    save_local(asi_regrid,        'ASI_sic_daily_2017-2025.nc')

if upload_zarr_to_s3:
    obs_s3 = f's3://{bucket}/obs/EASE2-N25km'
    upload_zarr(mpd2_regrid,       f'{obs_s3}/MPD2_daily_2017-2025.zarr',       s3, chunks={'time': 30})
    upload_zarr(modis_cpom_regrid, f'{obs_s3}/MODIS_CPOM_daily_2017-2022.zarr', s3, chunks={'time': 30})
    upload_zarr(modis_swjtu_regrid,f'{obs_s3}/MODIS_SWJTU_8day_2017-2022.zarr', s3, chunks={'time': 4})
    upload_zarr(asi_regrid,        f'{obs_s3}/ASI_sic_daily_2017-2025.zarr',    s3, chunks={'time': 30})

# ---------------------------------------------------------------------------
# CMIP6 melt variables — per-model loop
# (files produced by CMIP6_load.ipynb and CESM_load.ipynb)
# ---------------------------------------------------------------------------

models = sorted(
    os.path.basename(f).replace('_simpconc_2017_2025.nc', '')
    for f in glob.glob(melt_path + '*_simpconc_2017_2025.nc')
)
print(f'Found {len(models)} models: {models}')

for model in models:
    print(f'\n--- {model} ---')

    if model != 'LE2':
        model_s3 = f's3://{bucket}/SSP245/EASE2-N25km'
        melt_vars = ['simpconc', 'sit', 'snt', 'transmittance', 'sialbedo']
        var_meta = {
            'simpconc':      ('Melt pond concentration, defined as the percentage of the ice-covered portion of a grid cell that contains melt ponds', 'percent'),
            'sit':           ('Sea ice thickness',                                                    'm'),
            'snt':           ('Snow thickness on sea ice',                                            'm'),
            'transmittance': ('Fraction of incident shortwave radiation transmitted through sea ice', '1'),
            'sialbedo':      ('Sea ice surface albedo',                                               '1'),
        }
    else:
        model_s3 = f's3://{bucket}/SSP370/EASE2-N25km'
        melt_vars = ['simpconc', 'sic', 'sit', 'snt', 'transmittance', 'sialbedo']
        var_meta = {
            'simpconc':      ('Melt pond concentration, defined as the percentage of the ice-covered portion of a grid cell that contains melt ponds', 'percent'),
            'sic':           ('Sea ice concentration',                                                'percent'),
            'sit':           ('Sea ice thickness',                                                    'm'),
            'snt':           ('Snow thickness on sea ice',                                            'm'),
            'transmittance': ('Fraction of incident shortwave radiation transmitted through sea ice (May-September only)', '1'),
            'sialbedo':      ('Sea ice surface albedo (May-September only)',                          '1'),
        }

    var_datasets = []
    for var in melt_vars:
        fpath = melt_path + f'{model}_{var}_2017_2025.nc'
        if os.path.exists(fpath):
            ds = xr.open_dataset(fpath, chunks={'time': 36, 'member_id': 1})
            var_datasets.append(ds)
        else:
            print(f'  Warning: {var} not found, skipping')
    if not var_datasets:
        print('  No files found, skipping model')
        continue

    ds = xr.merge(var_datasets, join='outer', compat='no_conflicts')

    if model != 'LE2':
        ds.attrs = {
            'title': f'CMIP6 sea ice and melt pond variables ({model}, 2017-2025) regridded to EASE2 25 km NH',
            'model': model,
            'experiment': 'SSP2-4.5',
            'time-period': '2017–2025',
            'grid': 'NSIDC EASE-Grid 2.0 Northern Hemisphere (EPSG:6931), 25 km resolution',
            'variables': 'simpconc, sit, snt, transmittance, sialbedo',
            'regridding': 'Conservative (normed) regridding performed using xESMF',
            'processing_reference': 'Smith et al. (submitted, JGR: Oceans, https://doi.org/10.22541/essoar.15001935/v1)',
            'cmip6_reference': 'Eyring et al. (2016), https://doi.org/10.5194/gmd-9-1937-2016',
            'cesm2_le_reference': 'Rodgers et al. (2021), https://doi.org/10.5194/esd-12-139-2021',
        }
    else:
        model = 'CESM2-LE'
        ds.attrs = {
            'title': f'CMIP6 sea ice and melt pond variables ({model}, 2017-2025) regridded to EASE2 25 km NH',
            'model': f'{model} (CESM2 Large Ensemble)',
            'experiment': 'SSP3-7.0',
            'time-period': '2017–2025',
            'grid': 'NSIDC EASE-Grid 2.0 Northern Hemisphere (EPSG:6931), 25 km resolution',
            'variables': 'simpconc, sic, sit, snt, transmittance, sialbedo',
            'regridding': 'Conservative (normed) regridding performed using xESMF',
            'processing_reference': 'Smith et al. (submitted, JGR: Oceans, https://doi.org/10.22541/essoar.15001935/v1)',
            'cmip6_reference': 'Eyring et al. (2016), https://doi.org/10.5194/gmd-9-1937-2016',
            'cesm2_le_reference': 'Rodgers et al. (2021), https://doi.org/10.5194/esd-12-139-2021',
        }

    for var, (desc, units) in var_meta.items():
        if var in ds:
            ds[var].attrs = {'long_name': var, 'description': desc, 'units': units}

    if save_nc_locally:
        save_local(ds, f'{model}_melt_2017-2025.nc')

    if upload_zarr_to_s3:
        upload_zarr(ds, f'{model_s3}/{model}_2017-2025.zarr', s3,
                    chunks={'time': 36, 'member_id': 1})
