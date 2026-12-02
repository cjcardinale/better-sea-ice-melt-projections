#!/usr/bin/env python
import requests
import numpy as np
import regionmask
import xarray as xr
import geopandas as gp
from importlib.resources import files
import intake
import seaborn as sns; sns.set(style="ticks", color_codes=True)
import warnings
from scipy import signal
import pandas as pd
import xesmf as xe
import cf_xarray as cfxr
import re
import os
from datetime import datetime
from pathlib import Path
from functools import reduce
import rioxarray as rxr
import scipy.stats as stats
import matplotlib.colors as mcolors
from matplotlib.transforms import blended_transform_factory as btf
from typing import Iterable, Union

# ── Setup ──────────────────────────────────────────────────────────────────────

cat_url = "https://cmip6-pds.s3.amazonaws.com/pangeo-cmip6.json"
cat_url2 = "https://storage.googleapis.com/cmip6/cmip6-pgf-ingestion-test/catalog/catalog.json"
col = intake.open_esm_datastore(cat_url)
col2 = intake.open_esm_datastore(cat_url2)

def data_path(file):
    """Return path to a bundled data file."""
    return files('files').joinpath(file)

NH_seaice_regions = gp.read_file(data_path('NSIDC-0780_SeaIceRegions_NH_v1.0.shp'))
SH_seaice_regions = gp.read_file(data_path('NSIDC-0780_SeaIceRegions_SH-NASA_v1.0.shp'))


# ── Observational Data Loading ─────────────────────────────────────────────────

def add_time_from_filename(ds, filename, dset):
    """Add a time coordinate to ds by parsing the date from filename."""
    if dset == 'MPD2':
        match = re.search(r'(\d{8})_1daycomp', os.path.basename(filename))
    if dset == 'MPD1':
        match = re.search(r'mpd1_(\d{8})\.nc', os.path.basename(filename))
    if dset == 'AMSR2':
        match = re.search(r'asi-AMSR2-n6250-(\d{8})-v5', os.path.basename(filename))
    if match:
        date_str = match.group(1)
        date = np.datetime64(datetime.strptime(date_str, "%Y%m%d"))
        ds = ds.expand_dims({'time': [date]})
        return ds
    else:
        raise ValueError(f"Filename does not match expected pattern: {filename}")

def time_from_modis_fname(fname):
    """Extract time from MODIS.Ayyyyddd.MP.tif, returns pandas.Timestamp"""
    fname = Path(fname).name
    token = fname.split(".")[1]
    year = int(token[1:5])
    doy  = int(token[5:8])
    return pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(days=doy - 1)

def open_modis_mp(fname):
    """Open a MODIS melt pond GeoTIFF and return as a Dataset with named bands."""
    da = rxr.open_rasterio(fname, masked=True)
    da = da.assign_coords(band=["mpf", "sic"])
    return da.to_dataset(dim="band")


# ── CMIP6 Catalog and Model Discovery ─────────────────────────────────────────

def find_models(var, exp, col_esgf):
    """Find models with a given variable and experiment in both ESGF and cloud catalogs."""
    model_dict = {'all':{'gn':[],'gr':[],'gr1':[],'gr2':[]},'esgf':{'gn':[],'gr':[],'gr1':[],'gr2':[]},'cloud':{'gn':[],'gr':[],'gr1':[],'gr2':[]}}
    var2 = None
    if var in ['sifb','siitdconc','siitdsnthick','siitdthick']:
        c = col2
    else:
        c = col
    if var == 'sifb_d':
        var = ['sithick','sisnthick']
        var2 = ['sivol','siconc','sisnthick']
    if var == 'sit':
        var = ['sithick']
        var2 = ['sivol','siconc']
    if var == 'sia':
        var = ['siarean']
        var2 = ['siconc']
    if type(var) == str:
        var = [var]
    for grid in ['gn','gr','gr1','gr2']:
        esgf_models = []
        cloud_models = []
        [esgf_models.append(np.array(list(col_esgf.constrain(variable_id=v,experiment_id=exp,grid_label=grid).facet_counts['source_id'].keys()))) for v in var]
        if len(var) == 2:
            esgf_models = [np.intersect1d(esgf_models[0],esgf_models[1])]
        if var2 != None:
            [esgf_models.append(np.array(list(col_esgf.constrain(variable_id=v,experiment_id=exp,grid_label=grid).facet_counts['source_id'].keys()))) for v in var2]
            if len(var2) == 1:
                esgf_models2 = [esgf_models[1]]
            if len(var2) == 2:
                esgf_models2 = [np.intersect1d(esgf_models[1],esgf_models[2])]
            if len(var2) == 3:
                esgf_models2 = [np.intersect1d(np.intersect1d(esgf_models[1],esgf_models[2]),esgf_models[3])]
            esgf_models = [np.union1d(esgf_models[0],esgf_models2[0])]
        model_dict['esgf'][grid] = np.sort(esgf_models[0])

        [cloud_models.append(c.search(variable_id=v,experiment_id=exp,require_all_on=['source_id','member_id']).df.source_id.unique()) for v in var]
        if len(var) == 2:
            cloud_models = [np.intersect1d(cloud_models[0],cloud_models[1])]
        if var2 != None:
            [cloud_models.append(c.search(variable_id=v,experiment_id=exp,require_all_on=['source_id','member_id']).df.source_id.unique()) for v in var2]
            if len(var2) == 1:
                cloud_models2 = [cloud_models[1]]
            if len(var2) == 2:
                cloud_models2 = [np.intersect1d(cloud_models[1],cloud_models[2])]
            if len(var2) == 3:
                cloud_models2 = [np.intersect1d(np.intersect1d(cloud_models[1],cloud_models[2]),cloud_models[3])]
            cloud_models = [np.union1d(cloud_models[0],cloud_models2[0])]
        model_dict['cloud'][grid] = cloud_models[0]
        all_models = np.union1d(esgf_models, cloud_models)
        model_dict['all'][grid] = all_models
    return model_dict

def to_pystr_list(arr):
    """Convert a numpy array to a plain Python list of strings."""
    return arr.astype(str).tolist()

def preferred_load_list(cat_cloud, cat_esgf):
    """Split models into cloud-preferred and ESGF lists based on catalog availability."""
    cloud_models = reduce(np.union1d, [cat_cloud[t].df.source_id.unique() for t in ['tgt', 'awgt', 'aswgt']])
    esgf_models = reduce(np.union1d, [cat_esgf[t].df.source_id.unique() for t in ['tgt', 'awgt', 'aswgt']])
    all_models = np.union1d(cloud_models, esgf_models)
    cloud_subset = np.setdiff1d(all_models, esgf_models)
    return {
        'cloud': to_pystr_list(cloud_subset),
        'esgf': to_pystr_list(esgf_models),
    }

def merge_model_dicts(dict1, dict2):
    """Merge two per-variable model source dicts by taking the union of cloud and ESGF lists."""
    merged = {}
    for var in dict1.keys() | dict2.keys():
        merged[var] = {
            'cloud': to_pystr_list(np.union1d(
                dict1.get(var, {}).get('cloud', []),
                dict2.get(var, {}).get('cloud', [])
            )),
            'esgf': to_pystr_list(np.union1d(
                dict1.get(var, {}).get('esgf', []),
                dict2.get(var, {}).get('esgf', [])
            )),
        }
    return merged


# ── Spatial Operations and Masking ─────────────────────────────────────────────

def region_mask(ds, region='Inner_Arctic'):
    """Mask a dataset to a named sea ice region."""
    ds = ds.copy()
    if 'lat' in ds.coords and 'y' in ds.dims:
        if region in ['Inner Arctic', 'IA']:
            region = 'Inner_Arctic'
        if region == 'Arctic':
            ds_subset = ds.where(ds.lat > 60)
        elif region == 'Antarctic':
            ds_subset = ds.where(ds.lat < -60)
        elif region == 'Inner_Arctic':
            df = NH_seaice_regions
            mask = regionmask.mask_geopandas(df, ds.lon, ds.lat, overlap=False)
            ds_subset = ds.where(mask.isin([0, 1, 2, 3, 4, 5, 6]))
        elif isinstance(region, dict):
            region_key = list(region.keys())[0]
            region_values = list(region.values())[0]
            if region_key == 'Arctic':
                df = NH_seaice_regions
            elif region_key == 'Antarctic':
                df = SH_seaice_regions
            else:
                raise ValueError(f"Unrecognized region dict key: {region_key}")
            mask = regionmask.mask_geopandas(df, ds.lon, ds.lat, overlap=False)
            ds_subset = ds.where(mask.isin(region_values))
        else:
            # If region doesn't match anything, just return unmasked
            ds_subset = ds
    else:
        print('No lat or y dim found: returning dataset')
        ds_subset = ds

    return ds_subset

def _fix_grids(ds, weight):
    """Align grid coordinates between a dataset and its weight array."""
    ds = ds.copy()
    if 'lat' in ds.coords and 'lat' in weight.coords:
        if ds.lat.max().values > 90 or 'time' in ds.lat.dims:
            ds['lat'] = weight.lat
            ds['lon'] = weight.lon
        if weight.y.size != ds.y.size:
            weight = weight.isel(y=slice(0, ds.y.size),
                                 x=slice(0, ds.x.size))
        if ds.isel(y=0).lat.values[0] != weight.isel(y=0).lat.values[0]:
            if weight.lat.isel(y=0, x=0).values > 0:
                weight = weight.reindex(y=list(reversed(weight.y)))
                weight['lat'] = ds.lat
                weight['lon'] = ds.lon
                weight['y'] = ds.y
                weight['x'] = ds.x
            if ds.lat.isel(y=0, x=0).values > 0:
                ds = ds.reindex(y=list(reversed(weight.y)))
                ds['lat'] = weight.lat
                ds['lon'] = weight.lon
                ds['y'] = weight.y
                ds['x'] = weight.x
    if ds.y.values[0] != weight.y.values[0]:
        weight['y'] = ds.y
        weight['x'] = ds.x
    return ds, weight

def spatial_average(ds, weight=None, keep_zeros=True, sector_mean='NH'):
    """Compute a cosine- or area-weighted spatial mean over a polar region."""
    ds = ds.copy()
    if 'lat' in ds.coords and 'y' in ds.dims:
        if sector_mean in ['Inner Arctic', 'IA']:
            sector_mean = 'Inner_Arctic'
        if sector_mean == 'NH':
            ds_subset = ds.where(ds.lat > 0)
            lat = ds.lat.where(ds.lat > 0)
        elif sector_mean == 'SH':
            ds_subset = ds.where(ds.lat < 0)
            lat = ds.lat.where(ds.lat < 0)
        elif sector_mean == 'Arctic':
            ds_subset = ds.where(ds.lat > 60)
            lat = ds.lat.where(ds.lat > 60)
        elif sector_mean == 'Antarctic':
            ds_subset = ds.where(ds.lat < -60)
            lat = ds.lat.where(ds.lat < -60)
        elif sector_mean == 'Inner_Arctic':
            df = NH_seaice_regions
            mask = regionmask.mask_geopandas(df, ds.lon, ds.lat, overlap=False)
            ds_subset = ds.where(mask.isin([0,1,2,3,4,5,6]))
            lat = ds.lat.where(mask.isin([0,1,2,3,4,5,6]))
        elif isinstance(sector_mean, dict):
            if list(sector_mean.keys())[0] == 'Arctic':
                df = NH_seaice_regions
                mask = regionmask.mask_geopandas(df, ds.lon, ds.lat, overlap=False)
                ds_subset = ds.where(mask.isin(list(sector_mean.values())[0]))
                lat = ds.lat.where(mask.isin(list(sector_mean.values())[0]))
        elif isinstance(sector_mean, dict):
            if list(sector_mean.keys())[0] == 'Antarctic':
                df = SH_seaice_regions
                mask = regionmask.mask_geopandas(df, ds.lon, ds.lat, overlap=False)
                ds_subset = ds.where(mask.isin(list(sector_mean.values())[0]))
                lat = ds.lat.where(mask.isin(list(sector_mean.values())[0]))
        else:
            ds_subset = ds
        if not isinstance(weight, xr.DataArray):
            #lat is already a 2D field, so each point is weighted without having to broadcast!
            #if data is on a recticular grid, then we can just weight is by the cosine of lat
            lat = lat.where(ds_subset.notnull())
            weight = np.cos(np.deg2rad(lat))/np.cos(np.deg2rad(lat)).mean('y')
            ds_mean = (ds_subset*weight).mean(['x','y'])
        else:
            #if data is on a curvilinear grid, we need to weight it by the grid-cell area
            #here, we just compute the average over the area where there is data or where
            #sea ice variables are not 0
            ds_subset, weight = _fix_grids(ds_subset, weight)
            if keep_zeros == False:
                ds_mean = ((ds_subset*weight).sum(['x', 'y'], min_count=1)
                            /weight.where(np.logical_and(ds_subset.notnull(), ds_subset>0)).sum(['x','y']))
            else:
                ds_mean = ((ds_subset*weight).sum(['x', 'y'], min_count=1)
                            /weight.where(ds_subset.notnull()).sum(['x','y']))
    return ds_mean

def spatial_average2(ds, weight):
    """Simplified area-weighted spatial mean."""
    return ((ds*weight).sum(['x', 'y'], min_count=1)
            /weight.where(ds.notnull()).sum(['x','y']))

def add_corners(ds):
    """Add corner coordinates (lon_b, lat_b) to a curvilinear grid dataset for conservative regridding."""
    ds2 = ds.copy()
    ds3 = ds.copy()
    if ds.lon.min() >= 0:
        ds2['lon'] = ds.lon - 180
        ds3['lon'] = ds.lon - 180
        lon_correction = 180
    else:
        lon_correction = 0
    ds2['lon'] = ds2.lon.where(ds2.lon > 0)
    ds3['lon'] = ds3.lon.where(ds3.lon < 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds2 = ds2.cf.add_bounds(['lon', 'lat'])
        ds3 = ds3.cf.add_bounds(['lon', 'lat'])
    ds3['lon_bounds'] = ds2.lon_bounds.fillna(0) + ds3.lon_bounds.fillna(0) + lon_correction
    ds3['lon'] = ds.lon
    lat_corners = cfxr.bounds_to_vertices(ds3.lat_bounds.chunk(dict(bounds=-1, y=-1, x=-1)), "bounds", order=None)
    lon_corners = cfxr.bounds_to_vertices(ds3.lon_bounds.chunk(dict(bounds=-1, y=-1, x=-1)), "bounds", order=None)
    ds3 = ds3.assign_coords(lon_b=lon_corners, lat_b=lat_corners)
    ds3 = ds3.rename({'y_vertices': 'y_b', 'x_vertices': 'x_b'}).drop_vars(['lat_bounds', 'lon_bounds'])
    return ds3

def regrid(ds, new_grid=None, method='conservative_normed', sid=None):
    """Regrid a dataset to a new grid using xESMF.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset with lon/lat coordinates.
    new_grid : xr.Dataset, optional
        Target grid.
    method : str
        Regridding method. Ignored for unstructured-grid models, which always
        use 'nearest_s2d'.
    sid : str, optional
        Source model ID. Used to detect unstructured grids (ICON-ESM-LR,
        AWI-CM-1-1-MR, AWI-ESM-1-1-LR).
    """
    unstr_sids = ['ICON-ESM-LR', 'AWI-CM-1-1-MR', 'AWI-ESM-1-1-LR']

    # Fix dateline wrap for structured grids
    if sid not in unstr_sids:
        if ds.lon.isel(x=0).mean() == 360 and ds.lon.isel(x=1).mean() == 1.:
            ds = ds.roll(x=-1, roll_coords=True)

    ds_out = new_grid

    if method == 'bilinear' and sid not in unstr_sids:
        # Mask edge treatment prevents extrapolation artifacts at the ice edge
        if "mask" in ds:
            ds["mask"] = ds["mask"].where(ds["mask"] > 0)
            ds["mask"].loc[dict(y=ds["mask"].y[-1])] = ds["mask"].loc[dict(y=ds["mask"].y[-1])].fillna(0)
        locstream_in = False
        skipna = True
        extrap_method = "nearest_s2d"

    elif method in ['conservative_normed', 'conservative'] and sid not in unstr_sids:
        # Detect and fix the dateline seam before computing corners
        if ("lon_b" in ds.coords) and ((np.abs(ds.lon_b - 180) < 0.5).sum() > ds.y.size):
            lon_diff = np.abs(ds.lon.diff('x'))
            seam_x = int(lon_diff.mean('y').argmax('x').values)
            ds = ds.roll(x=-(seam_x + 1), roll_coords=True)
            ds = add_corners(ds.drop_vars(['lon_b', 'lat_b'], errors="ignore"))
        locstream_in = False
        skipna = True
        extrap_method = None

    elif sid in unstr_sids:
        method = 'nearest_s2d'
        locstream_in = True
        skipna = True
        extrap_method = None

    else:
        locstream_in = False
        skipna = True
        extrap_method = None

    # Fix mask shape mismatch before passing to regridder
    if "mask" in ds:
        if ds["mask"].shape != ds.lon.shape:
            ds["mask"] = ds["mask"].transpose("x", "y")

    regridder = xe.Regridder(
        ds, ds_out, method,
        ignore_degenerate=True,
        extrap_method=extrap_method,
        periodic=True,
        locstream_in=locstream_in
    )

    ds_new = regridder(ds, skipna=skipna)

    if "mask" in ds_new:
        return ds_new.where(ds_new["mask"]).chunk({'y': ds_new.y.size, 'x': ds_new.x.size})
    return ds_new.chunk({'y': ds_new.y.size, 'x': ds_new.x.size})

def daily_coverage_fraction(da):
    """Compute fraction of days per calendar month with valid data at each grid cell.

    For daily datasets (e.g., MPD2, CPOM MODIS). The denominator is the number of
    days per calendar month in the record: a spatial sum over an all-NaN day is 0
    (not NaN), so every day is counted. Use composite_coverage_fraction for
    multi-day composites such as SWJTU MODIS.
    """
    n_days = da.sum(['x', 'y']).groupby('time.month').count()
    return da.groupby('time.month').count() / n_days

def composite_coverage_fraction(ds, var, months, start, end, window_days=8, time_is_midpoint=True):
    """Compute fraction of days with valid data for fixed-window composite datasets.

    Handles composites (e.g., 8-day MODIS) that may straddle month boundaries by
    allocating valid days to the appropriate month proportionally.
    """
    ds_sub = ds.sel(time=slice(start, end))
    ds_sub = ds_sub.where(ds_sub.time.dt.month.isin(months), drop=True)

    valid = ds_sub[var].notnull()

    t = ds_sub.time
    offset_hours = int((window_days - 1) / 2 * 24)
    t0 = t - np.timedelta64(offset_hours, "h") if time_is_midpoint else t
    t1 = t0 + np.timedelta64(window_days, "D")

    t0_M = t0.values.astype("datetime64[M]")
    m0_end = xr.DataArray((t0_M + 1).astype("datetime64[ns]"), coords=t0.coords, dims=t0.dims)

    overlap0 = (xr.ufuncs.minimum(t1, m0_end) - t0) / np.timedelta64(1, "D")
    overlap0 = overlap0.clip(min=0, max=window_days)

    crosses = t1 > m0_end
    overlap1 = xr.where(crosses, window_days - overlap0, 0.0)

    month0 = t0.dt.month
    month1 = (t0 + np.timedelta64(window_days, "D")).dt.month

    valid_days_by_month = []
    for m in range(1, 13):
        contrib0 = xr.where(month0 == m, overlap0, 0.0)
        contrib1 = xr.where(month1 == m, overlap1, 0.0)
        num = (contrib0 + contrib1) * valid
        valid_days_by_month.append(num.sum("time"))

    valid_days = xr.concat(valid_days_by_month, dim="month").assign_coords(month=np.arange(1, 13))

    years = np.unique(ds_sub.time.dt.year.values)
    den = xr.DataArray(
        [sum(pd.Period(f"{y}-{m:02d}").days_in_month for y in years) for m in range(1, 13)],
        dims="month",
        coords={"month": np.arange(1, 13)}
    )

    return (valid_days / den).sel(month=months)

# ── Ensemble Statistics ────────────────────────────────────────────────────────

def ensemble_mean(ds, thresh=1):
    """Compute per-model ensemble mean, requiring at least thresh members."""
    members_count = ds.member_id.groupby(ds.member_id.str.split('split','_').sel(split=0)).count()
    models = members_count.where(members_count >= thresh).dropna('member_id').member_id
    ens_mean = ds.groupby(ds.member_id.str.split('split','_').sel(split=0)).mean()
    ens_mean = ens_mean.sel(member_id=models)
    ens_mean['member_id'] = ens_mean.member_id.astype(dtype='<U25')
    return ens_mean

def ensemble_std(ds, thresh=2):
    """Compute per-model ensemble std dev, requiring at least thresh members."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        members_count = ds.member_id.groupby(ds.member_id.str.split('split','_').sel(split=0)).count()
        models = members_count.where(members_count >= thresh).dropna('member_id').member_id
        ens_std = ds.groupby(ds.member_id.str.split('split','_').sel(split=0)).std('member_id', ddof=1)
        ens_std = ens_std.sel(member_id=models)
        ens_std['member_id'] = ens_std.member_id.astype(dtype='<U25')
    return ens_std

def ensemble_count(ds, rename=True):
    """Count ensemble members per model."""
    members_count = ds.member_id.groupby(ds.member_id.str.split('split','_').sel(split=0)).count()
    members_count['member_id'] = members_count.member_id.astype(dtype='<U25')
    if rename == True:
        members_count = members_count.rename({'member_id':'source_id'})
    return members_count.to_dataset(name='members')

def int_variability(ds, thresh=2, dims='member_id'):
    """Compute intra-ensemble variance per model as a proxy for internal variability."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = ds.dropna(dim='member_id', how='all')
        members_count = ds.member_id.groupby(ds.member_id.str.split('split','_').sel(split=0)).count()
        models = members_count.where(members_count >= thresh).dropna('member_id').member_id
        int_var = ds.groupby(ds.member_id.str.split('split','_').sel(split=0)).std(dims, ddof=1)**2
        int_var = int_var.sel(member_id=models)
        int_var['member_id'] = int_var.member_id.astype(dtype='<U25')
    return int_var

def first_member(ds, keep_member_id=False):
    """Return the first ensemble member per model."""
    first = ds.groupby(ds.member_id.str.split('split','_').sel(split=0)).first()
    first['member_id'] = first.member_id.astype(dtype='<U25')
    return first

def sel_model(ds, sid='CESM2'):
    """Select ensemble members for a single model by source_id prefix."""
    subset = ds.sel(member_id=ds.member_id.str.split('split','_').sel(split=0) == sid)
    return subset

def sel_models(ds: xr.Dataset, sids: Union[str, Iterable[str]], match: str = "prefix") -> xr.Dataset:
    """
    Select members whose member_id matches any of `sids`.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset containing a 'member_id' coordinate.
    sids : str or iterable of str
        Model identifiers to select. With match='prefix', these are compared
        to the text before the first '_' in member_id (e.g., 'CESM2' from
        'CESM2_r1i1p1f1'). With match='contains', they can appear anywhere.
    match : {'prefix','contains'}
        Matching mode. 'prefix' (default) compares only the prefix; 'contains'
        matches substring anywhere in member_id.

    Returns
    -------
    xr.Dataset
        Subset with only the requested models.
    """
    # normalize to list
    if isinstance(sids, (str, bytes)):
        sids = [sids]

    name = ds["member_id"].astype(str)

    if match == "prefix":
        # keep text before the first underscore (no split-version headaches)
        prefix = name.str.replace(r"_.+", "", regex=True)
        mask = prefix.isin(sids)
    elif match == "contains":
        # OR all substring matches
        mask = xr.zeros_like(name, dtype=bool)
        for s in sids:
            mask = mask | name.str.contains(s)
    else:
        raise ValueError("match must be 'prefix' or 'contains'")

    if "member_id" in ds.dims:
        return ds.isel(member_id=mask)
    else:
        mids = ds["member_id"].where(mask, drop=True)
        return ds.sel(member_id=mids)

# ── Time and Anomaly Operations ────────────────────────────────────────────────

def to_monthly(ds):
    """Reshape a time-indexed dataset into (year, month) coordinates."""
    year = ds.time.dt.year
    month = ds.time.dt.month
    # assign new coords
    ds = ds.assign_coords(year=("time", year.data), month=("time", month.data))
    # reshape the array to (..., "month", "year")
    return ds.set_index(time=("year", "month")).unstack("time")

def detrend_gufunc(array, ax):
    """Wrapper around scipy.signal.detrend for use with xr.apply_ufunc."""
    return signal.detrend(array, axis=ax)

def detrend(array):
    """Linearly detrend array"""
    ax = array.get_axis_num('time')
    try:
        dt = xr.apply_ufunc(
            detrend_gufunc, array, ax,
            dask='allowed',
            output_dtypes=[float])
    except ValueError:
        dt = xr.apply_ufunc(
            detrend_gufunc, array.ffill('time', limit=80).bfill('time', limit=80), ax,
            dask='allowed',
            output_dtypes=[float])
    return dt

def linear_detrend_xarray(da, dim='time'):
    """Apply linear detrending along the specified dimension."""
    return xr.apply_ufunc(
        signal.detrend,
        da,
        input_core_dims=[[dim]],
        output_core_dims=[[dim]],
        kwargs={'type': 'linear'},
        dask='parallelized')

def calc_anom(ds, dim='time', stand=False, detrend=True, ens_mean_cli=False):
    """Compute anomalies along a dimension, optionally after detrending and standardizing."""
    if dim == 'time':
        if ens_mean_cli == True:
            if 'member_id' in ds.dims:
                cli = ensemble_mean(ds).groupby('time.month').mean().mean('member_id')
            else:
                cli = ds.groupby('time.month').mean()
        else:
            cli = ds.groupby('time.month').mean()
        if detrend == True:
            ds = linear_detrend_xarray(ds, dim)
            if ens_mean_cli == True:
                if 'member_id' in ds.dims:
                    cli = ensemble_mean(ds).groupby('time.month').mean().mean('member_id')
                else:
                    cli = ds.groupby('time.month').mean()
            else:
                cli = ds.groupby('time.month').mean()
        if stand == True:
            std = ds.groupby('time.month').std()
            anomalies = xr.apply_ufunc(
                lambda x, m, s: (x - m) / s,
                ds.groupby("time.month"), cli, std, dask='allowed')
        else:
            anomalies = ds.groupby("time.month") - cli
        return anomalies
    if dim == 'year':
        if ens_mean_cli == True:
            if 'member_id' in ds.dims:
                cli = ensemble_mean(ds).mean('year').mean('member_id')
            else:
                cli = ds.mean('year')
        else:
            cli = ds.mean('year')
        if detrend == True:
            ds = linear_detrend_xarray(ds, dim)
            if ens_mean_cli == True:
                if 'member_id' in ds.dims:
                    cli = ensemble_mean(ds).mean('year').mean('member_id')
                else:
                    cli = ds.mean('year')
            else:
                cli = ds.mean('year')
        if stand == True:
            std = ds.std('year')
            anomalies = xr.apply_ufunc(
                lambda x, m, s: (x - m) / s,
                ds, cli, std, dask='allowed')
        else:
            anomalies = ds - cli
        return anomalies


# ── Dataset Utilities ──────────────────────────────────────────────────────────

def normalize_ids(ds: xr.Dataset) -> xr.Dataset:
    """Cast member_id and experiment_id to str, expand dims if needed, and deduplicate."""
    for dim in ("member_id", "experiment_id"):
        if dim in ds.coords:
            ds = ds.assign_coords({dim: ds[dim].astype(str)})
            if dim not in ds.dims:
                ds = ds.expand_dims({dim: [str(ds[dim].values)]})
            ds = ds.sortby(dim)
            vals = ds[dim].values
            _, first_idx = np.unique(vals, return_index=True)
            if len(first_idx) != len(vals):
                ds = ds.isel({dim: np.sort(first_idx)})
    return ds

def drop_sel(ds: xr.Dataset, sids=('CESM2-LE',)):
    """Drop models whose member_id prefix matches any of the given sids."""
    if isinstance(sids, (str, bytes)):
        sids = [sids]
    prefix = ds['member_id'].astype(str).str.replace(r'_.+', '', regex=True)
    keep = ~prefix.isin(sids)
    if 'member_id' in ds.dims:
        return ds.isel(member_id=keep)
    else:
        members_to_keep = ds['member_id'].where(keep, drop=True)
        return ds.sel(member_id=members_to_keep)

def add_model_coord(da):
    """Attach a model coordinate derived from the source_id prefix of member_id."""
    model = xr.DataArray(
        [m.split("_")[0] for m in da.member_id.values],
        dims="member_id",
        name="model",
    )
    return da.assign_coords(model=model)


# ── Derived Variables ──────────────────────────────────────────────

def calc_freeboard(sit, snt):
    """Compute snow-ice freeboard from sea ice thickness and snow thickness."""
    rho_w = 1026
    rho_i = 916
    rho_sn = 330
    H_i = sit.where(lambda x: np.abs(x) < 10)
    H_sn = snt.where(lambda x: np.abs(x) < 10)
    sifb_d = H_i * ((rho_w - rho_i)/rho_w) - H_sn * (rho_sn/rho_w)
    ds = sifb_d.to_dataset(name='sifb_d')
    return ds


# ── Statistical Analysis ───────────────────────────────────────────────────────

def compute_stats(df):
    """Compute mean and IQR of simpconc grouped by model and SIC bin."""
    return (
        df.dropna(subset=["sic_bin"])
          .groupby(["model", "sic_bin"])["simpconc"]
          .agg(
              mean="mean",
              q1=lambda s: s.quantile(0.25),
              q3=lambda s: s.quantile(0.75),
              n="size",
          )
          .reset_index()
    )

def bootstrap_point_slope(
    df,
    x_col="simparea_sum",
    y_col="melt",
    year_col="year",
    member_col="member_id",
    model_col="model",
    models=None,
    sample_points=7,
    n_iter=5000,
    seed=None,
    replace=True,
):
    """Bootstrap regression slopes by resampling rows within each CMIP6 model.

    On each of n_iter iterations, sample_points rows are drawn from each model's
    pool of (member_id, year) data points, and a simple linear regression of y_col
    on x_col is fit to that sample. By default rows are drawn **with replacement**
    (a standard bootstrap, consistent with bootstrap_obs_slope). The fixed sample
    size (set to match the length of the observational record) keeps every model on
    equal footing regardless of how many member-year combinations it contributes,
    so the resulting slope distributions are comparable across models and with
    the observations.

    Sampling with replacement also gives a slope spread for models with only one
    ensemble member: without replacement, a pool of exactly sample_points rows is
    drawn in full on every iteration, so the slope never varies.

    Parameters
    ----------
    df : pd.DataFrame
        Long-format DataFrame containing at least model_col, member_col, year_col,
        x_col, and y_col columns. One row per (model, member, year).
    x_col : str
        Column to use as the predictor variable. Default "simparea_sum".
    y_col : str
        Column to use as the response variable. Default "melt".
    year_col : str
        Column identifying the year of each observation. Used to deduplicate rows.
    member_col : str
        Column identifying the ensemble member. Used to deduplicate rows.
    model_col : str
        Column identifying the model. Slopes are estimated separately per model.
    models : list of str, optional
        Subset of models to include. If None, all unique values in model_col are used
        (sorted alphabetically).
    sample_points : int
        Number of rows to draw per model per bootstrap iteration. Models with fewer
        than sample_points rows are skipped (slope left as NaN for that iteration).
        Default 7.
    n_iter : int
        Number of bootstrap iterations. Default 5000.
    seed : int or None
        Seed for the random number generator. Pass an integer for reproducibility.
    replace : bool
        Sample with replacement (default True, standard bootstrap). False gives the
        earlier subsampling (without replacement) behavior.

    Returns
    -------
    xr.DataArray
        Shape (n_iter, len(models)), dims ("bootstrap", "model"). Each value is the
        OLS slope from one sample of one model. NaN where a model had too few
        points, where the sampled values were not finite, or where the sample had
        fewer than 2 unique x values (slope undefined).
    """
    rng = np.random.default_rng(seed)
    need = [model_col, member_col, year_col, x_col, y_col]
    df0 = df[need].dropna().copy()
    df0 = df0.drop_duplicates(subset=[model_col, member_col, year_col])
    if models is None:
        models = sorted(df0[model_col].unique().tolist())
    out = np.full((n_iter, len(models)), np.nan, dtype=float)
    # filter each model's rows once, outside the bootstrap loop (same rows, same order,
    # and the same random draws as filtering inside the loop, so results are unchanged)
    model_dfs = {m: df0[df0[model_col] == m] for m in models}
    for b in range(n_iter):
        for j, m in enumerate(models):
            mdf = model_dfs[m]
            if len(mdf) < sample_points:
                continue
            sub = mdf.sample(n=sample_points, replace=replace, random_state=rng.integers(0, 2**32 - 1))
            x = sub[x_col].to_numpy()
            y = sub[y_col].to_numpy()
            if np.isfinite(x).sum() < 2 or np.isfinite(y).sum() < 2:
                continue
            # with replacement, a sample can repeat one point; the slope is undefined
            # (and linregress raises) if all x values are identical
            if np.unique(x).size < 2:
                continue
            res = stats.linregress(x, y)
            out[b, j] = res.slope
    return xr.DataArray(
        out,
        dims=("bootstrap", "model"),
        coords={"bootstrap": np.arange(n_iter), "model": models},
        name="slope",
    )

def bootstrap_obs_slope(df,
    x_col="simparea_sum",
    y_col="melt",
    sample_points=None,
    n_iter=5000,
    replace=True,
    seed=None,
):
    """Bootstrap regression slopes from a single observational dataset.

    Implements a classic resample-with-replacement bootstrap (replace=True by default)
    over all available (x_col, y_col) pairs in df. On each of n_iter iterations, a
    random sample of sample_points rows is drawn and a simple linear regression is fit;
    the resulting slope distribution quantifies sampling uncertainty in the observed
    relationship. Unlike bootstrap_point_slope (which subsamples without replacement to
    equalize across models), this function samples with replacement so the full
    variability of the observational record informs each bootstrap draw.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing at least x_col and y_col. Rows with NaN in either column
        are dropped before bootstrapping.
    x_col : str
        Column to use as the predictor variable. Default "simparea_sum".
    y_col : str
        Column to use as the response variable. Default "melt".
    sample_points : int or None
        Number of rows to draw per iteration. If None (default), uses all available
        rows so each draw is a same-size resample of the full dataset.
    n_iter : int
        Number of bootstrap iterations. Default 5000.
    replace : bool
        Whether to sample with replacement. True (default) gives the classic bootstrap;
        False gives a permutation-style subsampling bootstrap. If False, sample_points
        must not exceed the number of available rows.
    seed : int or None
        Seed for the random number generator. Pass an integer for reproducibility.

    Returns
    -------
    xr.DataArray
        Shape (n_iter,), dim "bootstrap". Each value is the OLS slope from one
        bootstrap draw. Iterations where all sampled x values are identical (slope
        undefined) are left as NaN.

    Raises
    ------
    ValueError
        If fewer than 2 non-NaN rows are available, or if replace=False and
        sample_points exceeds the number of available rows.
    """
    rng = np.random.default_rng(seed)
    df0 = df[[x_col, y_col]].dropna().reset_index(drop=True)
    n_avail = len(df0)
    if sample_points is None:
        sample_points = n_avail
    if n_avail < 2:
        raise ValueError("Need at least 2 points for regression.")
    if not replace and n_avail < sample_points:
        raise ValueError("Not enough points to sample without replacement.")
    x_all = df0[x_col].to_numpy()
    y_all = df0[y_col].to_numpy()
    out = np.full(n_iter, np.nan)
    for b in range(n_iter):
        idx = rng.choice(n_avail, size=sample_points, replace=replace)
        x = x_all[idx]
        y = y_all[idx]
        if np.unique(x).size < 2:
            continue
        out[b] = stats.linregress(x, y).slope
    return xr.DataArray(
        out,
        dims=("bootstrap",),
        coords={"bootstrap": np.arange(n_iter)},
        name="slope",
    )


# ── Plotting Helpers ───────────────────────────────────────────────────────────

def is_leftmost(ax):
    """Return True if ax is in the leftmost column of its subplot grid."""
    ss = ax.get_subplotspec()
    return ss.colspan.start == 0

def select_month_positive(da, month):
    """Select a specific month and keep only positive values."""
    return da.where(da.time.dt.month == month, drop=True).where(da > 0)

def flatten_pair_to_df(sic, simpconc, model_name):
    """Flatten two co-located DataArrays into a long-form DataFrame."""
    sic_vals = sic.values.ravel()
    simp_vals = simpconc.values.ravel()
    valid = ~(np.isnan(sic_vals) | np.isnan(simp_vals))
    return pd.DataFrame({
        "sic": sic_vals[valid],
        "simpconc": simp_vals[valid],
        "model": model_name,
    })

def add_sic_bins(df, bin_width=10, sic_min=0, sic_max=100):
    """Bin sea ice concentration values into fixed-width intervals."""
    bins = np.arange(sic_min, sic_max + 1e-9, bin_width)
    centers = (bins[:-1] + bins[1:]) / 2
    out = df.copy()
    out["sic_bin"] = pd.cut(
        out["sic"],
        bins=bins,
        labels=centers,
        include_lowest=True,
        right=False,
    )
    return out, centers

def build_obs_df(sic, mpf, month, label, mask=None):
    """Build a long-form DataFrame of observed SIC vs. melt pond concentration.

    Steps:
      1. Select the target month from the SIC data and drop non-positive SIC
         values (open-water / missing cells are excluded).
      2. Select the same month from the melt pond fraction data, apply the
         coverage mask for that month (if given), keep only positive pond
         fractions, and multiply by 100 to convert from fraction (0--1) to percent.
      3. Align the two arrays in time, flatten both to 1-D, drop any grid cells
         where either value is NaN, and label every row with `label`.

    Parameters
    ----------
    sic : xr.DataArray
        Monthly sea ice concentration (%) with a 'time' dimension (e.g., ASI).
    mpf : xr.DataArray
        Monthly melt pond fraction per sea ice area (0--1), on the same grid.
    month : int
        Calendar month (5--9) to select.
    label : str
        Value for the 'model' column (the line label in the plots).
    mask : xr.DataArray of bool, optional
        Coverage mask with a 'month' dimension; cells where False are dropped.

    Returns
    -------
    pd.DataFrame
        Columns: 'sic' (%), 'simpconc' (%), 'model' (== label).
    """
    sic_obs = select_month_positive(sic, month)
    mpf_obs = mpf.where(mpf.time.dt.month == month, drop=True)
    if mask is not None:
        mpf_obs = mpf_obs.where(mask.sel(month=month, drop=True))
    mpf_obs = mpf_obs.where(mpf_obs > 0) * 100  # fraction (0--1) -> percent
    # match years and dimension order before flattening; x/y are excluded from
    # alignment because both datasets are on the same grid
    sic_obs, mpf_obs = xr.align(sic_obs, mpf_obs, join='inner', exclude=['x', 'y'])
    mpf_obs = mpf_obs.transpose(*sic_obs.dims)
    if sic_obs.shape != mpf_obs.shape:
        raise ValueError(f"SIC {sic_obs.shape} and melt pond {mpf_obs.shape} arrays do not match")
    return flatten_pair_to_df(sic_obs, mpf_obs, label)


def build_model_df(sic, simpconc, model, month, mask=None):
    """Build a long-form DataFrame of modelled SIC vs. melt pond concentration.

    sic and simpconc hold all models concatenated along a 'member_id'
    dimension. Because not every ensemble member necessarily has both SIC and
    simpconc output, only the member IDs present in *both* arrays are kept
    before flattening.

    Parameters
    ----------
    sic, simpconc : xr.DataArray
        Model sea ice concentration (%) and melt pond concentration (%).
    model : str
        Model identifier (e.g. 'ACCESS-CM2') used to subset member_id.
    month : int
        Calendar month (5--9) to select.
    mask : xr.DataArray of bool, optional
        Coverage mask with a 'month' dimension applied to simpconc.

    Returns
    -------
    pd.DataFrame
        Columns: 'sic' (%), 'simpconc' (%), 'model' (== model).
    """
    sic_model = select_month_positive(sel_model(sic, model), month)
    simpconc_model = select_month_positive(sel_model(simpconc, model), month)
    if mask is not None:
        simpconc_model = simpconc_model.where(mask.sel(month=month, drop=True))
    # Restrict to members present in both SIC and simpconc to keep arrays aligned
    shared = np.intersect1d(sic_model.member_id, simpconc_model.member_id)
    return flatten_pair_to_df(sic_model.sel(member_id=shared),
                              simpconc_model.sel(member_id=shared), model)


def build_all_data(model_order, month, model_sic, model_simpconc, obs, model_mask=None):
    """Concatenate model and observation DataFrames for the binned line plots.

    Calls build_model_df for each model in model_order and build_obs_df for
    each entry in obs, and returns a single DataFrame ready for
    add_sic_bins -> compute_stats -> plot_group.

    Parameters
    ----------
    obs : list of dict
        One dict per observation line with keys 'sic', 'mpf', 'label', and
        optionally 'mask' (see build_obs_df).
    model_mask : xr.DataArray of bool, optional
        Coverage mask applied to model simpconc (see build_model_df).

    Returns
    -------
    pd.DataFrame
        Columns: 'sic' (%), 'simpconc' (%), 'model'.
    """
    return pd.concat(
        [build_model_df(model_sic, model_simpconc, m, month, mask=model_mask) for m in model_order]
        + [build_obs_df(o['sic'], o['mpf'], month, o['label'], mask=o.get('mask')) for o in obs],
        ignore_index=True
    )

def percent_series(group_df, centers):
    """Convert bin counts to percentages of the total."""
    counts = group_df.set_index("sic_bin")["n"].reindex(centers, fill_value=0.0)
    total = counts.sum()
    return 100.0 * counts / total if total > 0 else counts

def extract_errorbar_parts(sub):
    """Extract x, mean, and IQR arrays from a stats DataFrame subset."""
    x = sub["sic_bin"].astype(float).to_numpy()
    y = sub["mean"].to_numpy()
    q1 = sub["q1"].to_numpy()
    q3 = sub["q3"].to_numpy()
    yerr = np.vstack([
        np.clip(y - q1, 0, None),
        np.clip(q3 - y, 0, None),
    ])
    return x, y, yerr

def plot_group(ax, stats_df, obs_stats, models, centers, colors, title,
               top_y=0.98, step=0.055, fs=11, y_max=60):
    """Plot errorbar lines for each model plus observations on a single axes.

    obs_stats is either a single stats DataFrame (drawn in black, labelled
    "observations (sic=ASI)") or a list of dicts, one per observation line,
    with keys 'stats' (DataFrame), 'label', 'color', and optional 'fmt'.
    Bin-percentage text rows are stacked below the model rows in list order.

    y_max sets the top of the 5 % minor ticks (default 60). Setting ticks also
    extends the y-axis to at least y_max; raise it for datasets with larger
    melt pond concentrations.
    """
    trans = btf(ax.transData, ax.transAxes)
    for i, model in enumerate(models):
        sub = stats_df[stats_df["model"] == model].sort_values("sic_bin")
        if sub.empty:
            continue
        x, y, yerr = extract_errorbar_parts(sub)
        ax.errorbar(
            x, y, yerr=yerr,
            fmt="-o", capsize=3, linewidth=2.0, markersize=5,
            color=colors[model], alpha=0.85, label=model
        )
        pct = percent_series(sub, centers)
        y_text = top_y - i * step
        for x_c, p in zip(centers, pct.to_numpy()):
            if p > 0:
                ax.text(
                    float(x_c), y_text, f"{p:.0f}%",
                    ha="center", va="top",
                    fontsize=fs, color=colors[model],
                    transform=trans, clip_on=False
                )
    if isinstance(obs_stats, pd.DataFrame):
        obs_lines = [dict(stats=obs_stats, label="observations (sic=ASI)", color="k")]
    else:
        obs_lines = obs_stats
    for j, obs in enumerate(obs_lines):
        if obs["stats"].empty:
            continue
        x_obs, y_obs, yerr_obs = extract_errorbar_parts(obs["stats"])
        ax.errorbar(
            x_obs, y_obs, yerr=yerr_obs,
            fmt=obs.get("fmt", "-o"), capsize=3, linewidth=2.0, markersize=5,
            color=obs["color"], alpha=0.9, label=obs["label"]
        )
        obs_pct = percent_series(obs["stats"], centers)
        obs_y = top_y - (len(models) + j) * step
        for x_c, p_obs in zip(centers, obs_pct.to_numpy()):
            if p_obs > 0:
                ax.text(
                    float(x_c), obs_y, f"{p_obs:.0f}%",
                    ha="center", va="top",
                    fontsize=fs, color=obs["color"],
                    transform=trans, clip_on=False
                )
    ax.set_title(title, fontsize=15)
    ax.set_xlabel("Sea ice concentration [%]", fontsize=15)
    ax.set_xticks(np.arange(0, 110, 10))
    ax.set_yticks(np.arange(0, y_max + 5, 5), minor=True)
    ax.grid(True)

def plot_lineplot_2panel(stats_df, obs_lines, topo_models, level_models, centers, colors,
                         step=0.04, fs=13, legend_ncol=4, y_max=60):
    """Two-panel binned MPC vs. SIC line plot: topographic (left), level ice (right).

    obs_lines is passed through to plot_group (a single stats DataFrame or a
    list of observation-line dicts). Legend entries from both panels are merged
    into one figure-level legend below the panels. y_max (top of the minor
    ticks, default 60) is applied to both panels, which share the y-axis.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from matplotlib import pyplot as plt_local
    fig, (axL, axR) = plt_local.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)

    plot_group(axL, stats_df, obs_lines, topo_models, centers, colors,
               title="Topographic", top_y=0.995, step=step, fs=fs, y_max=y_max)
    plot_group(axR, stats_df, obs_lines, level_models, centers, colors,
               title="Level ice", top_y=0.995, step=step, fs=fs, y_max=y_max)

    axL.set_ylabel("Melt pond concentration [%]", fontsize=15)
    axL.tick_params(labelsize=15)
    axR.tick_params(labelsize=15)

    handles, labels = axL.get_legend_handles_labels()
    h2, l2 = axR.get_legend_handles_labels()
    for h, l in zip(h2, l2):
        if l not in labels:
            handles.append(h)
            labels.append(l)

    fig.legend(handles, labels, loc="lower center", ncol=legend_ncol, frameon=True,
               bbox_to_anchor=(0.5, -0.035), fontsize=14)
    # rect=[left, bottom, right, top] reserves the bottom 6 % for the figure-level legend
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    return fig


def plot_binned_mpc_sic(month, model_sic, model_simpconc, obs_lines, topo_models, level_models,
                        colors, model_mask=None, bin_width=10, sic_min=0, sic_max=100,
                        step=0.04, legend_ncol=4, y_max=60):
    """Build, bin, and plot MPC vs. SIC for the models and one or more observation lines.

    Runs build_all_data -> add_sic_bins -> compute_stats -> plot_lineplot_2panel.

    Parameters
    ----------
    month : int
        Calendar month (5--9) to plot.
    model_sic, model_simpconc : xr.DataArray
        Model sea ice concentration (%) and melt pond concentration (%).
    obs_lines : list of dict
        One dict per observation line with keys 'sic', 'mpf', 'label', 'color',
        and optionally 'mask' and 'fmt' (see build_obs_df and plot_group).
    model_mask : xr.DataArray of bool, optional
        Coverage mask applied to the model melt pond concentration.
    y_max : float
        Top of the 5 % minor y-ticks (default 60); the y-axis extends to at least this.

    Returns
    -------
    fig : matplotlib.figure.Figure
    stats_df : pd.DataFrame
        Mean, IQR, and count of melt pond concentration per model/obs and SIC bin.
    """
    df = build_all_data(topo_models + level_models, month, model_sic, model_simpconc,
                        obs=obs_lines, model_mask=model_mask)
    df, centers = add_sic_bins(df, bin_width=bin_width, sic_min=sic_min, sic_max=sic_max)
    stats_df = compute_stats(df)
    obs_plot = [dict(stats=stats_df[stats_df["model"] == o['label']].sort_values("sic_bin"),
                     label=o['label'], color=o['color'], fmt=o.get('fmt', '-o'))
                for o in obs_lines]
    fig = plot_lineplot_2panel(stats_df, obs_plot, topo_models, level_models, centers, colors,
                               step=step, legend_ncol=legend_ncol, y_max=y_max)
    return fig, stats_df


def mae(model, obs, dims=('x', 'y')):
    """Mean absolute error of model relative to obs, in the units of the data
    (percentage points for melt pond concentration in %).

    Uses all cells where both fields are valid, including obs = 0. No area
    weighting is applied because the EASE2 grid is equal-area.
    """
    valid = model.notnull() & obs.notnull()
    return np.abs(model - obs).where(valid).mean(dims)


def mean_bias(model, obs, dims=('x', 'y')):
    """Mean bias (model - obs) in the units of the data (percentage points for
    melt pond concentration in %). Positive means the model has too much.

    Uses all cells where both fields are valid. Over- and underestimates in
    different cells cancel, unlike in MAE.
    """
    valid = model.notnull() & obs.notnull()
    return (model - obs).where(valid).mean(dims)


def plot_mpc_diff_maps(model_cli_em, obs_cli, month, member_order, hatch_threshold=None,
                       obs_panel_label='Observations', diff_levels=np.arange(-30, 35, 5),
                       obs_levels=np.arange(0, 50, 5), extent=(-180, 180, 64, 90),
                       error_metric=None):
    """Map melt pond concentration differences (model - obs) for each model.

    One panel per entry in member_order (model ensemble means and the
    multi-model mean), plus a final panel showing the observed climatology.

    Parameters
    ----------
    model_cli_em : xr.DataArray
        Model melt pond concentration climatology (%) with 'month' and
        'member_id' dimensions, already masked to the observation coverage.
    obs_cli : xr.DataArray
        Observed melt pond concentration climatology (%) with a 'month'
        dimension, already masked to the observation coverage.
    month : int
        Calendar month to plot.
    member_order : list of str
        Order of the model panels.
    hatch_threshold : float or xr.DataArray, optional
        Hatch differences whose magnitude exceeds this value (e.g., a
        plausible range from internal variability + observational uncertainty).
        None (default) disables hatching.
    obs_panel_label : str
        Title of the observation panel.
    diff_levels, obs_levels : array-like
        Contour levels (and colorbar range) for the difference panels and the
        observation panel. Values above the top observation level are colored
        with the top color (extend='max').
    error_metric : {None, 'mae'}
        If 'mae', write each model's mean absolute error relative to obs_cli
        (percentage points, shown to one decimal) in the top right of its
        panel. None (default) shows nothing.

    Returns
    -------
    xarray.plot.FacetGrid
    """
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import cmocean as cmo

    obs_month = obs_cli.sel(month=month)
    diff_array = (model_cli_em.sel(month=month) - obs_month).reindex(member_id=member_order)
    full_array = xr.concat([diff_array, (obs_month * np.nan).assign_coords({'member_id': obs_panel_label})],
                           'member_id')
    p = full_array.plot.contourf(x="x", y="y", col='member_id', col_wrap=3,
                                 subplot_kws={"projection": ccrs.LambertAzimuthalEqualArea(0, 90)},
                                 levels=diff_levels, cmap=cmo.cm.balance_r,
                                 cbar_kwargs={"shrink": 0.7, "aspect": 30, "pad": 0.02})
    p.cbar.set_label("Melt pond concentration difference [%; model - obs]", fontsize=14)
    p.cbar.ax.tick_params(labelsize=14)

    for ax, member_id in zip(p.axs.flat, p.col_names):
        if member_id != obs_panel_label:
            if hatch_threshold is not None:
                diff = diff_array.sel(member_id=member_id)
                hatch_data = diff.where(np.abs(diff) > hatch_threshold)
                cs = ax.contourf(
                    hatch_data["x"], hatch_data["y"], hatch_data,
                    levels=[-1e9, -8, 0, 8, 1e9],
                    colors='none',
                    hatches=['///', None, None, '///'],
                )
                cs.set_edgecolor('k')
                cs.set_linewidth(0)
        else:
            # extend='max' colors values above the top level instead of leaving them blank
            im = ax.contourf(obs_month["x"], obs_month["y"], obs_month,
                             levels=obs_levels, cmap=cmo.cm.haline, extend='max')
            cbar = p.fig.colorbar(im, ax=ax, orientation='vertical', fraction=0.046, pad=0.04)
            cbar.set_label("Melt pond concentration [%]", fontsize=14)

    for ax in p.axs.flat:
        ax.coastlines(resolution='50m', color='black', zorder=10)
        ax.add_feature(cfeature.LAND, color='0.95', zorder=1)
        ax.set_extent(list(extent), crs=ccrs.PlateCarree())

    p.fig.text(0, 0.5, 'Level ice', va='center', rotation=90, size=15)
    p.fig.text(0, 0.825, 'Topographic', va='center', rotation=90, size=15)

    if error_metric is not None:
        if error_metric != 'mae':
            raise ValueError(f"error_metric must be None or 'mae', got {error_metric!r}")
        err_fmt, err_unit = '.1f', ' pp'
        err_vals = mae(model_cli_em.sel(month=month), obs_month).reindex(member_id=member_order)

    for ax, label in zip(p.axs.flat, p.col_names):
        ax.set_title(label, fontsize=15)
        if error_metric is not None and label != obs_panel_label:
            ax.text(0.98, 0.98, f"{error_metric.upper()} = {float(err_vals.sel(member_id=label)):{err_fmt}}{err_unit}",
                    transform=ax.transAxes, ha='right', va='top', fontsize=13,
                    zorder=20, bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=1.5))
    return p

def plot_bootstrap_slope_grid(
    boot_slope,
    df_model_anom,
    df_obs_anom,
    x_col="simparea_sum",
    y_col="melt",
    model_col="model",
    member_col="member_id",
    year_col="year",
    n_cols=3,
    figsize=(15, 10),
    bins="auto",
    xlim=None,
    ylim=None,
    title="Bootstrapped 7-point regression slope distributions (by model)",
    xlabel=None,
    show_legend_first=True,
):
    """Plot histogram/KDE of bootstrapped slopes for each model."""
    import seaborn as sns_local
    models = list(boot_slope.model.values)
    n_models = len(models)
    n_rows = int(np.ceil(n_models / n_cols))
    from matplotlib import pyplot as plt_local
    fig, axes = plt_local.subplots(n_rows, n_cols, figsize=figsize, constrained_layout=True)
    axes = np.array(axes).reshape(-1)
    slope_obs = np.nan
    if df_obs_anom is not None:
        obs_df = df_obs_anom[[x_col, y_col]].dropna()
        if len(obs_df) >= 2 and obs_df[x_col].nunique() >= 2:
            slope_obs = stats.linregress(
                obs_df[x_col].to_numpy(),
                obs_df[y_col].to_numpy(),
            ).slope
    for i, m in enumerate(models):
        ax = axes[i]
        boot_vals = boot_slope.sel(model=m).values
        boot_vals = boot_vals[np.isfinite(boot_vals)]
        mdf = df_model_anom[df_model_anom[model_col] == m][
            [member_col, year_col, x_col, y_col]
        ].dropna().copy()
        mdf = mdf.drop_duplicates(subset=[member_col, year_col])
        slope_model = np.nan
        if len(mdf) >= 2 and mdf[x_col].nunique() >= 2:
            slope_model = stats.linregress(
                mdf[x_col].to_numpy(),
                mdf[y_col].to_numpy(),
            ).slope
        sns_local.histplot(boot_vals, kde=True, bins=bins, ax=ax, label="Bootstrap (7 points)")
        if np.isfinite(slope_model):
            ax.axvline(slope_model, color="tab:blue", linestyle="--", lw=2, label="Model slope (all points)")
        if df_obs_anom is not None and np.isfinite(slope_obs):
            ax.axvline(slope_obs, color="k", linestyle="--", lw=2, label="Obs slope (all points)")
        if df_obs_anom is not None and np.isfinite(slope_obs) and boot_vals.size:
            pct = (boot_vals < slope_obs).mean() * 100.0
            y_text = ax.get_ylim()[1] * 0.85
            ax.text(slope_obs, y_text, f"$P_{{{pct:.1f}}}$", color="k",
                    ha="left" if pct > 50 else "right", fontsize=12, backgroundcolor="white")
        ax.set_title(str(m), fontsize=13)
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel("Frequency")
        if xlim is not None:
            ax.set_xlim(*xlim)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(True, alpha=0.3)
        if show_legend_first and i == 0:
            ax.legend(fontsize=11)
    for j in range(n_models, n_rows * n_cols):
        fig.delaxes(axes[j])
    fig.suptitle(title, fontsize=16)
    return fig, axes[:n_models]

def fill_between_bootstrap(
    ax,
    boot_slope,
    xlim,
    color,
    model_name=None,
    q=(0.16, 0.84),
    alpha=0.18,
    lw=2,
    n=200,
):
    """Shade the inter-quantile range of bootstrapped regression lines on ax."""
    x = np.linspace(xlim[0], xlim[1], n)
    x_da = xr.DataArray(x, dims="x")
    if model_name is not None:
        m = boot_slope.sel(model=model_name)
    else:
        m = boot_slope
    yhat = m * x_da
    y_q = yhat.quantile(list(q), dim="bootstrap")
    y_lo = y_q.sel(quantile=q[0])
    y_hi = y_q.sel(quantile=q[1])
    ax.fill_between(x, y_lo.values, y_hi.values, color=color, alpha=alpha, linewidth=0)

def darken(color, factor=0.8):
    """Return a darker version of a matplotlib color."""
    rgb = np.array(mcolors.to_rgb(color))
    return tuple(rgb * factor)

def _plot_scatter_kde(ax, df, x_col, y_col, models, palette,
                      obs_df=None, scatter_s=20, scatter_alpha=0.7,
                      kde_levels=5, kde_lw=1):
    """Scatter + KDE layer shared by raw correlation panels."""
    sns.scatterplot(data=df.dropna(), x=x_col, y=y_col,
                    hue='model', hue_order=models, palette=palette,
                    s=scatter_s, alpha=scatter_alpha, ax=ax)
    if obs_df is not None:
        sns.scatterplot(data=obs_df.dropna(), x=x_col, y=y_col,
                        color='k', s=100, alpha=1, ax=ax, label='Observations')
    sns.kdeplot(data=df.dropna(), x=x_col, y=y_col,
                hue='model', hue_order=models, palette=palette,
                linewidths=kde_lw, levels=kde_levels, ax=ax)
    if obs_df is not None:
        sns.kdeplot(data=obs_df.dropna(), x=x_col, y=y_col,
                    color='k', linewidths=kde_lw, levels=kde_levels, ax=ax)

def plot_raw_panel(ax, df, x_col, y_col, models, palette,
                   xlabel, ylabel, title=None, obs_df=None,
                   scatter_s=20, scatter_alpha=0.7, kde_levels=5, kde_lw=1):
    """Raw scatter + KDE panel with no regression."""
    _plot_scatter_kde(ax, df, x_col, y_col, models, palette,
                      obs_df=obs_df, scatter_s=scatter_s, scatter_alpha=scatter_alpha,
                      kde_levels=kde_levels, kde_lw=kde_lw)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    ax.grid()

def plot_anomaly_panel(
    ax, df, x_col, y_col, models, palette,
    boot_slope, xlim, ylim, xlabel, ylabel,
    title=None,
    obs_df=None, obs_boot_slope=None,
    scatter_models=True,
    truncate=True,
    model_line_lw=None,
    obs_line_lw=3,
    obs_boot_alpha=0.30,
    scatter_s=20, scatter_alpha=0.7,
    bootstrap_q=(0.16, 0.84), bootstrap_alpha=0.10,
    stats_fs=11, text_va='top',
):
    """Anomaly correlation panel: scatter + regression lines + bootstrap fill + stats text box."""
    if scatter_models:
        sns.scatterplot(data=df.dropna(), x=x_col, y=y_col,
                        hue='model', hue_order=models, palette=palette,
                        s=scatter_s, alpha=scatter_alpha, ax=ax)
    if obs_df is not None:
        sns.scatterplot(data=obs_df.dropna(), x=x_col, y=y_col,
                        color='k', s=100, alpha=1, ax=ax, label='Observations')

    model_lw_kws = {'lw': model_line_lw} if model_line_lw is not None else {}
    correlations = []
    for i, m in enumerate(models):
        md = df[df['model'] == m].dropna()
        if len(md) < 2:
            continue
        res = stats.linregress(md[x_col], md[y_col])
        slope, r2 = res.slope, res.rvalue ** 2
        correlations.append(f'{m}: slope={slope:.3f}, r²={r2:.3f}')
        sns.regplot(data=md, x=x_col, y=y_col, ax=ax, scatter=False,
                    color=palette[i], ci=None, truncate=truncate,
                    line_kws=model_lw_kws,
                    label=f'{m} (slope={slope:.3f}, r²={r2:.3f})')
        fill_between_bootstrap(ax, boot_slope=boot_slope, model_name=m,
                               xlim=xlim, color=palette[i],
                               q=bootstrap_q, alpha=bootstrap_alpha, lw=2)

    if obs_df is not None:
        od = obs_df.dropna()
        if len(od) > 1:
            res_obs = stats.linregress(od[x_col], od[y_col])
            slope_obs, r2_obs = res_obs.slope, res_obs.rvalue ** 2
            correlations.append(f'Obs: slope={slope_obs:.3f}, r²={r2_obs:.3f}')
            sns.regplot(data=od, x=x_col, y=y_col, ax=ax, scatter=False,
                        color='k', ci=None, truncate=truncate,
                        line_kws={'lw': obs_line_lw},
                        label=f'Obs (slope={slope_obs:.3f}, r²={r2_obs:.3f})')
            if obs_boot_slope is not None:
                fill_between_bootstrap(ax, boot_slope=obs_boot_slope, model_name=None,
                                       xlim=xlim, color='k',
                                       q=bootstrap_q, alpha=obs_boot_alpha, lw=2)

    text_y = 0.02 if text_va == 'bottom' else 0.98
    ax.text(0.02, text_y, '\n'.join(correlations), transform=ax.transAxes,
            verticalalignment=text_va, fontsize=stats_fs,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    ax.grid()

def get_pond_scheme(member_id, topographic_models=('ACCESS-CM2', 'HadGEM3-GC31', 'UKESM1-0-LL')):
    """Return 'topographic' or 'level ice' for a given member_id."""
    for model in topographic_models:
        if member_id.startswith(model):
            return 'topographic'
    return 'level ice'

def plot_model_annual_cycle(
    model, model_full, std, std_num,
    ylabel, ylim,
    obs=None, obs_unc=None,
    model_nm=None,
):
    """Plot per-model annual cycle panels with a wide Multi-model mean panel at the bottom.

    Parameters
    ----------
    model : xr.DataArray
        Ensemble-mean annual cycle, dims (member_id, month). Must include 'Multi-model mean'.
    model_full : xr.DataArray
        All-member annual cycle, dims (member_id, month).
    std : xr.DataArray
        Per-model ensemble std, dims (member_id, month).
    std_num : float
        Number of standard deviations to shade.
    ylabel : str
        Y-axis label applied to both row label text objects.
    ylim : tuple
        (ymin, ymax) for all panels.
    obs : xr.DataArray, optional
        Observed annual cycle (month coordinate). Plotted as black line when provided.
    obs_unc : xr.DataArray, optional
        Observational uncertainty (month coordinate). Shaded around obs when provided.
    model_nm : xr.DataArray, optional
        Unmasked model ensemble mean, same shape as model. Plotted as dashed lines.
    """
    topo = ['ACCESS-CM2', 'HadGEM3-GC31-LL', 'UKESM1-0-LL']
    level = ['CESM2-LE', 'NorESM2-LM', 'NorESM2-MM']
    has_obs = obs is not None
    member_ids = model.member_id.values
    n_members = len(member_ids)

    ncols = 3
    n_small = max(n_members - 1, 0)
    nrows_small = int(np.ceil(n_small / ncols))
    height_ratios = [1] * max(nrows_small, 1) + [1.933]

    from matplotlib import pyplot as plt_local
    fig = plt_local.figure(figsize=(5.5 * ncols, 4.15 * (nrows_small + 1)))
    gs = plt_local.GridSpec(nrows_small + 1, ncols, figure=fig, height_ratios=height_ratios)

    axes = []
    for k in range(n_small):
        axes.append(fig.add_subplot(gs[k // ncols, k % ncols]))
    axes.append(fig.add_subplot(gs[-1, 0:2]))

    for i, member in enumerate(member_ids):
        ax = axes[i]

        if has_obs:
            ax.plot(obs['month'], obs, color='k', label='Obs masked',
                    marker='o', ms=5, linewidth=1.5)
            ax.fill_between(obs['month'], obs - obs_unc, obs + obs_unc,
                            facecolor='k', alpha=0.3, edgecolor='k', linewidth=0)
            ax.plot(model['month'], model.sel(member_id=member),
                    label='Model masked', linewidth=1.5, marker='o', ms=5, color='red')
            ax.plot(model_nm['month'], model_nm.sel(member_id=member),
                    label='Model unmasked', linewidth=1.5, ms=5, color='red', ls='--')
        else:
            ax.plot(model['month'], model.sel(member_id=member),
                    label='Model', linewidth=1.5, marker='o', ms=5, color='red')

        if member in std.member_id:
            ax.fill_between(
                model['month'],
                (model.sel(member_id=member) - std_num * std.sel(member_id=member)).where(lambda x: x > 0, 0),
                model.sel(member_id=member) + std_num * std.sel(member_id=member),
                facecolor='tab:red', alpha=0.3, edgecolor='tab:red', linewidth=0)
        else:
            for m in sel_model(model_full, member).member_id:
                ax.plot(model['month'], model_full.sel(member_id=m),
                        linewidth=1, color='red', alpha=0.5)

        if member == 'Multi-model mean':
            if has_obs:
                ax.plot(obs['month'], obs, color='k', label='Observations',
                        marker='o', ms=8, linewidth=2.25)
            ax.plot(model['month'], model.sel(member_id='Multi-model mean'),
                    label='Multi-model mean', linewidth=2.25, marker='o', ms=8, color='red')
            ax.plot(model['month'], model.sel(member_id=topo).mean('member_id'),
                    linewidth=1.5, marker='o', alpha=1, c='blue', ls='-', zorder=10,
                    label='Topographic')
            ax.plot(model['month'], model.sel(member_id=level).mean('member_id'),
                    linewidth=1.5, marker='o', alpha=1, c='green', ls='-', zorder=10,
                    label='Level ice')
            if has_obs:
                ax.plot(model_nm['month'], model_nm.sel(member_id=topo).mean('member_id'),
                        linewidth=1.5, alpha=1, c='blue', ls='--', zorder=10)
                ax.plot(model_nm['month'], model_nm.sel(member_id=level).mean('member_id'),
                        linewidth=1.5, alpha=1, c='green', ls='--', zorder=10)
                exclude = {'Obs masked', 'Model masked', 'Model unmasked'}
            else:
                exclude = {'Model'}
            handles, labels = plt_local.gca().get_legend_handles_labels()
            fh = [h for h, l in zip(handles, labels) if l not in exclude]
            fl = [l for l in labels if l not in exclude]
            if fh:
                ax.legend(fh, fl, loc='upper right', fontsize=14, title_fontsize=14, frameon=True)

        ax.set_title(f'{member}', fontsize=15)
        ax.set_xticks(np.arange(1, 13, 1))
        ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                            'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
        ax.tick_params(labelbottom=True, labelsize=14)
        ax.grid(True)
        ax.set_ylim(ylim)
        if not is_leftmost(ax):
            ax.tick_params(labelleft=False)
            ax.set_ylabel("")
            ax.tick_params(axis='y', which='both', left=False)

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    fig.text(0.035, 0.25, ylabel, va='center', rotation='vertical', size=16)
    fig.text(0.035, 0.75, ylabel, va='center', rotation='vertical', size=16)
    fig.text(0.94, 0.6, 'Level ice', va='center', rotation=-90, fontsize=14)
    fig.text(0.94, 0.87, 'Topographic', va='center', rotation=-90, fontsize=14)

    plt_local.tight_layout(rect=[0.04, 0, 0.95, 1])
    return fig, axes


def plot_bias_histogram(var_neg, var_pos, simpconc_diff, month, models, bins, xlim, xlabel):
    """Plot histograms of a sea ice variable in model-low vs model-high bias regions.

    Parameters
    ----------
    var_neg : xr.DataArray
        Variable masked to cells where simpconc_diff < -threshold, dims (member_id, y, x).
    var_pos : xr.DataArray
        Variable masked to cells where simpconc_diff > +threshold, same dims.
    simpconc_diff : xr.DataArray
        Melt pond concentration difference (model - obs), dims (member_id, month, y, x).
    month : int
        Month index used to select simpconc_diff for percentage calculation.
    models : list of str
        member_id labels to plot, in panel order.
    bins : array-like
        Histogram bin edges (e.g. np.linspace(0, 100, 21)).
    xlim : tuple
        (xmin, xmax) for all panels.
    xlabel : str
        X-axis label (e.g. 'Sea Ice Concentration (%)').
    """
    from matplotlib import pyplot as plt_local

    # --- consistent y limit ---
    all_freq = []
    for m in models:
        for da in [var_neg.sel(member_id=m), var_pos.sel(member_id=m)]:
            clean = da.values.ravel()
            clean = clean[~np.isnan(clean)]
            if len(clean) > 0:
                counts, _ = np.histogram(clean, bins=bins)
                all_freq.extend(counts)
    y_max = np.max(all_freq) * 1.1 if all_freq else 1000

    fig, axes = plt_local.subplots(3, 3, figsize=(16, 10))
    axes = axes.flatten()

    for i, m in enumerate(models):
        ax = axes[i]
        neg = var_neg.sel(member_id=m).values.ravel()
        pos = var_pos.sel(member_id=m).values.ravel()
        neg = neg[~np.isnan(neg)]
        pos = pos[~np.isnan(pos)]

        if len(neg) > 0:
            ax.hist(neg, bins=bins, alpha=0.7, color='lightblue',
                    edgecolor='darkblue', linewidth=0.5, label='Model < Obs')
            ax.axvline(np.median(neg), color='darkblue', linestyle='--', linewidth=2)

        if len(pos) > 0:
            ax.hist(pos, bins=bins, alpha=0.7, color='lightcoral',
                    edgecolor='darkred', linewidth=0.5, label='Model > Obs')
            ax.axvline(np.median(pos), color='darkred', linestyle='--', linewidth=2)

        total = (~np.isnan(simpconc_diff.sel(member_id=m, month=month).values)).sum()
        pct_neg = (~np.isnan(var_neg.sel(member_id=m).values)).sum() / total * 100 if total > 0 else 0
        pct_pos = (~np.isnan(var_pos.sel(member_id=m).values)).sum() / total * 100 if total > 0 else 0

        stats_lines = []
        if len(neg) > 0:
            stats_lines.append(f'Model < Obs:\nMedian: {np.median(neg):.1f}%\n{pct_neg:.1f}% of cells')
        if len(pos) > 0:
            stats_lines.append(f'Model > Obs:\nMedian: {np.median(pos):.1f}%\n{pct_pos:.1f}% of cells')
        if stats_lines:
            ax.text(0.05, 0.95, '\n\n'.join(stats_lines), transform=ax.transAxes,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8), fontsize=8)

        ax.set_title(m)
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Frequency')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_xlim(xlim[0], xlim[1])
        ax.set_ylim(0, y_max)

    fig.delaxes(axes[-1])
    fig.delaxes(axes[-2])
    fig.text(.99, 0.5, 'Level ice', va='center', rotation=-90)
    fig.text(.99, 0.825, 'Topographic', va='center', rotation=-90)
    plt_local.tight_layout()
    return fig, axes


def scale_coords_to_meters(ds):
    """Scale x/y projection coordinates from km to m if needed.

    Sets the units attribute to 'm' afterwards so that calling this twice
    (e.g., re-running a notebook cell) does not scale the coordinates again.
    """
    if getattr(ds.x, 'units', 'km') == 'km':
        ds['x'] = ds['x'] * 1000
        ds['y'] = ds['y'] * 1000
        ds['x'].attrs['units'] = 'm'
        ds['y'].attrs['units'] = 'm'
    return ds


def fill_nan(da, size=3, min_valid=6, iterations=1, mask=None):
    """Fill NaNs with the mean of valid neighbours in a size x size window
    (like xESMF skipna=True; min_valid plays the role of na_thres).
    Only NaN cells are changed; valid values are left untouched."""
    out = da
    for _ in range(iterations):
        smoothed = out.rolling(x=size, y=size, center=True, min_periods=min_valid).mean()
        filled = out.fillna(smoothed)
        out = filled if mask is None else out.where(~mask | out.notnull(), filled)
    return out


def save_prep(obj, name, out_dir='files/prep', float32=True, complevel=4):
    """Save a prepared DataArray/Dataset to a compressed netCDF file.

    Non-index coordinates (e.g. 2D lon/lat) are dropped to keep files small.
    Floating-point variables are stored as float32 by default (halves the size;
    differences from float64 are far below anything visible in the figures).

    Parameters
    ----------
    obj : xr.DataArray or xr.Dataset
    name : str
        File name without extension; a DataArray without a name is saved under this name.
    out_dir : str
        Output directory (created if needed).

    Returns
    -------
    path : str
    size_mb : float
        File size on disk in MB.
    """
    import os
    os.makedirs(out_dir, exist_ok=True)
    ds = obj.to_dataset(name=obj.name or name) if isinstance(obj, xr.DataArray) else obj
    ds = ds.reset_coords(drop=True)
    encoding = {}
    for v in ds.data_vars:
        enc = {'zlib': True, 'complevel': complevel}
        if float32 and np.issubdtype(ds[v].dtype, np.floating):
            enc['dtype'] = 'float32'
        encoding[v] = enc
    path = os.path.join(out_dir, f'{name}.nc')
    ds.to_netcdf(path, encoding=encoding)
    return path, os.path.getsize(path) / 1e6


def save_figure(name, fig=None, save=True, out_dir='figures', dpi=300):
    """Save a figure as PNG (at `dpi`) and PDF in out_dir, both with bbox_inches='tight'.

    Parameters
    ----------
    name : str
        File name without extension.
    fig : matplotlib.figure.Figure, optional
        Figure to save; defaults to the current figure (plt.gcf()).
    save : bool
        If False, nothing is saved (lets a notebook-level SAVE_FIGS flag switch saving off).
    """
    if not save:
        return
    import os
    import matplotlib.pyplot as plt
    fig = plt.gcf() if fig is None else fig
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, f'{name}.png'), dpi=dpi, bbox_inches='tight')
    fig.savefig(os.path.join(out_dir, f'{name}.pdf'), bbox_inches='tight')
