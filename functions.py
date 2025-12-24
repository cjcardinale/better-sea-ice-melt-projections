#!/usr/bin/env python
from __future__ import print_function
import requests
import xml.etree.ElementTree as ET
import numpy as np
import regionmask
import xarray as xr
import geopandas as gp
from importlib.resources import files
import intake
from matplotlib import pyplot as plt
import seaborn as sns; sns.set(style="ticks", color_codes=True)
from matplotlib.colors import ListedColormap
import warnings
from scipy import signal
import pandas as pd
import xesmf as xe

cat_url = "https://cmip6-pds.s3.amazonaws.com/pangeo-cmip6.json"
cat_url2 = "https://storage.googleapis.com/cmip6/cmip6-pgf-ingestion-test/catalog/catalog.json"
col = intake.open_esm_datastore(cat_url)
col2 = intake.open_esm_datastore(cat_url2)

def data_path(file):
    return files('files').joinpath(file)

NH_seaice_regions = gp.read_file(data_path('NSIDC-0780_SeaIceRegions_NH_v1.0.shp'))
SH_seaice_regions =gp.read_file(data_path('NSIDC-0780_SeaIceRegions_SH-NASA_v1.0.shp'))

def osisaf_preprocess(ds):
    return ds.ice_conc
def load_osisaf(hem,period,time_chunk=72):
    time = pd.date_range(period.start,period.stop,freq='MS')
    year = (time.strftime('%Y'))
    date = (time.strftime('%Y%m'))
    urls = []
    for x in range(len(time)):
        if hem=='NH':
            if int(year[x]) < 2021:
                urls.append('https://thredds.met.no/thredds/dodsC/osisaf/met.no/reprocessed/ice/conc_450a_files/monthly/{}/ice_conc_nh_ease2-250_cdr-v3p0_{}.nc'
                           .format(year[x],date[x]))
            else:
                urls.append('https://thredds.met.no/thredds/dodsC/osisaf/met.no/reprocessed/ice/conc_cra_files/monthly/{}/ice_conc_nh_ease2-250_icdr-v3p0_{}.nc'
                           .format(year[x],date[x]))

        if hem=='SH':
            if int(year[x]) < 2021:
                urls.append('https://thredds.met.no/thredds/dodsC/osisaf/met.no/reprocessed/ice/conc_450a_files/monthly/{}/ice_conc_sh_ease2-250_cdr-v3p0_{}.nc'
                           .format(year[x],date[x]))
            else:
                urls.append('https://thredds.met.no/thredds/dodsC/osisaf/met.no/reprocessed/ice/conc_cra_files/monthly/{}/ice_conc_sh_ease2-250_icdr-v3p0_{}.nc'
                           .format(year[x],date[x]))
                
    unavailable = ['https://thredds.met.no/thredds/dodsC/osisaf/met.no/reprocessed/ice/conc_450a_files/monthly/1978/ice_conc_sh_ease2-250_cdr-v3p0_197810.nc',
                   'https://thredds.met.no/thredds/dodsC/osisaf/met.no/reprocessed/ice/conc_450a_files/monthly/1978/ice_conc_nh_ease2-250_cdr-v3p0_197810.nc',
                    'https://thredds.met.no/thredds/dodsC/osisaf/met.no/reprocessed/ice/conc_450a_files/monthly/1986/ice_conc_sh_ease2-250_cdr-v3p0_198604.nc',
                    'https://thredds.met.no/thredds/dodsC/osisaf/met.no/reprocessed/ice/conc_450a_files/monthly/1986/ice_conc_sh_ease2-250_cdr-v3p0_198605.nc',
                    'https://thredds.met.no/thredds/dodsC/osisaf/met.no/reprocessed/ice/conc_450a_files/monthly/1986/ice_conc_sh_ease2-250_cdr-v3p0_198606.nc',
                    'https://thredds.met.no/thredds/dodsC/osisaf/met.no/reprocessed/ice/conc_450a_files/monthly/1987/ice_conc_sh_ease2-250_cdr-v3p0_198712.nc',
                    'https://thredds.met.no/thredds/dodsC/osisaf/met.no/reprocessed/ice/conc_450a_files/monthly/1986/ice_conc_nh_ease2-250_cdr-v3p0_198604.nc',
                    'https://thredds.met.no/thredds/dodsC/osisaf/met.no/reprocessed/ice/conc_450a_files/monthly/1986/ice_conc_nh_ease2-250_cdr-v3p0_198605.nc',
                    'https://thredds.met.no/thredds/dodsC/osisaf/met.no/reprocessed/ice/conc_450a_files/monthly/1986/ice_conc_nh_ease2-250_cdr-v3p0_198606.nc',
                    'https://thredds.met.no/thredds/dodsC/osisaf/met.no/reprocessed/ice/conc_450a_files/monthly/1987/ice_conc_nh_ease2-250_cdr-v3p0_198712.nc']
    for u in unavailable:
        try:
            urls.remove(u)
        except ValueError:
            continue
    xr_dict = {'coords':'minimal','data_vars':'minimal','compat':'override','combine_attrs':'override','parallel':'True'}
    ds = xr.open_mfdataset(urls,preprocess=osisaf_preprocess,**xr_dict).rename({'xc':'x','yc':'y','ice_conc':'SIC'}).chunk(chunks={"time":time_chunk})
    return(ds)

def esgf_search(server="https://esgf-node.llnl.gov/esg-search/search",
                files_type="OPENDAP", local_node=True, project="CMIP6",
                verbose=False, format="application%2Fsolr%2Bjson",
                use_csrf=False, **search):
    # Author: Unknown
    # I got the original version from a word document published by ESGF
    # https://docs.google.com/document/d/1pxz1Kd3JHfFp8vR2JCVBfApbsHmbUQQstifhGNdc6U0/edit?usp=sharing

    # API AT: https://github.com/ESGF/esgf.github.io/wiki/ESGF_Search_REST_API#results-pagination
    client = requests.session()
    payload = search
    payload["project"] = project
    payload["type"]= "File"
    if local_node:
        payload["distrib"] = "false"
    if use_csrf:
        client.get(server)
        if 'csrftoken' in client.cookies:
            # Django 1.6 and up
            csrftoken = client.cookies['csrftoken']
        else:
            # older versions
            csrftoken = client.cookies['csrf']
        payload["csrfmiddlewaretoken"] = csrftoken

    payload["format"] = format

    offset = 0
    numFound = 10000
    all_files = []
    files_type = files_type.upper()
    while offset < numFound:
        payload["offset"] = offset
        url_keys = []
        for k in payload:
            url_keys += ["{}={}".format(k, payload[k])]

        url = "{}/?{}".format(server, "&".join(url_keys))
        print(url)
        r = client.get(url)
        r.raise_for_status()
        resp = r.json()["response"]
        numFound = int(resp["numFound"])
        resp = resp["docs"]
        offset += len(resp)
        for d in resp:
            if verbose:
                for k in d:
                    print("{}: {}".format(k,d[k]))
            url = d["url"]
            for f in d["url"]:
                sp = f.split("|")
                if sp[-1] == files_type:
                    all_files.append(sp[0].split(".html")[0])
    return sorted(all_files)

def region_mask(ds, region='Inner_Arctic'):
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
        ds_subset = ds  # <-- FIX: ensure it's always assigned

    return ds_subset

def spatial_average(ds,weight=None,keep_zeros=True,sector_mean='NH'):
    ds = ds.copy()
    if 'lat' in ds.coords and 'y' in ds.dims:
        if sector_mean in ['Inner Arctic','IA']:
            sector_mean = 'Inner_Arctic'
        if sector_mean == 'NH':
            ds_subset = ds.where(ds.lat>0)
            lat = ds.lat.where(ds.lat>0)
        elif sector_mean == 'SH':
            ds_subset = ds.where(ds.lat<0)
            lat = ds.lat.where(ds.lat<0)
        elif sector_mean == 'Arctic':
            ds_subset = ds.where(ds.lat>60)
            lat = ds.lat.where(ds.lat>60)
        elif sector_mean == 'Antarctic':
            ds_subset = ds.where(ds.lat<-60)
            lat = ds.lat.where(ds.lat<-60)
        elif sector_mean == 'Inner_Arctic':
            df = NH_seaice_regions
            mask = regionmask.mask_geopandas(df, ds.lon, ds.lat,overlap=False)
            ds_subset = ds.where(mask.isin([0,1,2,3,4,5,6]))
            lat = ds.lat.where(mask.isin([0,1,2,3,4,5,6]))
        elif isinstance(sector_mean, dict): 
            if list(sector_mean.keys())[0] == 'Arctic':
                df = NH_seaice_regions
                mask = regionmask.mask_geopandas(df, ds.lon, ds.lat,overlap=False)
                ds_subset = ds.where(mask.isin(list(sector_mean.values())[0]))
                lat = ds.lat.where(mask.isin(list(sector_mean.values())[0]))
        elif isinstance(sector_mean, dict): 
            if list(sector_mean.keys())[0] == 'Antarctic':
                df = SH_seaice_regions
                mask = regionmask.mask_geopandas(df, ds.lon, ds.lat,overlap=False)
                ds_subset = ds.where(mask.isin(list(sector_mean.values())[0]))
                lat = ds.lat.where(mask.isin(list(sector_mean.values())[0]))
        else: 
            ds_subset = ds
        if not isinstance(weight,xr.DataArray):
            #lat is already a 2D field, so each point is weighted without having to broadcast!
            #if data is on a recticular grid, then we can just weight is by the cosine of lat
            lat = lat.where(ds_subset.notnull())
            weight=np.cos(np.deg2rad(lat))/np.cos(np.deg2rad(lat)).mean('y')
            ds_mean = (ds_subset*weight).mean(['x','y'])
        else:
            #if data is on a curvilinear grid, we need to weight it by the grid-cell area
            #here, we just compute the average over the area where there is data or where 
            #sea ice variables are not 0
            ds_subset,weight = _fix_grids(ds_subset,weight)
            if keep_zeros==False: 
                ds_mean = ((ds_subset*weight).sum(['x', 'y'],min_count=1)
                            /weight.where(np.logical_and(ds_subset.notnull(),ds_subset>0)).sum(['x','y']))
            else:
                ds_mean = ((ds_subset*weight).sum(['x', 'y'],min_count=1)
                            /weight.where(ds_subset.notnull()).sum(['x','y']))
    return ds_mean

def find_models(var,exp,col_esgf):
    model_dict = {'all':{'gn':[],'gr':[],'gr1':[],'gr2':[]},'esgf':{'gn':[],'gr':[],'gr1':[],'gr2':[]},'cloud':{'gn':[],'gr':[],'gr1':[],'gr2':[]}}
    var2=None
    if var in ['sifb','siitdconc','siitdsnthick','siitdthick']:
        c = col2
        #var=['sifb']
    else:
        c = col
    if var=='sifb_d':
        var=['sithick','sisnthick']
        var2 = ['sivol','siconc','sisnthick']
    if var=='sit':
        var=['sithick']
        var2 = ['sivol','siconc']
    if var=='sia':
        var=['siarean']
        var2 = ['siconc']
    if type(var)==str:
        var = [var]
    for grid in ['gn','gr','gr1','gr2']:
        esgf_models = []
        cloud_models = []
        [esgf_models.append(np.array(list(col_esgf.constrain(variable_id=v,experiment_id=exp,grid_label=grid).facet_counts['source_id'].keys()))) for v in var]
        if len(var)==2:
            esgf_models = [np.intersect1d(esgf_models[0],esgf_models[1])]
        if var2!=None:
            [esgf_models.append(np.array(list(col_esgf.constrain(variable_id=v,experiment_id=exp,grid_label=grid).facet_counts['source_id'].keys()))) for v in var2]
            if len(var2)==1:
                esgf_models2 = [esgf_models[1]]
            if len(var2)==2:
                esgf_models2 = [np.intersect1d(esgf_models[1],esgf_models[2])]
            if len(var2)==3:
                esgf_models2 = [np.intersect1d(np.intersect1d(esgf_models[1],esgf_models[2]),esgf_models[3])]
            esgf_models = [np.union1d(esgf_models[0],esgf_models2[0])]
        model_dict['esgf'][grid] = np.sort(esgf_models[0])
        
        [cloud_models.append(c.search(variable_id=v,experiment_id=exp,require_all_on=['source_id','member_id']).df.source_id.unique()) for v in var]
        if len(var)==2:
            cloud_models = [np.intersect1d(cloud_models[0],cloud_models[1])]
        if var2!=None:
            [cloud_models.append(c.search(variable_id=v,experiment_id=exp,require_all_on=['source_id','member_id']).df.source_id.unique()) for v in var2]
            if len(var2)==1:
                cloud_models2 = [cloud_models[1]]
            if len(var2)==2:
                cloud_models2 = [np.intersect1d(cloud_models[1],cloud_models[2])]
            if len(var2)==3:
                cloud_models2 = [np.intersect1d(np.intersect1d(cloud_models[1],cloud_models[2]),cloud_models[3])]
            cloud_models = [np.union1d(cloud_models[0],cloud_models2[0])]
        model_dict['cloud'][grid] = cloud_models[0]
        all_models = np.union1d(esgf_models,cloud_models)
        model_dict['all'][grid] = all_models
        #missing_from_cloud = np.setxor1d(cloud_models,np.union1d(esgf_models,cloud_models))
    return model_dict

def _fix_grids(ds,weight):
        ds=ds.copy()
        if 'lat' in ds.coords and 'lat' in weight.coords:
            if ds.lat.max().values>90 or 'time' in ds.lat.dims:
                ds['lat'] = weight.lat
                ds['lon'] = weight.lon
            if weight.y.size != ds.y.size:
                weight = weight.isel(y=slice(0,ds.y.size)
                                 ,x=slice(0,ds.x.size))    
            if ds.isel(y=0).lat.values[0]!=weight.isel(y=0).lat.values[0]:
                if weight.lat.isel(y=0,x=0).values > 0:
                    weight = weight.reindex(y=list(reversed(weight.y)))
                    weight['lat'] = ds.lat
                    weight['lon'] = ds.lon
                    weight['y'] = ds.y
                    weight['x'] = ds.x
                if ds.lat.isel(y=0,x=0).values > 0:
                    ds = ds.reindex(y=list(reversed(weight.y)))
                    ds['lat'] = weight.lat
                    ds['lon'] = weight.lon
                    ds['y'] = weight.y
                    ds['x'] = weight.x
        if ds.y.values[0]!=weight.y.values[0]:
            weight['y'] = ds.y
            weight['x'] = ds.x
        return ds,weight

def SAE(model,obs,weight):
    O = (model - obs).where((model - obs)>0).fillna(0)
    U = (obs - model).where((obs - model)>0).fillna(0)
    total = O+U
    total['x'] = np.arange(0,total.x.size,1)
    total['y'] = np.arange(0,total.y.size,1)
    if isinstance(weight,xr.DataArray):
        weight['x'] = total.x
        weight['y'] = total.y
    sum = (total*weight).sum(['x','y'])
    return sum*1e-6

def xr_mae(model, obs, dim=None, skipna=True, weights=None):
    res = np.abs(model - obs)
    if weights is not None:
        res = res.weighted(weights)
    res = res.mean(dim=dim, skipna=skipna)
    return res

def ensemble_mean(ds,thresh=1):
    members_count = ds.member_id.groupby(ds.member_id.str.split('split','_').sel(split=0)).count()
    models = members_count.where(members_count>=thresh).dropna('member_id').member_id
    ens_mean = ds.groupby(ds.member_id.str.split('split','_').sel(split=0)).mean()
    ens_mean = ens_mean.sel(member_id=models)
    ens_mean['member_id'] = ens_mean.member_id.astype(dtype='<U25')
    return ens_mean

def ensemble_std(ds,thresh=2):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        members_count = ds.member_id.groupby(ds.member_id.str.split('split','_').sel(split=0)).count()
        models = members_count.where(members_count>=thresh).dropna('member_id').member_id
        ens_std = ds.groupby(ds.member_id.str.split('split','_').sel(split=0)).std('member_id',ddof=1)
        ens_std = ens_std.sel(member_id=models)
        ens_std['member_id'] = ens_std.member_id.astype(dtype='<U25')
    return ens_std

def ensemble_count(ds,rename=True):
    members_count = ds.member_id.groupby(ds.member_id.str.split('split','_').sel(split=0)).count()
    members_count['member_id'] = members_count.member_id.astype(dtype='<U25')
    if rename==True:
        members_count=members_count.rename({'member_id':'source_id'})
    return members_count.to_dataset(name='members')

def table_plot(ds):
    member_id_size = ensemble_count(ds,rename=True).source_id.size
    if member_id_size<8:
        table = ensemble_count(ds).to_dataframe().head().transpose()
    elif member_id_size % 2 == 0:
        table = pd.concat([ensemble_count(ds).to_dataframe().head(int(member_id_size/2)).reset_index()
                   , ensemble_count(ds).to_dataframe().tail(int(member_id_size/2)).reset_index()], axis=1)
    else:
        table = pd.concat([ensemble_count(ds).to_dataframe().head(int(member_id_size/2)+1).reset_index()
                , ensemble_count(ds).to_dataframe().tail(int(member_id_size/2)+1).reset_index()], axis=1)
    return table

def sel_model_old(ds,sid='CESM2'):
    members = ds.where(ds.member_id.str.startswith(sid+'_'))
    if 'time' in ds.coords:
        mean = members.mean('time').dropna('member_id')
    elif 'month' in ds.coords:
        mean = members.mean('month').dropna('member_id')
    else:
        mean = members.dropna('member_id')
    return members.sel(member_id=mean.member_id)

def sel_model(ds,sid='CESM2'):
    subset = ds.sel(member_id=ds.member_id.str.split('split','_').sel(split=0)==sid)
    return subset

def int_variability_old(ds,thresh=2):
    arrays = []
    for sid in np.union1d(col.df.source_id.unique(),
           col2.df.source_id.unique()):
        ens_sum = ds.member_id.str.startswith(sid+'_').sum()
        #set a threshold for number of memebers needed for an ensemble mean
        if ens_sum >= thresh:
            var = ds.where(ds.member_id.str.startswith(sid+'_')).std('member_id',ddof=1)**2
            var = var.expand_dims(dim={'member_id': [sid]})
            var['member_id'] = var.member_id.astype(dtype='<U25')
            if 'time' in var.coords:
                if var.mean('time')!=np.nan:
                    arrays.append(var)
            elif 'year' in var.coords:
                if var.mean('year')!=np.nan:
                    arrays.append(var)
            else:
                if var!=np.nan:
                    arrays.append(var)
        else:
            continue
    int_var = xr.concat(arrays,'member_id')
    return int_var

def int_variability(ds,thresh=2,dims='member_id'):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = ds.dropna(dim='member_id', how='all')
        members_count = ds.member_id.groupby(ds.member_id.str.split('split','_').sel(split=0)).count()
        models = members_count.where(members_count>=thresh).dropna('member_id').member_id
        int_var = ds.groupby(ds.member_id.str.split('split','_').sel(split=0)).std(dims,ddof=1)**2
        int_var = int_var.sel(member_id=models)
        int_var['member_id'] = int_var.member_id.astype(dtype='<U25')
    return int_var

#simplified spatial average function
def spatial_average2(ds,weight):
    return ((ds*weight).sum(['x', 'y'],min_count=1)
            /weight.where(ds.notnull()).sum(['x','y']))

def anom_monthly(array):
    gb = array.groupby('time.month')
    clim = gb.mean(['time'])
    return (gb - clim).drop('month')

def detrend_gufunc(array,ax):
    return signal.detrend(array,axis=ax)
def detrend(array):
    """Linearly detrend array"""
    ax=array.get_axis_num('time')
    try:
        dt = xr.apply_ufunc(
            detrend_gufunc, array, ax,
            dask='allowed',
            output_dtypes=[float])
        #print('no nans found')
    except ValueError: 
        dt = xr.apply_ufunc(
            detrend_gufunc, array.ffill('time',limit=80).bfill('time',limit=80), ax,
            dask='allowed',
            output_dtypes=[float])
        #print('nans found, array filled using ffill and bfill')
    return dt

def first_member(ds,keep_member_id=False):
    arrays = []
    for sid in np.union1d(col.df.source_id.unique(),
           col2.df.source_id.unique()):
        ens_sum = ds.member_id.str.startswith(sid+'_').sum()
        #need this line since not every model in the data catalog has sea ice area 
        if ens_sum >= 1:
            ensemble = ds.sel(member_id=ds.member_id.str.startswith(sid+'_'))
            #removes the source_id and ripf member identifiers for sorting to find the first member
            #the member with the lowest ripf is the "first member"
            first = ensemble.sel(member_id=ensemble.member_id.str.split('split','_r').sel(split=1).str.replace(['i','p','f']
                            ,'').sortby(lambda x: x.astype(int)).member_id.isel(member_id=0))
            if keep_member_id==False:
                first = first.expand_dims(dim={'member_id': [sid]})
            first['member_id'] = first.member_id.astype(dtype='<U25')
            if 'time' in first.coords:
                if first.mean('time')!=np.nan:
                    arrays.append(first)
            elif 'year' in first.coords:
                if first.mean('year')!=np.nan:
                    arrays.append(first)
            else: 
                if first!=np.nan:
                    arrays.append(first)
        else:
            continue
    first_members = xr.concat(arrays,'member_id')
    return first_members

def find_nan_surrounded_by_nan(data, threshold=0.8):
    """
    Find NaN grid cells in a 3D xarray.DataArray (lat, lon, time) that are surrounded
    by at least `threshold` fraction of NaN values in their neighboring cells for each time step.
    
    Parameters:
        data (xr.DataArray): Input 3D DataArray with dimensions (time, lat, lon).
        threshold (float): Fraction of neighbors that must be NaN for a cell to be marked as True.
        
    Returns:
        xr.DataArray: A boolean DataArray with the same dimensions as `data`,
                      where True indicates NaN grid cells surrounded by NaN values.
    """
    def process_single_time_slice(slice_2d):
        """Process a single 2D slice of the DataArray."""
        # Create a padded array to check neighbors
        padded_data = np.pad(slice_2d, pad_width=1, mode='constant', constant_values=np.nan)

        # Initialize a mask for NaN grid cells surrounded by NaN values
        nan_surrounded_by_nan = np.full(slice_2d.shape, False)

        # Loop through the array (excluding padding) and check neighbors
        for i in range(1, padded_data.shape[0] - 1):
            for j in range(1, padded_data.shape[1] - 1):
                # Extract 3x3 neighborhood (including the center point)
                neighbors = padded_data[i-1:i+2, j-1:j+2]
                
                # Only check if the center point is NaN
                if np.isnan(neighbors[1, 1]):
                    # Count NaN values in the neighborhood (excluding the center point)
                    nan_count = np.sum(~np.isnan(neighbors)) - int(~np.isnan(neighbors[1, 1]))
                    
                    # Total possible neighbors (8 for interior points, fewer at edges/corners)
                    total_neighbors = np.prod(neighbors.shape) - 1  # Exclude center point
                    
                    # Check if NaN percentage meets the threshold
                    if nan_count / total_neighbors >= threshold:
                        nan_surrounded_by_nan[i-1, j-1] = True

        return nan_surrounded_by_nan

    # Apply the function across the time dimension
    result = xr.apply_ufunc(
        process_single_time_slice,
        data,
        input_core_dims=[["y", "x"]],
        output_core_dims=[["y", "x"]],
        vectorize=True,  # Apply function independently for each time slice
        dask="parallelized",  # Enable Dask for parallel computation if needed
        output_dtypes=[bool]
    )

    # Return the result
    return result.rename("nan_surrounded_by_nan")

# function taken from xskillscore
def MAE(model, obs, dim=None, skipna=True, weights=None):
    res = np.abs(model - obs)
    if weights is not None:
        res = res.weighted(weights)
    res = res.mean(dim=dim, skipna=skipna)
    return res

def to_monthly(ds):
    year = ds.time.dt.year
    month = ds.time.dt.month
    # assign new coords
    ds = ds.assign_coords(year=("time", year.data), month=("time", month.data))
    # reshape the array to (..., "month", "year")
    return ds.set_index(time=("year", "month")).unstack("time") 

def force_time_to_datetime64(ds, as_month_start=False):
    """
    Converts ds.time to datetime64[ns], if possible.
    Optionally rounds to start of month (useful for monthly data).
    """
    try:
        time_values = ds.time.values

        # Case 1: Already datetime64[ns]
        if np.issubdtype(time_values.dtype, np.datetime64):
            return ds

        # Case 2: Convert pandas Timestamp, object, or cftime to datetime64
        time_converted = pd.to_datetime(time_values)

        # Optional: floor to month if needed
        if as_month_start:
            time_converted = time_converted.to_period("M").to_timestamp()

        ds["time"] = ("time", time_converted)
        return ds

    except Exception as e:
        print(f"⚠️ Failed to convert time to datetime64: {e}")
        return ds

def regrid(ds,new_grid=None,method='conservative_normed'):
    ds_out=new_grid
    locstream_in=False
    skipna=True
    extrap_method=None
    regridder = xe.Regridder(ds, ds_out, method
                            ,ignore_degenerate=True,extrap_method=extrap_method,periodic=True,locstream_in=locstream_in)
    ds_new = regridder(ds,skipna=skipna)
    return ds_new.where(ds_new.mask).chunk({'y':ds_new.y.size,'x':ds_new.x.size})