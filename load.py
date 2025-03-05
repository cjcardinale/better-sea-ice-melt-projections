#make a thickness threshold variable at the beginning (maybe set it to 10)
#e.g., thick_thresh=10 #m
import xarray as xr
import cf_xarray as cfxr
import xesmf as xe
import intake
from intake_esm import DerivedVariableRegistry
import regionmask
import numpy as np
import pandas as pd
from dask import delayed,compute
from tqdm.notebook import tqdm
import geopandas as gp
from xmip.preprocessing import rename_cmip6, promote_empty_dims, broadcast_lonlat, replace_x_y_nominal_lat_lon, combined_preprocessing, correct_lon, parse_lon_lat_bounds, correct_coordinates, maybe_convert_bounds_to_vertex, maybe_convert_vertex_to_bounds, sort_vertex_order, fix_metadata, correct_units
from importlib.resources import files
import os
import warnings
from pyesgf.search import SearchConnection
warnings.filterwarnings('ignore')
from io import StringIO  
import sys
from copy import deepcopy
from pyproj import Geod
from scipy.interpolate import griddata
from dask.diagnostics import ProgressBar

dvr = DerivedVariableRegistry()
@dvr.register(variable='sifb_d', query={'variable_id': ['sithick','sisnthick','siconc']})
def calc_freeboard(ds):
    rho_w = 1026 #kg/m3
    rho_i = 916 #kg/m3
    rho_sn = 330 #kg/m3
    if 'source_id' in ds.attrs:
        if ds.attrs['source_id']=='TaiESM1':
            ds['sithick']=ds['sithick']/ds['siconc']/(ds['siconc']/100)
    H_i = ds.sithick.where(lambda x:np.abs(x)<10)
    H_sn = ds.sisnthick.where(lambda x:np.abs(x)<10)
    ds['sifb_d'] = H_i * ((rho_w - rho_i)/rho_w) - H_sn * (rho_sn/rho_w)
    return ds

@dvr.register(variable='sifb_d2', query={'variable_id': ['sivol','sisnthick','siconc']})
def calc_freeboard2(ds):
    rho_w = 1026 #kg/m3
    rho_i = 916 #kg/m3
    rho_sn = 330 #kg/m3
    H_i = (ds.sivol/(ds.siconc.where(ds.siconc>0)/100)).where(lambda x:np.abs(x)<10)
    H_sn = ds.sisnthick.where(lambda x:np.abs(x)<10)
    ds['sifb_d2'] = H_i * ((rho_w - rho_i)/rho_w) - H_sn * (rho_sn/rho_w)
    return ds

@dvr.register(variable='rhoi', query={'variable_id': ['sithick','sisnthick','sifb','siconc']})
def calc_rhoi(ds):
    rho_w = 1026 #kg/m3
    rho_sn = 330 #kg/m3
    if 'source_id' in ds.attrs:
        if ds.attrs['source_id']=='TaiESM1':
            ds['sithick']=ds['sithick']/ds['siconc']/(ds['siconc']/100)
    rho_ice = rho_w - ((rho_w*ds.sifb.where(lambda x:np.logical_and(x!=0, np.abs(x)<10))
                        + rho_sn*ds.sisnthick.where(lambda x:np.logical_and(x!=0, np.abs(x)<10))) / ds.sithick.where(lambda x:np.logical_and(x!=0, np.abs(x)<10)))
    ds['rhoi'] = rho_ice
    return ds

@dvr.register(variable='rhoi2', query={'variable_id': ['sivol','simass','siconc']})
def calc_rhoi2(ds):
    ds['rhoi2'] = ds['simass']/ds['sivol']
    return ds

@dvr.register(variable='sit_d', query={'variable_id': ['sivol','siconc']})
def calc_sit(ds):
    ds['sit_d'] = ds.sivol/(ds.siconc.where(ds.siconc>0)/100)
    return ds

def data_path(file):
    return files('files').joinpath(file)
    
grid_CESM2 = xr.open_dataset(data_path('CESM2_grid.nc'))
grid_ATL20_nh = xr.open_dataset(data_path('IS2_grid.nc'))
grid_OSISAF_nh = xr.open_dataset(data_path('OSISAF_nh_grid.nc'))
grid_OSISAF_sh = xr.open_dataset(data_path('OSISAF_sh_grid.nc'))
grid_ATL20_sh = xr.open_dataset(data_path('ATL20_grid.nc'))
NH_seaice_regions = gp.read_file(data_path('NSIDC-0780_SeaIceRegions_NH_v1.0.shp'))
SH_seaice_regions =gp.read_file(data_path('NSIDC-0780_SeaIceRegions_SH-NASA_v1.0.shp'))
ATL20_area_NH = xr.open_dataset(data_path('NSIDC0771_CellArea_PS_N25km_v1.0.nc')).cell_area
ATL20_area_SH = xr.open_dataset(data_path('NSIDC0771_CellArea_PS_S25km_v1.0.nc')).cell_area

def add_corners(ds):
        ds2 = ds.copy()
        ds3 = ds.copy()
        if ds.lon.min()>=0:
            ds2['lon'] = ds.lon-180
            ds3['lon'] = ds.lon-180
            lon_correction = 180
        else:
            lon_correction = 0 
        ds2['lon'] = ds2.lon.where(ds2.lon>0)
        ds3['lon'] = ds3.lon.where(ds3.lon<0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ds2 = ds2.cf.add_bounds(['lon','lat'])
            ds3 = ds3.cf.add_bounds(['lon','lat'])
        ds3['lon_bounds'] = ds2.lon_bounds.fillna(0) + ds3.lon_bounds.fillna(0) + lon_correction
        ds3['lon'] = ds.lon
        lat_corners = cfxr.bounds_to_vertices(ds3.lat_bounds.chunk(dict(bounds=-1,y=-1,x=-1)), "bounds", order=None)
        lon_corners = cfxr.bounds_to_vertices(ds3.lon_bounds.chunk(dict(bounds=-1,y=-1,x=-1)), "bounds", order=None)
        ds3=ds3.assign_coords(lon_b=lon_corners, lat_b=lat_corners)
        ds3=ds3.rename({'y_vertices':'y_b','x_vertices':'x_b'}).drop_vars(['lat_bounds','lon_bounds'])
        return ds3

def complete_preprocessing(ds):
    if 'lat' in ds.coords and 'latitude' in ds.coords and 'y' not in ds.coords:
        ds=ds.rename({'lat':'y','lon':'x'}).drop_vars(['lon_bnds','lat_bnds'], errors="ignore")
    ds = rename_cmip6(ds)
    ds = promote_empty_dims(ds)
    ds = correct_coordinates(ds)
    if 'x' in ds.variables or 'lon' in ds.variables:
        ds = broadcast_lonlat(ds)
        ds = correct_lon(ds)
        ds = sort_vertex_order(ds)
    try:
        ds = maybe_convert_bounds_to_vertex(ds)
    except Exception as error:
        pass
    ds = maybe_convert_vertex_to_bounds(ds)
    ds = fix_metadata(ds)
    if 'vertices_latitude' in ds.variables:
        ds = ds.drop_vars(['vertices_latitude','vertices_longitude'],errors='ignore')
    if 'nvertices' in ds.variables:
        ds=ds.rename({'nvertices':'vertex'})
    if 'vertex' in ds.variables and 'y' in ds.variables:
        if ds.vertex.size == 4 and ds.y.size>1:
            if 'lon_verticies' in ds.variables:
                lon_corners = cfxr.bounds_to_vertices(ds.lon_verticies.chunk(dict(vertex=-1,y=-1,x=-1)), "vertex", order=None)
                lat_corners = cfxr.bounds_to_vertices(ds.lat_verticies.chunk(dict(vertex=-1,y=-1,x=-1)), "vertex", order=None)
            if 'lon_bounds' in ds.variables and 'lon_verticies' not in ds.variables:
                lon_corners = cfxr.bounds_to_vertices(ds.lon_bounds.chunk(dict(vertex=-1,y=-1,x=-1)), "vertex", order=None)
                lat_corners = cfxr.bounds_to_vertices(ds.lat_bounds.chunk(dict(vertex=-1,y=-1,x=-1)), "vertex", order=None)
            ds=ds.assign_coords(lon_b=lon_corners, lat_b=lat_corners)
            ds=ds.rename({'y_vertices':'y_b','x_vertices':'x_b'})
    return ds

def convert_time(ds):
    if 'intake_esm_attrs:experiment_id' in ds.attrs:
        if ds.attrs['intake_esm_attrs:experiment_id'] == 'historical':
            ds = ds.sel(time=slice('1850-01','2014-12'))
        else:
            ds = ds.sel(time=slice('2015-01','2100-12'))
    elif 'experiment_id' in ds.attrs:
        if ds.attrs['experiment_id'] == 'historical':
            ds = ds.sel(time=slice('1850-01','2014-12'))
        else:
            ds = ds.sel(time=slice('2015-01','2100-12'))
    try:
        if 'table_id' in ds.attrs:
            if ds.attrs['table_id'] == 'SIday':
                ds['time'] = pd.DatetimeIndex(ds.time.dt.strftime('%Y-%m-%d').values)
                #ds = ds.resample(time='1MS').mean()
            if ds.attrs['table_id'] == 'SImon':
                ds['time'] = pd.DatetimeIndex(ds.time.dt.strftime('%Y-%m').values)
            return ds.drop_duplicates('time', keep='first')
    except AttributeError:
        return ds

def update_member_id(ds):
    if 'variant_label' in ds.variables:
        ds=ds.rename({'variant_label':'member_id'})
    elif 'variant_label' in ds.attrs and 'member_id' not in ds.variables:
        ds=ds.expand_dims({'member_id':[ds.attrs['variant_label']]})
    if 'sub_experiment_id' in ds.variables:
        ds = ds.isel(sub_experiment_id=0).drop_vars('sub_experiment_id')
    ds['member_id'] = (ds.attrs['source_id']+'_') + ds.member_id.astype('object')
    ds['member_id'] = ds.member_id.astype('<U25')
    ds = ds.expand_dims({'experiment_id':[ds.attrs['experiment_id']]})
    ds['experiment_id'] = ds.experiment_id.astype('<U10')
    return ds

def set_chunks(ds):
    return ds.chunk(chunks={'time': 200})

def postprocessing(ds):
    ds = ds.copy()
    if 'time' in ds.variables:
        ds = convert_time(ds)
        ds = update_member_id(ds)
        ds = set_chunks(ds)
        ds = ds.drop_vars(['area','sector'],errors='ignore')
        try:
            if ds[next(iter(ds.data_vars.dtypes))].units =='1e3 km3':
                if ds[next(iter(ds.data_vars.dtypes))].max() > 1000:
                    ds = ds/1000.
                if ds[next(iter(ds.data_vars.dtypes))].max() > 1e8:
                    ds = ds/1e9
                if 'y' in ds.dims:
                    ds = ds.max(['x','y'])
        except Exception as error:         
            pass
    return ds 

#load data from opendap url, needed to be in a function for list comprehension to work with try/except
def open_ds(file,chunks):
    try:
        ds = xr.open_dataset(file.opendap_url, chunks={'time': chunks})
        ds = complete_preprocessing(ds)
        return ds
    except Exception as error:
        pass

def calc_areacello_gufunc(lons,lats,lons2x,lats2x,lons2y,lats2y):
    geod = Geod(ellps='WGS84')
    _,_, distEW = geod.inv(lons,lats,lons2x,lats2x)
    _,_, distNS = geod.inv(lons,lats,lons2y,lats2y)
    pixel_area = distEW * distNS
    return pixel_area

def calc_areacello(ds):
    lons=ds.lon
    lons2x=ds.lon.shift(x=1)
    lons2y=ds.lon.shift(y=1)
    lats=ds.lat
    lats2x=ds.lat.shift(x=1)
    lats2y=ds.lat.shift(y=1)
    area = xr.apply_ufunc(
        calc_areacello_gufunc,
        lons,lats,lons2x,lats2x,lons2y,lats2y,
        dask='allowed',
        output_dtypes=[float])
    area = area.fillna(area.min())
    area['areacello']=area
    return area

class CMIP6():
    def __init__(self, variable, experiment_id, compare_exp=None, source_id='all', sector_mean=None,sector_sum=None, members=None,load_from_cloud=True,time_chunks=200,
                 grid_label=['gn'], new_grid=None, method='conservative_normed',client=False,sic_mask=None,verbose=False,skip_sids=None,table_id=None,distrib=True,
                esgf_url='https://esgf-node.llnl.gov/esg-search',
                 cat_url="https://cmip6-pds.s3.amazonaws.com/pangeo-cmip6.json",
                 cat_url2="https://storage.googleapis.com/cmip6/cmip6-pgf-ingestion-test/catalog/catalog.json"):
        self.variable = variable
        self.experiment_id = experiment_id
        self.compare_exp = compare_exp
        self.source_id = source_id 
        self.sector_mean = sector_mean
        if self.sector_mean in ['Inner Arctic','IA']:
           self.sector_mean = 'Inner_Arctic'
        self.sector_sum = sector_sum
        if self.sector_sum in ['Inner Arctic','IA']:
           self.sector_sum = 'Inner_Arctic' 
        self.members = members
        self.grid_label = grid_label
        self.new_grid = new_grid
        self.method = method
        self.client = client
        self.sic_mask = sic_mask
        self.verbose = verbose
        self.skip_sids = skip_sids
        if type(self.skip_sids)==str:
            self.skip_sids = [self.skip_sids]
        if type(self.grid_label)==str:
            self.grid_label = [self.grid_label]
        if type(self.experiment_id)==str:
            self.experiment_id = [self.experiment_id]
        if type(self.source_id)==str:
            self.source_id = [self.source_id]
        self.chunks = time_chunks
        self.tid = table_id
        self.load_from_cloud = load_from_cloud
        if self.variable in ['sia','sit','sit_d','siv','snt','sifb','sifb_d','sifb_d2','sic','rhoi','rhoi2'] and self.tid is None:
            self.tid = 'SImon'
        if self.variable in ['tas','ts'] and self.tid is None:
            self.tid = 'Amon'
        if self.variable in ['tos'] and self.tid is None:
            self.tid = 'Omon'

        self.col = intake.open_esm_datastore(cat_url,registry=dvr)
        self.col2 = intake.open_esm_datastore(cat_url2,registry=dvr)
        conn = SearchConnection(esgf_url, distrib=distrib)
        self.col_esgf = conn.new_context(
            facets='source_id,experiment_id,variable_id,table_id,grid_label,member_id',
            project='CMIP6',replica=None)
            
    def _get_cat(self,vids,tid,grid,detailed=False):
        ####we don't really need to reduce source ids at this point unless it is computationally expensive
        ####we can search for where members/source_ids match after data is loaded
        if self.compare_exp==None:
            args = {'experiment_id':self.experiment_id,'table_id':tid,'grid_label':[],'source_id':[]}
        else:
            args = {'experiment_id':self.compare_exp,'table_id':tid,'grid_label':[],'source_id':[]}
        if grid!='all':
            args['grid_label'].extend([grid])
        if self.source_id!=['all']:
            args['source_id'].extend(self.source_id)
        args = {k: v for k, v in args.items() if len(v)!=0}
        if self.variable in ['sifb','siitdconc','siitdsnthick','siitdthick','rhoi']:
            c = self.col2
        else:
            c = self.col
        cat_tgt = c.search(**args,variable_id=vids['tgt'],require_all_on=['source_id','member_id']).search(experiment_id=self.experiment_id)
        cat_awgt = c.search(**args,variable_id=vids['awgt'],require_all_on=['source_id','member_id']).search(experiment_id=self.experiment_id)
        cat_aswgt = c.search(**args,variable_id=vids['aswgt'],require_all_on=['source_id','member_id']).search(experiment_id=self.experiment_id)
        ####need to add siconc here because sit needs to be converted in 'TaiESM1' by dividing by siconc twice
        ####but I just want to add siconc for 'TaiESM1' only (no need to load siconc for all models if sic_mask==None)
        if self.sic_mask==None and self.variable in ['sit'] and (self.source_id[0] in ['all','TaiESM1'] or 'TaiESM1' in self.source_id):
            vids2 = deepcopy(vids)
            [vids2[list(vids2.keys())[x]].append('siconc') for x in [0,1,2] if vids2[list(vids2.keys())[x]][0] is not None]
            cat_tgt2 = c.search(**args,variable_id=vids2['tgt'],require_all_on=['source_id','member_id']).search(experiment_id=self.experiment_id,source_id='TaiESM1')
            cat_awgt2 = c.search(**args,variable_id=vids2['awgt'],require_all_on=['source_id','member_id']).search(experiment_id=self.experiment_id,source_id='TaiESM1')
            cat_aswgt2 = c.search(**args,variable_id=vids2['aswgt'],require_all_on=['source_id','member_id']).search(experiment_id=self.experiment_id,source_id='TaiESM1')
            df_tgt = pd.concat([cat_tgt.df,cat_tgt2.df]).drop_duplicates()
            df_awgt = pd.concat([cat_awgt.df,cat_awgt2.df]).drop_duplicates()
            df_aswgt = pd.concat([cat_aswgt.df,cat_aswgt2.df]).drop_duplicates()
            cat_tgt.esmcat._df = df_tgt
            cat_awgt.esmcat._df = df_awgt
            cat_aswgt.esmcat._df = df_aswgt
        cat = {'tgt':cat_tgt,'awgt':cat_awgt,'aswgt':cat_aswgt}

        if self.variable in ['sifb_d','sifb_d2','sit_d','rhoi','rhoi2']:
            if vids['tgt'][0]!=None:
                vids_tgt_esgf = dvr[self.variable].query['variable_id']
            else:
                vids_tgt_esgf = vids['tgt']
            if vids['awgt'][0]!=None:
                vids_awgt_esgf = dvr[self.variable].query['variable_id']
            else:
                vids_awgt_esgf = vids['awgt']
                
        else: 
            vids_tgt_esgf = vids['tgt']
            vids_awgt_esgf = vids['awgt']
        
        cat_esgf_tgt = self.col_esgf.constrain(**args,variable_id=vids_tgt_esgf
                                          #,from_timestamp="1850-01-01T00:00:00Z"
                                           #    , to_timestamp="2100-12-31T23:59:59Z"
                                              ).constrain(experiment_id=self.experiment_id)
        cat_esgf_awgt = self.col_esgf.constrain(**args,variable_id=vids_awgt_esgf
                                          #,from_timestamp="1850-01-01T00:00:00Z"
                                            #    , to_timestamp="2100-12-31T23:59:59Z"
                                               ).constrain(experiment_id=self.experiment_id)
        cat_esgf_aswgt = self.col_esgf.constrain(**args,variable_id=vids['aswgt']
                                           #,from_timestamp="1850-01-01T00:00:00Z"
                                            #     , to_timestamp="2100-12-31T23:59:59Z"
                                                ).constrain(experiment_id=self.experiment_id)
        ####need to make another esgf catalog without any source ids since I cannot further constrain the catalog by source_id
        #####when already constrained by source_id
        if 'source_id' in args:
            del args['source_id']
        cat_esgf_tgt2 = self.col_esgf.constrain(**args,variable_id=vids_tgt_esgf
                                          #,from_timestamp="1850-01-01T00:00:00Z"
                                           #     , to_timestamp="2100-12-31T23:59:59Z"
                                               ).constrain(experiment_id=self.experiment_id)
        cat_esgf_awgt2 = self.col_esgf.constrain(**args,variable_id=vids_awgt_esgf
                                           #,from_timestamp="1850-01-01T00:00:00Z"
                                           #      , to_timestamp="2100-12-31T23:59:59Z"
                                                ).constrain(experiment_id=self.experiment_id)
        cat_esgf_aswgt2 = self.col_esgf.constrain(**args,variable_id=vids['aswgt']
                                            #,from_timestamp="1850-01-01T00:00:00Z"
                                            #      , to_timestamp="2100-12-31T23:59:59Z"
                                                 ).constrain(experiment_id=self.experiment_id)
        cat_esgf = {'tgt':cat_esgf_tgt,'awgt':cat_esgf_awgt,'aswgt':cat_esgf_aswgt,
                   'tgt2':cat_esgf_tgt2,'awgt2':cat_esgf_awgt2,'aswgt2':cat_esgf_aswgt2}
        return cat,cat_esgf
    
    def _get_vids(self):
        try:
            if self.variable=='sia' and self.sector_sum=='NH':
                vids = {'tgt':['siarean'],'awgt':['siconc'],'aswgt':[None]}
            if self.variable=='sia' and (self.sector_sum=='Inner_Arctic' or isinstance(self.sector_sum, dict)):
                vids = {'tgt':[None],'awgt':['siconc'],'aswgt':[None]}
            if self.variable=='sia' and self.sector_sum=='SH':
                vids = {'tgt':['siareas'],'awgt':['siconc'],'aswgt':[None]}

            if self.variable=='siv' and self.sector_sum=='NH':
                vids = {'tgt':['sivoln'],'awgt':['sivol'],'aswgt':['sithick','siconc']}
            if self.variable=='siv' and self.sector_sum=='SH':
                vids = {'tgt':['sivols'],'awgt':['sivol'],'aswgt':['sithick','siconc']}
            if self.variable=='siv' and (self.sector_sum=='Inner_Arctic' or isinstance(self.sector_sum, dict)):
                vids = {'tgt':[None],'awgt':['sivol'],'aswgt':['sithick','siconc']}
                
            if self.variable=='sic' and (isinstance(self.new_grid,xr.Dataset) or self.new_grid==None):
                vids = {'tgt':['siconc'],'awgt':[None],'aswgt':[None]}
            if self.variable=='sic' and self.sector_mean!=None:
                vids = {'tgt':[None],'awgt':['siconc'],'aswgt':[None]}

            if self.variable=='sit' and (isinstance(self.new_grid,xr.Dataset) or self.new_grid==None):
                vids = {'tgt':['sithick'],'awgt':[None],'aswgt':[None]}
            if self.variable=='sit' and self.sector_mean!=None:
                vids = {'tgt':[None],'awgt':['sithick'],'aswgt':[None]}

            if self.variable=='snt' and (isinstance(self.new_grid,xr.Dataset) or self.new_grid==None):
                vids = {'tgt':['sisnthick'],'awgt':[None],'aswgt':[None]}
            if self.variable=='snt' and self.sector_mean!=None:
                vids = {'tgt':[None],'awgt':['sisnthick'],'aswgt':[None]}

            if self.variable not in ['sia','siv','sic','sit','snt'] and (isinstance(self.new_grid,xr.Dataset) or self.new_grid==None):
                vids = {'tgt':[self.variable],'awgt':[None],'aswgt':[None]}
            if self.variable not in ['sia','siv','sic','sit','snt'] and self.sector_mean!=None:
                vids = {'tgt':[None],'awgt':[self.variable],'aswgt':[None]}
        
            if self.sic_mask!=None: 
                [vids[list(vids.keys())[x]].append('siconc') for x in [0,1,2] if vids[list(vids.keys())[x]][0] is not None]         
            return vids
        except Exception as error:
            if self.verbose==True:
                print("An error occurred:", type(error).__name__, "–", error)
                print('Warning: Variable_id or other attribute error. Check attributes.')
    
    def _convert_to_dataset(self,ds):
        if self.sector_sum != None and not isinstance(self.sector_sum,dict):
            attrs={'sector':self.sector_sum}
        elif self.sector_mean != None and not isinstance(self.sector_mean,dict):
            attrs={'sector':self.sector_mean}
        elif isinstance(self.new_grid,xr.Dataset):
            attrs={'description':'regridded'}
        elif isinstance(self.sector_mean,dict):
            if list(self.sector_mean.keys())[0] == 'Arctic':
                df = NH_seaice_regions
            if list(self.sector_mean.keys())[0] == 'Antarctic':
                df = SH_seaice_regions
            attrs = {'sector':list(self.sector_mean.keys())[0]+[': '+', '.join(m for i,m in enumerate(
                df.Region.where((df.index).isin(list(self.sector_mean.values())[0])).dropna()))][0]}
        elif isinstance(self.sector_sum,dict):
            if list(self.sector_sum.keys())[0] == 'Arctic':
                df = NH_seaice_regions
            if list(self.sector_sum.keys())[0] == 'Antarctic':
                df = SH_seaice_regions
            attrs = {'sector':list(self.sector_sum.keys())[0]+[': '+', '.join(m for i,m in enumerate(
                df.Region.where((df.index).isin(list(self.sector_sum.values())[0])).dropna()))][0]}
        else:
            attrs={'description':'No spatial subsetting or regridding'}
        ds = ds.assign_attrs(attrs)
        ds = ds.to_dataset(name=self.variable)
        if self.variable == 'sifb_d2':
            ds = ds.rename({'sifb_d2':'sifb_d'})
        if self.variable == 'sit_d':
            ds = ds.rename({'sit_d':'sit'})
        ds = ds.assign_attrs(attrs)
        return ds
    
    def _fix_grids(self,ds,weight):
        ds=ds.copy()
        if 'lat' in ds.coords and 'lat' in weight.coords and 'y' in ds.coords and 'x' in weight.coords:
            if ds.lat.max().values>90 or 'time' in ds.lat.dims or ds.lat.isnull().sum()>0:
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
        if self.new_grid!=None:
            if ds.lon_b.max()>90 and 'lat_b' in weight.coords:
                ds['lat_b'] = weight.lat_b
                ds['lon_b'] = weight.lon_b
                ds['y_b'] = weight.y_b
                ds['x_b'] = weight.x_b
                ds['lat'] = weight.lat
                ds['lon'] = weight.lon
                ds['y'] = weight.y
                ds['x'] = weight.x
        return ds,weight

    def _remove_vars(self, ds):
        ds = ds.copy()
        if 'dcpp_init_year' in ds.dims:
            ds = ds.isel(dcpp_init_year=0)  
        if 'nodes' in ds.dims:
            ds=ds.isel(nodes=0)
        if self.sector_mean is not None or self.sector_sum is not None:
            if 'x' in ds.dims and ds.x.size==1:
                ds=ds.isel(x=0,y=0).drop_vars(['x','y','lat','lon'], errors="ignore")
            if 'vertex' in ds.dims:
                ds=ds.isel(vertex=0)
            if 'bnds' in ds.dims:
                ds=ds.isel(bnds=0)
        ds = ds.drop_vars(['sector','dcpp_init_year','nodes','type','time_bounds','vertex','bnds','iceband_bnds'], errors="ignore") 
        return ds
    
    def _get_area(self,sid,grid):
        ####no areacello for 'UKESM1-1-LL', so use 'UKESM1-0-LL' instead (same grid it appears)
        if sid == 'UKESM1-1-LL':
            sid = 'UKESM1-0-LL'
        ####the only areacello for NESM3 has wrong resolution for some reason
        ####CESM2 appears to have the same grid, with maybe slightly different ocean masking
        if sid == 'NESM3':
            sid = 'CESM2'
        area_subset = self.col.search(experiment_id=self.experiment_id, variable_id=['areacello'],
                                 source_id=[sid],table_id=['Ofx'], grid_label=grid)
        if area_subset.df.source_id.size == 0:
            area_subset = self.col.search(variable_id=['areacello'],
                                     source_id=[sid],table_id=['Ofx'], grid_label=grid) 
        df = area_subset.df.groupby(['source_id']).first().reset_index()
        area_subset.esmcat._df = df
        area_dict = area_subset.to_dataset_dict(aggregate=True,xarray_open_kwargs={"consolidated": True, 'decode_times':False}
                                                ,storage_options={"anon": True},preprocess=complete_preprocessing,progressbar=False)
        if bool(area_dict):
            area = area_dict[list(area_dict.keys())[0]].squeeze()
            area = area.where(area<1e35)
            area = area.drop_vars(['member_id','dcpp_init_year'], errors="ignore")
            return area
        area_subset = self.col_esgf.search(source_id=sid,variable_id='areacello',grid_label=grid)
        for s in area_subset:
            files = s.file_context().search()
            dsets_esgf = [open_ds(file,self.chunks) for file in files]
            if len(dsets_esgf) != 0:
                dsets_esgf = list(filter(lambda x: x is not None, dsets_esgf))
                if len(dsets_esgf) != 0:
                    if isinstance(dsets_esgf[0],xr.Dataset):
                        area = dsets_esgf[0]
                        return area
    
    def _get_ocean_mask(self,sid,grid):
        ocean_subset = self.col.search(experiment_id=self.experiment_id, variable_id=['sftof'],
                                  source_id=[sid],table_id=['Ofx'], grid_label=grid)
        if ocean_subset.df.source_id.size == 0:
            ocean_subset = self.col.search(variable_id=['sftof'],
                                      source_id=[sid],table_id=['Ofx'], grid_label=grid)
        df = ocean_subset.df.groupby(['source_id']).first().reset_index()
        ocean_subset.esmcat._df = df
        ocean_dict = ocean_subset.to_dataset_dict(aggregate=True,xarray_open_kwargs={"consolidated": True, 'decode_times':False}
                                                  ,storage_options={"anon": True},preprocess=complete_preprocessing,progressbar=False)
        if bool(ocean_dict):
            ocean = ocean_dict[list(ocean_dict.keys())[0]].squeeze()
            return ocean
        ocean_subset = self.col_esgf.search(source_id=sid,variable_id='sftof',grid_label=grid)
        for s in ocean_subset:
            files = s.file_context().search()
            dsets_esgf = [open_ds(file,self.chunks) for file in files]
            if len(dsets_esgf) != 0:
                dsets_esgf = list(filter(lambda x: x is not None, dsets_esgf))
                if len(dsets_esgf) != 0:
                    if isinstance(dsets_esgf[0],xr.Dataset):
                        ocean = dsets_esgf[0]
                        return ocean
    
    def _spatial_average(self,ds,weight=None,sic=None):
        ds = ds.copy()
        if 'lat' in ds.coords and 'y' in ds.dims:
            if self.sector_mean == 'NH':
                ds_subset = ds.where(ds.lat>0)
                lat = ds.lat.where(ds.lat>0)
            elif self.sector_mean == 'SH':
                ds_subset = ds.where(ds.lat<0)
                lat = ds.lat.where(ds.lat<0)
            elif self.sector_mean == 'Arctic':
                ds_subset = ds.where(ds.lat>60)
                lat = ds.lat.where(ds.lat>60)
            elif self.sector_mean == 'Antarctic':
                ds_subset = ds.where(ds.lat<-60)
                lat = ds.lat.where(ds.lat<-60)
            elif self.sector_mean == 'Inner_Arctic':
                df = NH_seaice_regions
                mask = regionmask.mask_geopandas(df, ds.lon, ds.lat,overlap=False)
                ds_subset = ds.where(mask.isin([0,1,2,3,4,5,6]))
                lat = ds.lat.where(mask.isin([0,1,2,3,4,5,6]))
            elif isinstance(self.sector_mean, dict): 
                if list(self.sector_mean.keys())[0] == 'Arctic':
                    df = NH_seaice_regions
                    mask = regionmask.mask_geopandas(df, ds.lon, ds.lat,overlap=False)
                    ds_subset = ds.where(mask.isin(list(self.sector_mean.values())[0]))
                    lat = ds.lat.where(mask.isin(list(self.sector_mean.values())[0]))
            elif isinstance(self.sector_mean, dict): 
                if list(self.sector_mean.keys())[0] == 'Antarctic':
                    df = SH_seaice_regions
                    mask = regionmask.mask_geopandas(df, ds.lon, ds.lat,overlap=False)
                    ds_subset = ds.where(mask.isin(list(self.sector_mean.values())[0]))
                    lat = ds.lat.where(mask.isin(list(self.sector_mean.values())[0]))
            else: 
                ds_subset = ds
            if self.sic_mask!=None:
                ds_subset = ds_subset.where(sic>self.sic_mask)
            if not isinstance(weight,xr.DataArray):
                ####lat is already a 2D field, so each point is weighted without having to broadcast!
                ####if data is on a recticular grid, then we can just weight is by the cosine of lat
                lat = lat.where(ds_subset.notnull())
                weight=np.cos(np.deg2rad(lat))/np.cos(np.deg2rad(lat)).mean('y')
                ds_mean = (ds_subset*weight).mean(['x','y'])
            else:
                ####if data is on a curvilinear grid, we need to weight it by the grid-cell area
                ####here, we just compute the average over the area where there is data or where sea ice variables are not 0
                ds_subset,weight = self._fix_grids(ds_subset,weight)
                ####should we add sifb here, or are we allowing negative freeboard values?
                if self.variable in ['sit','snt','sic']: 
                    ds_mean = ((ds_subset*weight).sum(['x', 'y'],min_count=1)
                               /weight.where(np.logical_and(ds_subset.notnull(),ds_subset>0)).sum(['x','y']))
                else:
                    ds_mean = ((ds_subset*weight).sum(['x', 'y'],min_count=1)
                               /weight.where(ds_subset.notnull()).sum(['x','y']))
        return ds_mean
            
    def _weighted_sum(self,ds,weight,vid,calc=True):
        ds=ds.copy()
        ds,weight = self._fix_grids(ds,weight)
        if self.sector_sum == 'NH':
            ds_subset = ds.where(ds.lat>0)
        if self.sector_sum == 'SH':
            ds_subset = ds.where(ds.lat<0)
        if self.sector_sum == 'Inner_Arctic':
            df = NH_seaice_regions
            mask = regionmask.mask_geopandas(df, ds.lon, ds.lat,overlap=False)
            ds_subset = ds.where(mask.isin([0,1,2,3,4,5,6]))
        elif isinstance(self.sector_sum, dict): 
            if list(self.sector_sum.keys())[0] == 'Arctic':
                df = NH_seaice_regions
                mask = regionmask.mask_geopandas(df, ds.lon, ds.lat,overlap=False)
                ds_subset = ds.where(mask.isin(list(self.sector_sum.values())[0]))
            if  list(self.sector_sum.keys())[0] == 'Antarctic':  
                df = SH_seaice_regions
                mask = regionmask.mask_geopandas(df, ds.lon, ds.lat,overlap=False)
                ds_subset = ds.where(mask.isin(list(self.sector_sum.values())[0]))
        if vid == 'siconc':
            ds_subset = ds_subset/100
        ####if calc==False, then don't compute the sum, just compute the grid-cell weights
        if calc==False:
            weight = (ds_subset*weight)
            return weight
        if calc==True:
            weighted_sum = (ds_subset*weight).sum(['x', 'y'],min_count=1)*10**-12
            return weighted_sum
    
    def _regrid(self,ds,sid,new_grid=None):
        unstr_sids = ['ICON-ESM-LR','AWI-CM-1-1-MR', 'AWI-ESM-1-1-LR']
        if sid not in unstr_sids:
            if ds.lon.isel(x=0).mean()==360 and ds.lon.isel(x=1).mean()==1.:
                ds = ds.roll(x=-1,roll_coords=True)
        if self.new_grid == None:
            ds_out=new_grid
        else:
            ds_out=self.new_grid
        if self.method=='bilinear' and sid not in unstr_sids:
            ds['mask'] = ds.mask.where(ds.mask>0)
            ds['mask'].loc[dict(y=ds['mask'].y[-1])] = ds['mask'].loc[dict(y=ds['mask'].y[-1])].fillna(0)
            extrap_method='inverse_dist'
            locstream_in=False
            skipna=False
            method = self.method
        elif self.method in ['conservative_normed','conservative'] and sid not in unstr_sids:
            if (ds.lon_b==180).sum()>ds.y.size:
                ####for some reason land masks as 180 here so we need to
                ####redo lon_b and lat_b with unmasked lon/lat coords for accurate regridding
                ds = add_corners(ds.drop_vars(['lon_b','lat_b']))
            locstream_in=False
            skipna=True
            extrap_method=None
            method = self.method
        elif sid in unstr_sids:
            ####unstructered grids can only be regridded using nearest_s2d
            method = 'nearest_s2d'
            locstream_in=True
            skipna=True
            extrap_method=None
        else:
            locstream_in=False
            extrap_method=None
            skipna=True
            method =self.method
        if ds.mask.shape != ds.lon.shape:
            ds['mask'] = ds.mask.transpose('x','y')
        regridder = xe.Regridder(ds, ds_out, method
                                 ,ignore_degenerate=True,extrap_method=extrap_method,periodic=True,locstream_in=locstream_in)
        ds_new = regridder(ds,skipna=skipna)
        return ds_new.where(ds_new.mask).chunk(chunks={'y':ds_new.y.size,'x':ds_new.x.size})

    def _load_data(self,vids,cat,cat_esgf,tid,grid):
        if self.variable in ['sifb_d','sifb_d2','sit_d','rhoi','rhoi2']:
            agg=True
            xr_dict = {'coords':'minimal','data_vars':'minimal','compat':'override','combine_attrs':'override'}
        else:
            agg=False
            xr_dict = {}
        datasets = []
        ####I used to skip these, but I keep them despite some regridding issues
        ####skip_sids = ['BCC-CSM2-MR','BCC-ESM1','CAS-ESM2-0']
        
        ####ICON-ESM-LR, AWI-CM-1-1-MR, AWI-ESM-1-1-LR all are on an unstructured grid and need to be regridded in a specific way
        unstr_sids = ['ICON-ESM-LR','AWI-CM-1-1-MR', 'AWI-ESM-1-1-LR']
        if vids['tgt'][0] is not None:
            if self.load_from_cloud == True:
                source_ids_cloud = cat['tgt'].df['source_id'].unique()
                if self.verbose==True:
                    print('{} loaded from the cloud: {}'.format(vids['tgt'],source_ids_cloud.tolist()))
                source_ids_esgf = np.array(list(cat_esgf['tgt'].facet_counts['source_id'].keys()))
                source_ids = np.union1d(source_ids_cloud,source_ids_esgf)
                source_ids_esgf = np.intersect1d(source_ids_esgf,
                   np.setxor1d(source_ids_cloud,source_ids_esgf))
                if self.verbose==True:
                    print('{} loaded via OpenDap: {}'.format(vids['tgt'],source_ids_esgf.tolist()))
            if self.load_from_cloud == False:
                source_ids_cloud = []
                source_ids_esgf = source_ids = np.array(list(cat_esgf['tgt'].facet_counts['source_id'].keys()))
                if self.verbose==True:
                    print('{} loaded via OpenDap: {}'.format(vids['tgt'],source_ids_esgf.tolist()))
            for sid in (pbar := tqdm(source_ids,leave=False)):
                pbar.set_description(f"{self.variable}: {sid}")
            #for sid in source_ids:
                #if sid in skip_sids:
                #    continue
                if sid in source_ids_cloud:
                    if sid in self.skip_sids:
                        continue
                    try:
                        subset = cat['tgt'].search(source_id=sid)
                        if self.members=='first':
                            if subset.search(member_id='r1i1p1f1').df.member_id.size>=1:
                                subset = subset.search(member_id='r1i1p1f1')
                            elif subset.search(member_id='r1i1p1f2').df.member_id.size>=1:
                                subset = subset.search(member_id='r1i1p1f2')
                            elif subset.search(member_id='r1i1p1f3').df.member_id.size>=1:
                                subset = subset.search(member_id='r1i1p1f3')
                            else:
                                subset = subset.search(member_id='r1i1p2f1')
                            agg=True
                        try:
                            ds_dict = subset.to_dataset_dict(aggregate=agg,xarray_open_kwargs={"consolidated": True,'decode_times': True,'use_cftime':True}
                                                                ,storage_options={"anon": True},preprocess=complete_preprocessing,progressbar=False
                                                        ,xarray_combine_by_coords_kwargs=xr_dict)
                        except Exception as error:
                            ds_dict = subset.to_dataset_dict(aggregate=agg,xarray_open_kwargs={"consolidated": True,'decode_times': True,'use_cftime':False}
                                                                ,storage_options={"anon": True},preprocess=complete_preprocessing,progressbar=False
                                                        ,xarray_combine_by_coords_kwargs=xr_dict)
                        dsets = list(map(postprocessing,ds_dict.values()))
                        dsets = list(map(self._remove_vars,dsets))
                        dsets = [xr.combine_by_coords([ds for ds in dsets if ds.experiment_id.values[0]==exp]
                                ,coords='minimal',data_vars='minimal',compat='override',combine_attrs='override') 
                                for exp in self.experiment_id]
                    except Exception as error:
                        if self.verbose==True:
                            print("An error occurred:", type(error).__name__, "–", error)
                            print('Warning:{} from {} did not load (grid={})'.format(vids['tgt'],sid,grid))
                        continue
                if sid in source_ids_esgf:
                    if sid in self.skip_sids:
                        continue
                    try:
                        dsets = []
                        subset = cat_esgf['tgt2'].search(source_id=sid)
                        if self.members=='first':
                            subset = cat_esgf['tgt2'].constrain(source_id=sid)
                            if np.array(list(subset.constrain(member_id='r1i1p1f1').facet_counts['member_id'].keys())).size>=1:
                                subset = subset.search(member_id='r1i1p1f1')
                            elif np.array(list(subset.constrain(member_id='r1i1p1f2').facet_counts['member_id'].keys())).size>=1:
                                subset = subset.search(member_id='r1i1p1f2')
                            elif np.array(list(subset.constrain(member_id='r1i1p1f3').facet_counts['member_id'].keys())).size>=1:
                                subset = subset.search(member_id='r1i1p1f3')
                            else:
                                subset = subset.search(member_id='r1i1p2f1')
                        if self.variable in ['sifb_d','sifb_d2','sit_d','rhoi','rhoi2']:
                            vars = dvr[self.variable].query['variable_id']
                        else:
                            vars = vids['tgt']
                        if any(var not in list(cat_esgf['tgt2'].constrain(source_id=sid).facet_counts['variable_id'].keys()) for var in vars):
                            if self.verbose==True:
                                print('Warning: {} not found in {}'.format(vids['tgt'],sid))
                            continue
                        if self.sic_mask!=None and 'siconc' not in list(cat_esgf['tgt2'].constrain(source_id=sid).facet_counts['variable_id'].keys()):
                            if self.verbose==True:
                                print('Warning: siconc not found in {}'.format(sid))
                            continue
                        for s in subset:
                            files = s.file_context().search()
                            dsets_esgf = [open_ds(file,self.chunks) for file in files]
                            if len(dsets_esgf) != 0:
                                dsets_esgf = list(filter(lambda x: x is not None, dsets_esgf))
                                dsets_esgf = list(filter(lambda x: x.time.size>1, dsets_esgf))
                                if len(dsets_esgf) != 0:
                                    if isinstance(dsets_esgf[0],xr.Dataset):
                                        try:
                                            dsets_esgf = xr.combine_by_coords(list(map(postprocessing,dsets_esgf))
                                                                          ,coords='minimal',data_vars='minimal',compat='override',combine_attrs='override')
                                        except Exception:
                                            dsets_esgf = xr.combine_nested(list(map(postprocessing,dsets_esgf))
                                                                          ,coords='minimal',data_vars='minimal',compat='override',combine_attrs='override',concat_dim='time')                                        
                                        dsets.append(dsets_esgf)
                        dsets = list(map(self._remove_vars,dsets))
                        try:
                            dsets = [xr.combine_by_coords([ds for ds in dsets if ds.experiment_id.values[0]==exp if var in list(ds.keys())]
                                        ,coords='minimal',data_vars='minimal',compat='override',combine_attrs='override')
                                        for exp in self.experiment_id for var in vars]
                        except Exception:
                            dsets = [xr.combine_nested([ds for ds in dsets if ds.experiment_id.values[0]==exp if var in list(ds.keys())]
                                        ,coords='minimal',data_vars='minimal',compat='override',combine_attrs='override',concat_dim='member_id')
                                        for exp in self.experiment_id for var in vars]
                        dsets = [xr.combine_by_coords([ds for ds in dsets if 'experiment_id' in ds if ds.experiment_id.values[0]==exp]
                                    ,coords='minimal',data_vars='minimal',compat='override',combine_attrs='override',join='inner').drop_duplicates('member_id')
                                    for exp in self.experiment_id]
                        if self.variable in ['sifb_d','sifb_d2','sit_d','rhoi','rhoi2']:
                            if any(var not in dsets[0].data_vars for var in vars):
                                if self.verbose==True:
                                    print('Warning: {} not loaded from {}'.format(vids['tgt'],sid))
                                continue
                            dsets = list(map(dvr[self.variable].func,dsets))
                        if any(var not in dsets[0].data_vars for var in vids['tgt']):
                            if self.verbose==True:
                                print('Warning: {} not loaded from {}'.format(vids['tgt'],sid))
                            continue
                        if self.sic_mask!=None and 'siconc' not in dsets[0].data_vars:
                            if self.verbose==True:
                                print('Warning: siconc not loaded from {}'.format(sid))
                            continue
                    except Exception as error:
                        if self.verbose==True:
                            print("An error occurred:", type(error).__name__, "–", error)
                            print('Warning:{} from {} did not load (grid={})'.format(vids['tgt'],sid,grid))
                        continue
                    
                def add_tgt(ds):
                    if sid=='TaiESM1' and self.variable in ['sit']:
                        ds['sithick']=ds['sithick']/ds['siconc']/(ds['siconc']/100)                  
                    if self.variable in ['sit','snt','sifb','sifb_d','sifb_d2','sit_d']:
                        ds[vids['tgt'][0]] = ds[vids['tgt'][0]].where(lambda x:np.abs(x)<10)
                    if self.sic_mask!=None and self.new_grid==None:
                        sic = ds['siconc']/100
                        ds = ds.where(sic>self.sic_mask)
                    if self.sector_mean is not None:
                        if 'lat' in ds.coords and 'y' in ds.dims:
                            ds_mean = self._spatial_average(ds[vids['tgt'][0]])
                            ds_mean = self._remove_vars(ds_mean)
                            datasets.append(ds_mean)
                        else:
                            pass
                    elif self.new_grid is not None:
                        if self.variable not in ['tas','ts']:
                            try:
                                if 'lon_bounds' in ds.coords or 'lon_b' not in ds.coords:
                                    ds = add_corners(ds.drop_vars(['lon_bounds','lat_bounds','vertex','bounds'],errors="ignore"))
                                area = self._get_area(sid,grid)
                                try:
                                    area.compute()
                                except Exception:
                                    area = calc_areacello(ds)
                                if area is None or sid in ['KIOST-ESM','CAS-ESM2-0','BCC-CSM2-MR','BCC-ESM1']:
                                    area = calc_areacello(ds)
                                ds,area = self._fix_grids(ds,area)
                                ds = ds.assign_coords({'areacello':area.areacello})
                                ocean = self._get_ocean_mask(sid,grid)
                                ds,ocean = self._fix_grids(ds,ocean)
                                ds['mask']=(ocean.sftof/100)
                            except (IndexError,AttributeError,ValueError):
                                if self.sic_mask!=None:
                                    sic = ds['siconc']/100
                                    ds['mask'] = sic.isel(time=slice(0,120)).mean(['time']).isel(member_id=0).notnull().squeeze(
                                    ).drop_vars(['experiment_id','time','member_id','dcpp_init_year'],errors="ignore")
                                else:
                                    ds['mask'] = ds[vids['tgt'][0]].isel(time=slice(0,120)).mean(['time']).isel(member_id=0).notnull().squeeze(
                                    ).drop_vars(['experiment_id','time','member_id','dcpp_init_year'],errors="ignore")
                        try:
                            ds_new = self._regrid(ds,sid)
                            if self.sic_mask!=None and isinstance(self.new_grid,xr.Dataset):
                                sic = ds_new['siconc']/100
                                ds_new = ds_new.where(sic>self.sic_mask)
                            ds_new = self._remove_vars(ds_new)
                            datasets.append(ds_new[vids['tgt'][0]])
                        except Exception as error:
                            if self.verbose==True:
                                print("An error occurred:", type(error).__name__, "–", error)
                                print('Warning: Regridding failed for {} (grid={})'.format(sid,grid))
                    elif self.variable in ['sia','siv']:
                        ds = self._remove_vars(ds)
                        datasets.append(ds[vids['tgt'][0]])
                    else:
                        if self.variable not in ['tas','ts'] and sid not in unstr_sids:
                            try:
                                area = self._get_area(sid,grid)
                                try:
                                    area.compute()
                                except Exception:
                                    area = calc_areacello(ds)
                                if area is None or sid in ['KIOST-ESM','CAS-ESM2-0','BCC-CSM2-MR','BCC-ESM1']:
                                    area = calc_areacello(ds)
                                ds,area = self._fix_grids(ds,area)
                                ds = ds.assign_coords({'areacello':area.areacello})
                            except (IndexError,AttributeError,ValueError):
                                if self.verbose==True:
                                    print('Warning: areacello from {} did not load (grid={})'.format(sid,grid))
                                ds = ds.assign_attrs(areacello='not found for this model')
                            try:
                                ocean = self._get_ocean_mask(sid,grid)
                                mask = ocean.drop_vars(['member_id','dcpp_init_year'], errors="ignore").sftof
                            except (IndexError,AttributeError,ValueError):
                                if self.sic_mask!=None:
                                    mask = sic.isel(time=0,member_id=0).notnull().squeeze(
                                    ).drop_vars(['experiment_id','time','member_id','dcpp_init_year'],errors="ignore")
                                else:
                                    mask = ds[vids['tgt'][0]].mean(['time']).isel(member_id=0).notnull().squeeze(
                                    ).drop_vars(['experiment_id','time','member_id','dcpp_init_year'],errors="ignore")
                            ds = ds.assign_coords({'mask':mask})
                        if sid in unstr_sids:
                            try:
                                ocean = self._get_ocean_mask(sid,grid)
                                ds['mask']=(ocean.sftof/100)
                            except (IndexError,AttributeError,ValueError):
                                ds['mask'] = ds[vids['tgt'][0]].mean(['time']).isel(member_id=0).notnull().squeeze(
                                ).drop_vars(['experiment_id','time','member_id','dcpp_init_year'],errors="ignore")    
                            ds = self._regrid(ds,sid,grid_CESM2)
                        datasets.append(ds[vids['tgt'][0]])
                [add_tgt(ds) for ds in dsets if len(ds.data_vars)!=0]
                
        if vids['awgt'][0] is not None:
            if vids['tgt'][0] is not None:
                df = pd.concat([cat['tgt'].df,cat['awgt'].df]).drop_duplicates(
                    subset=['source_id','member_id','experiment_id'],keep='first').reset_index(drop=True)
                df = df[df['variable_id']==vids['awgt'][0]]
                cat['awgt'].esmcat._df = df
                source_ids_esgf = np.intersect1d(np.array(list(cat_esgf['awgt'].facet_counts['source_id'].keys())),
                                  np.setxor1d(np.array(list(cat_esgf['awgt'].facet_counts['source_id'].keys())),np.array(list(cat_esgf['tgt'].facet_counts['source_id'].keys()))))
            else:
                source_ids_esgf = np.array(list(cat_esgf['awgt'].facet_counts['source_id'].keys()))
            if self.load_from_cloud == True:
                source_ids_cloud = cat['awgt'].df['source_id'].unique()
                if self.verbose==True:
                    print('{} loaded from the cloud: {}'.format(vids['awgt'],source_ids_cloud.tolist()))
                source_ids = np.union1d(source_ids_cloud,source_ids_esgf)
                source_ids_esgf = np.intersect1d(source_ids_esgf,
                   np.setxor1d(source_ids_cloud,source_ids_esgf))
                if self.verbose==True:
                    print('{} loaded via OpenDap: {}'.format(vids['awgt'],source_ids_esgf.tolist()))   
            if self.load_from_cloud == False:
                source_ids_cloud = []
                source_ids = source_ids_esgf
                if self.verbose==True:
                    print('{} loaded via OpenDap: {}'.format(vids['awgt'],source_ids_esgf.tolist()))   
            
            for sid in (pbar := tqdm(source_ids,leave=False)):
                pbar.set_description(f"{self.variable}: {sid}")
            #for sid in source_ids:
                #if sid in skip_sids:
                #    continue
                    
                if sid in source_ids_cloud:
                    if sid in self.skip_sids:
                        continue
                    try:
                        subset = cat['awgt'].search(source_id=sid)
                        if self.members=='first':
                            if subset.search(member_id='r1i1p1f1').df.member_id.size==1:
                                subset = subset.search(member_id='r1i1p1f1')
                            elif subset.search(member_id='r1i1p1f2').df.member_id.size==1:
                                subset = subset.search(member_id='r1i1p1f2')
                            elif subset.search(member_id='r1i1p1f3').df.member_id.size==1:
                                subset = subset.search(member_id='r1i1p1f3')
                            else:
                                subset = subset.search(member_id='r1i1p2f1')
                            agg=True
                        try:
                            ds_dict = subset.to_dataset_dict(aggregate=agg,xarray_open_kwargs={"consolidated": True,'decode_times': True,'use_cftime':True}
                                                                    ,storage_options={"anon": True},preprocess=complete_preprocessing,progressbar=False
                                                        ,xarray_combine_by_coords_kwargs=xr_dict)
                        except Exception as error:
                            ds_dict = subset.to_dataset_dict(aggregate=agg,xarray_open_kwargs={"consolidated": True,'decode_times': True,'use_cftime':False}
                                                                ,storage_options={"anon": True},preprocess=complete_preprocessing,progressbar=False
                                                        ,xarray_combine_by_coords_kwargs=xr_dict)
                        dsets = list(map(postprocessing,ds_dict.values()))
                        dsets = list(map(self._remove_vars,dsets))
                        dsets = [xr.combine_by_coords([ds for ds in dsets if ds.experiment_id.values[0]==exp]
                            ,coords='minimal',data_vars='minimal',compat='override',combine_attrs='override') 
                            for exp in self.experiment_id]
                    except Exception as error:
                        if self.verbose==True:
                            print("An error occurred:", type(error).__name__, "–", error)
                            print('Warning: {} from {} did not load (grid={})'.format(vids['awgt'],sid,grid))
                        continue

                if sid in source_ids_esgf:
                    if sid in self.skip_sids:
                        continue
                    try:
                        dsets = []
                        subset = cat_esgf['awgt2'].search(source_id=sid)
                        if self.members=='first':
                            subset = cat_esgf['awgt2'].constrain(source_id=sid)
                            if np.array(list(subset.constrain(member_id='r1i1p1f1').facet_counts['member_id'].keys())).size>=1:
                                subset = subset.search(member_id='r1i1p1f1')
                            elif np.array(list(subset.constrain(member_id='r1i1p1f2').facet_counts['member_id'].keys())).size>=1:
                                subset = subset.search(member_id='r1i1p1f2')
                            elif np.array(list(subset.constrain(member_id='r1i1p1f3').facet_counts['member_id'].keys())).size>=1:
                                subset = subset.search(member_id='r1i1p1f3')
                            else:
                                subset = subset.search(member_id='r1i1p2f1')
                        if self.variable in ['sifb_d','sifb_d2','sit_d','rhoi','rhoi2']:
                            vars = dvr[self.variable].query['variable_id']
                        else:
                            vars = vids['awgt']
                        if any(var not in list(cat_esgf['awgt2'].constrain(source_id=sid).facet_counts['variable_id'].keys()) for var in vars):
                            if self.verbose==True:
                                print('Warning: {} not found in {}'.format(vids['awgt'],sid))
                            continue
                        if self.sic_mask!=None and 'siconc' not in list(cat_esgf['awgt2'].constrain(source_id=sid).facet_counts['variable_id'].keys()):
                            if self.verbose==True:
                                print('Warning: siconc not found in {}'.format(sid))
                            continue
                        for s in subset:
                            files = s.file_context().search()
                            dsets_esgf = [open_ds(file,self.chunks) for file in files]
                            if len(dsets_esgf) != 0:
                                dsets_esgf = list(filter(lambda x: x is not None, dsets_esgf))
                                dsets_esgf = list(filter(lambda x: x.time.size>1, dsets_esgf))
                                if len(dsets_esgf) != 0:
                                    if isinstance(dsets_esgf[0],xr.Dataset):
                                        try:
                                            dsets_esgf = xr.combine_by_coords(list(map(postprocessing,dsets_esgf))
                                                                              ,coords='minimal',data_vars='minimal',compat='override',combine_attrs='override')
                                        except Exception:
                                            dsets_esgf = xr.combine_nested(list(map(postprocessing,dsets_esgf))
                                                                              ,coords='minimal',data_vars='minimal',compat='override',combine_attrs='override',concat_dim='time')                                      
                                        dsets.append(dsets_esgf)
                        dsets = list(map(self._remove_vars,dsets))
                        try:
                            dsets = [xr.combine_by_coords([ds for ds in dsets if ds.experiment_id.values[0]==exp if var in list(ds.keys())]
                                        ,coords='minimal',data_vars='minimal',compat='override',combine_attrs='override')
                                        for exp in self.experiment_id for var in vars]
                        except Exception:
                            dsets = [xr.combine_nested([ds for ds in dsets if ds.experiment_id.values[0]==exp if var in list(ds.keys())]
                                        ,coords='minimal',data_vars='minimal',compat='override',combine_attrs='override',concat_dim='member_id')
                                        for exp in self.experiment_id for var in vars]
                        dsets = [xr.combine_by_coords([ds for ds in dsets if 'experiment_id' in ds if ds.experiment_id.values[0]==exp]
                                    ,coords='minimal',data_vars='minimal',compat='override',combine_attrs='override',join='inner').drop_duplicates('member_id')
                                    for exp in self.experiment_id]
                        if self.variable in ['sifb_d','sifb_d2','sithick_d','rhoi','rhoi2']:
                            if any(var not in dsets[0].data_vars for var in vars):
                                if self.verbose==True:
                                    print('Warning: {} not loaded from {}'.format(vids['awgt'],sid))
                                continue
                            dsets = list(map(dvr[self.variable].func,dsets))
                        if any(var not in dsets[0].data_vars for var in vids['awgt']):
                            if self.verbose==True:
                                print('Warning: {} not loaded from {}'.format(vids['awgt'],sid))
                            continue
                        if self.sic_mask!=None and 'siconc' not in dsets[0].data_vars:
                            if self.verbose==True:
                                print('Warning: siconc not loaded from {}'.format(sid))
                            continue
                    except Exception as error:
                        if self.verbose==True:
                            print("An error occurred:", type(error).__name__, "–", error)
                            print('Warning:{} from {} did not load (grid={})'.format(vids['awgt'],sid,grid))

                try:
                    if sid in unstr_sids:
                        new_grid = grid_CESM2
                        area = grid_CESM2.areacello
                    else:
                        area = self._get_area(sid,grid)
                        try:
                            area.compute()
                        except Exception:
                            area = calc_areacello(dsets[0])
                        if area is None or sid in ['KIOST-ESM','CAS-ESM2-0','BCC-CSM2-MR','BCC-ESM1']:
                            area = calc_areacello(dsets[0])
                        area = area.areacello
                except (IndexError,AttributeError,ValueError):
                    if self.verbose==True:
                        print('Warning: area from {} not found (grid={})'.format(sid,grid))
                    continue
                        
                def add_awgt(ds):
                    if sid=='TaiESM1' and self.variable in ['sit']:
                        ds['sithick']=ds['sithick']/ds['siconc']/(ds['siconc']/100)
                    if self.variable in ['sit','snt','sifb','sifb_d','sifb_d2','sit_d']:
                        ds[vids['awgt'][0]] = ds[vids['awgt'][0]].where(lambda x:np.abs(x)<10)
                    if sid in unstr_sids:
                        try:
                            ocean = self._get_ocean_mask(sid,grid)
                            ds,ocean = self._fix_grids(ds,ocean)
                            ds['mask']=(ocean.sftof/100)
                        except (IndexError,AttributeError,ValueError):
                            ds['mask'] = ds[vids['awgt'][0]].mean(['time']).isel(member_id=0).notnull().squeeze(
                            ).drop_vars(['experiment_id','time','member_id','dcpp_init_year'],errors="ignore")
                        ds = self._regrid(ds,sid,new_grid=new_grid)
                    if self.sector_mean is not None:
                        if self.sic_mask==None:
                            sic=None
                        else:
                            sic = ds['siconc']/100
                        ds_mean = self._spatial_average(ds=ds[vids['awgt'][0]],weight=area,sic=sic)
                        ds_mean = self._remove_vars(ds_mean)
                        datasets.append(ds_mean)
                    if self.sector_sum is not None:   
                        ds_sum = self._weighted_sum(ds=ds[vids['awgt'][0]],weight=area,vid=vids['awgt'][0])
                        ds_sum = self._remove_vars(ds_sum)
                        datasets.append(ds_sum) 
                [add_awgt(ds) for ds in dsets if len(ds.data_vars)!=0 and ('x' and 'y' in ds.coords or sid in unstr_sids)]
        if vids['aswgt'][0] is not None:
            df1 = pd.concat([cat['tgt'].df,cat['awgt'].df,cat['aswgt'].search(variable_id='siconc').df]).drop_duplicates(
                subset=['source_id','member_id','experiment_id'],keep='first').reset_index(drop=True)
            df2 = pd.concat([cat['tgt'].df,cat['awgt'].df,cat['aswgt'].search(variable_id=vids['aswgt'][0]).df]).drop_duplicates(
                subset=['source_id','member_id','experiment_id'],keep='first').reset_index(drop=True)
            df1 = df1[df1['variable_id']=='siconc']
            df2 = df2[df2['variable_id']==vids['aswgt'][0]]
            cat['aswgt'].esmcat._df = pd.concat([df1,df2]).reset_index(drop=True)

            source_ids_tgt = np.array(list(cat_esgf['tgt'].facet_counts['source_id'].keys()))
            source_ids_awgt = np.array(list(cat_esgf['awgt'].facet_counts['source_id'].keys()))
            source_ids_aswgt =np.array(list(cat_esgf['aswgt'].facet_counts['source_id'].keys()))
            source_ids_esgf = np.intersect1d(source_ids_aswgt,np.setxor1d(source_ids_aswgt,
                                              np.union1d(source_ids_awgt,source_ids_tgt)))
            if self.load_from_cloud == True:
                source_ids_cloud = cat['aswgt'].df['source_id'].unique()
                if self.verbose==True:
                    print('{} loaded from the cloud: {}'.format(vids['aswgt'],source_ids_cloud.tolist()))
                source_ids = np.union1d(source_ids_cloud,source_ids_esgf)
                source_ids_esgf = np.intersect1d(source_ids_esgf,
                   np.setxor1d(source_ids_cloud,source_ids_esgf))
                if self.verbose==True:
                    print('{} loaded via OpenDap: {}'.format(vids['aswgt'],source_ids_esgf.tolist()))
            if self.load_from_cloud == False:
                source_ids_cloud = []
                source_ids = source_ids_esgf
                if self.verbose==True:
                    print('{} loaded via OpenDap: {}'.format(vids['aswgt'],source_ids_esgf.tolist()))
            for sid in (pbar := tqdm(source_ids,leave=False)):
                pbar.set_description(f"{self.variable}: {sid}")
                #if sid in skip_sids:
                #    continue

                if sid in source_ids_cloud:
                    if sid in self.skip_sids:
                        continue
                    try:
                        subset = cat['aswgt'].search(source_id=sid)
                        if self.members=='first':
                            if subset.search(member_id='r1i1p1f1').df.member_id.size>=1:
                                subset = subset.search(member_id='r1i1p1f1')
                            elif subset.search(member_id='r1i1p1f2').df.member_id.size>=1:
                                subset = subset.search(member_id='r1i1p1f2')
                            elif subset.search(member_id='r1i1p1f3').df.member_id.size>=1:
                                subset = subset.search(member_id='r1i1p1f3')
                            else:
                                subset = subset.search(member_id='r1i1p2f1')
                            agg=True
                        ds_dict = subset.to_dataset_dict(aggregate=agg,xarray_open_kwargs={"consolidated": True,'decode_times': True,'use_cftime':True}
                                                                    ,storage_options={"anon": True},preprocess=complete_preprocessing,progressbar=False
                                                        ,xarray_combine_by_coords_kwargs=xr_dict)
                        dsets = list(map(postprocessing,ds_dict.values()))
                        dsets = list(map(self._remove_vars,dsets))
                        dsets = [xr.combine_by_coords([ds for ds in dsets if ds.experiment_id.values[0]==exp]
                            ,coords='minimal',data_vars='minimal',compat='override',combine_attrs='override') 
                            for exp in self.experiment_id]
                    except Exception as error:
                        if self.verbose==True:
                            print("An error occurred:", type(error).__name__, "–", error)                 
                            print('Warning: {} from {} did not load (grid={})'.format(vids['aswgt'],sid,grid))
                        continue

                if sid in source_ids_esgf:
                    if sid in self.skip_sids:
                        continue
                    try:
                        dsets = []
                        subset = cat_esgf['aswgt2'].search(source_id=sid)
                        if self.members=='first':
                            subset = cat_esgf['aswgt2'].constrain(source_id=sid)
                            if np.array(list(subset.constrain(member_id='r1i1p1f1').facet_counts['member_id'].keys())).size>=1:
                                subset = subset.search(member_id='r1i1p1f1')
                            elif np.array(list(subset.constrain(member_id='r1i1p1f2').facet_counts['member_id'].keys())).size>=1:
                                subset = subset.search(member_id='r1i1p1f2')
                            elif np.array(list(subset.constrain(member_id='r1i1p1f3').facet_counts['member_id'].keys())).size>=1:
                                subset = subset.search(member_id='r1i1p1f3')
                            else:
                                subset = subset.search(member_id='r1i1p2f1')
                        if 'siconc' not in list(cat_esgf['aswgt2'].constrain(source_id=sid).facet_counts['variable_id'].keys()):
                            if self.verbose==True:
                                print('Warning: siconc not found in {}'.format(sid))
                            continue
                        if 'sithick' not in list(cat_esgf['aswgt2'].constrain(source_id=sid).facet_counts['variable_id'].keys()):
                            if self.verbose==True:
                                print('Warning: sithick not found in {}'.format(sid))
                            continue
                        for s in subset:
                            files = s.file_context().search()
                            dsets_esgf = [open_ds(file,self.chunks) for file in files]
                            if len(dsets_esgf) != 0:
                                dsets_esgf = list(filter(lambda x: x is not None, dsets_esgf))
                                dsets_esgf = list(filter(lambda x: x.time.size>1, dsets_esgf))
                                if len(dsets_esgf) != 0:
                                    if isinstance(dsets_esgf[0],xr.Dataset):
                                        try:
                                            dsets_esgf = xr.combine_by_coords(list(map(postprocessing,dsets_esgf))
                                                                          ,coords='minimal',data_vars='minimal',compat='override',combine_attrs='override')
                                        except Exception:
                                            dsets_esgf = xr.combine_nested(list(map(postprocessing,dsets_esgf))
                                                                          ,coords='minimal',data_vars='minimal',compat='override',combine_attrs='override',concat_dim='time')                                           
                                        dsets.append(dsets_esgf)

                        dsets = list(map(self._remove_vars,dsets))
                        try:
                            dsets = [xr.combine_by_coords([ds for ds in dsets if ds.experiment_id.values[0]==exp if var in list(ds.keys())]
                                        ,coords='minimal',data_vars='minimal',compat='override',combine_attrs='override')
                                        for exp in self.experiment_id for var in ['siconc','sithick']]
                        except Exception:
                            dsets = [xr.combine_nested([ds for ds in dsets if ds.experiment_id.values[0]==exp if var in list(ds.keys())]
                                        ,coords='minimal',data_vars='minimal',compat='override',combine_attrs='override',concat_dim='member_id')
                                        for exp in self.experiment_id for var in ['siconc','sithick']]
                        dsets = [xr.combine_by_coords([ds for ds in dsets if 'experiment_id' in ds if ds.experiment_id.values[0]==exp]
                                    ,coords='minimal',data_vars='minimal',compat='override',combine_attrs='override').drop_duplicates('member_id')
                                    for exp in self.experiment_id]
                        if 'siconc' not in dsets[0].data_vars:
                            if self.verbose==True:
                                print('Warning: siconc not loaded from {}'.format(sid))
                            continue
                        if 'sithick' not in dsets[0].data_vars:
                            if self.verbose==True:
                                print('Warning: sithick not loaded from {}'.format(sid))
                            continue
                    except Exception as error:
                        if self.verbose==True:
                            print("An error occurred:", type(error).__name__, "–", error)
                            print('Warning:{} from {} did not load (grid={})'.format(vids['aswgt'],sid,grid))
                        continue

                try:
                    if sid in unstr_sids:
                        new_grid = grid_CESM2
                        area = grid_CESM2.areacello 
                    else:
                        area = self._get_area(sid,grid)
                        try:
                            area.compute()
                        except Exception:
                            area = calc_areacello(dsets[0])
                        if area is None or sid in ['KIOST-ESM','CAS-ESM2-0','BCC-CSM2-MR','BCC-ESM1']:
                            area = calc_areacello(dsets[0])
                        area = area.areacello
                except (IndexError,AttributeError,ValueError):
                    if self.verbose==True:
                        print('Warning: area from {} not found (grid={})'.format(sid,grid))
                    continue
                    
                def add_aswgt(ds):
                    if sid=='TaiESM1':
                        ds['sithick']=ds['sithick']/ds['siconc']/(ds['siconc']/100)
                    if sid in unstr_sids:
                        try:
                            ocean = self._get_ocean_mask(sid,grid)
                            ds,ocean = self._fix_grids(ds,ocean)
                            ds['mask']=(ocean.sftof/100)
                        except (IndexError,AttributeError,ValueError):
                            ds['mask'] = ds[vids['aswgt'][0]].mean(['time']).isel(member_id=0).notnull().squeeze(
                            ).drop_vars(['experiment_id','time','member_id','dcpp_init_year'],errors="ignore")
                        ds = self._regrid(ds,sid,new_grid=new_grid)
                    ds['sithick'] = ds['sithick'].where(lambda x:np.abs(x)<10)
                    sia_grid = self._weighted_sum(ds=ds['siconc'],weight=area,vid='siconc',calc=False)
                    ds_sum = self._weighted_sum(ds=ds[vids['aswgt'][0]],weight=sia_grid,vid=vids['aswgt'][0])
                    ds_sum = self._remove_vars(ds_sum)
                    datasets.append(ds_sum)
                [add_aswgt(ds) for ds in dsets if len(ds.data_vars)!=0 and 'x' and 'y' in ds.coords]
        try:
            dsets = list(map(self._convert_to_dataset,datasets))
            ds = xr.concat([xr.concat([ds for ds in dsets if ds.experiment_id.values[0]==exp],'member_id'
                            ,coords='minimal',data_vars='minimal',compat='override',combine_attrs='override') 
                       for exp in self.experiment_id],'experiment_id',combine_attrs='override')
            return ds
        except ValueError:
            pass

    def load_data(self):
        if self.source_id is None:
            if self.verbose==True:
                print('Warning: No source_id given')
            return 
        vids,tid=self._get_vids(),self.tid
        datasets = []
        for grid in (pbar := tqdm(self.grid_label)):
            pbar.set_description(f"Processing data for each grid")
            cat,cat_esgf = self._get_cat(vids=vids,tid=tid,grid=grid)
            if self.client==True:
                data = delayed(self._load_data)(vids=vids,cat=cat,cat_esgf=cat_esgf,tid=tid,grid=grid)
                data = data.compute()
            else:
                data = self._load_data(vids=vids,cat=cat,cat_esgf=cat_esgf,tid=tid,grid=grid)
            if data is None:
                continue
            if len(data.data_vars) != 0:
                datasets.append(data)
        if len(datasets) == 0:
            if self.verbose==True:
                print('Warning: No data found for grid label: {}'.format(grid))
            return
        else:
            return xr.concat(datasets,'member_id').drop_duplicates('member_id')
    
    def data_summary(self):
        vids,tid=self._get_vids()
        cat,cat_esgf = self._get_cat(vids=vids,tid=tid,grid=self.grid_label[0])
        return cat,cat_esgf