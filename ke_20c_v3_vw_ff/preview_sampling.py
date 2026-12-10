#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pre-training sampling preview; NumPy + PyYAML only (optional native CPU geometry)."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from graded_sampling import make_graded_regions, outer_bounds
from dynamic_sampling import CachedGeometry, constraint_seed
from cloud_io import write_cloud
from diagnostics import diagnostic_sets
from normalization import reference_scales, region_measure
from full_field import FullFieldGeometry, FullFieldCache


class NumpyAirfoil:
    """Independent CPU transcription of the uploaded Warp polygon/SDF.

    Float64 arithmetic, unlike the Warp float32 kernels. Used only for preview.
    """
    def __init__(self, n, bounds):
        self.n, self.bounds = n, bounds
        self._poly = {}

    def polygon(self, alpha=0., camber=0., thickness=.12):
        key = (alpha, camber, thickness)
        if key not in self._poly:
            x = .5*(1-np.cos(np.linspace(0, np.pi, self.n)))
            t = .594689181*(thickness/.12)*(.298222773*np.sqrt(x)
                 -.127125232*x-.357907906*x**2+.291984971*x**3-.105174606*x**4)
            t[[0, -1]] = 0
            loc = .4
            yc = np.where(x < loc, camber*(2*loc*x-x*x)/loc**2,
                          camber*(1-2*loc+2*loc*x-x*x)/(1-loc)**2)
            slope = np.where(x < loc, 2*camber*(loc-x)/loc**2,
                             2*camber*(loc-x)/(1-loc)**2)
            theta = np.arctan(slope)
            upper = np.column_stack([x-t*np.sin(theta), yc+t*np.cos(theta)])
            lower = np.column_stack([x+t*np.sin(theta), yc-t*np.cos(theta)])
            v = np.concatenate([upper[::-1], lower[1:-1]])
            ca, sa = np.cos(alpha), np.sin(alpha)
            v = v @ np.array([[ca, sa], [-sa, ca]])
            q = np.roll(v, -1, axis=0)
            area = .5*np.sum(v[:,0]*q[:,1]-v[:,1]*q[:,0])
            self._poly[key] = (v, (area, np.linalg.norm(q-v, axis=1).sum()))
        return self._poly[key]

    def fluid_sdf(self, points, **params):
        a, _ = self.polygon(**params)
        b = np.roll(a, -1, axis=0)
        e = b-a
        l2 = np.sum(e*e, axis=1)
        res = []
        for start in range(0, len(points), 128):
            p = np.asarray(points[start:start+128], dtype=float)
            delta = p[:,None,:]-a
            t = np.clip(np.sum(delta*e, axis=2)/l2, 0, 1)
            r = delta-t[:,:,None]*e
            d2 = np.sum(r*r, axis=2)
            idx = np.argmin(d2, axis=1)
            rr = r[np.arange(len(p)), idx]
            d = np.sqrt(d2[np.arange(len(p)), idx])
            py, px = p[:,1:2], p[:,0:1]
            hits = ((a[:,1]>py)!=(b[:,1]>py)) & (px < a[:,0]+(py-a[:,1])*e[:,0]/np.where(e[:,1]!=0,e[:,1],1))
            sign = np.where(hits.sum(axis=1)%2, -1., 1.)
            g = np.column_stack([e[idx,1], -e[idx,0]])/np.sqrt(l2[idx])[:,None]
            np.divide(sign[:,None]*rr, d[:,None], out=g, where=d[:,None]>1e-12)
            sd = sign*d
            bottom, top = p[:,1]-self.bounds[2], self.bounds[3]-p[:,1]
            bm = (bottom < sd)&(bottom <= top)
            tm = (top < sd)&~bm
            sd[bm], g[bm] = bottom[bm], (0.,1.)
            sd[tm], g[tm] = top[tm], (0.,-1.)
            res.append(np.column_stack([sd,g]))
        return np.concatenate(res)


class OuterBoundary:
    """Uniform straight-edge preview of native Line/Channel2D; not exact RNG."""
    dims = ['x','y']
    def __init__(self, bounds, name, params):
        self.bounds, self.name, self.params = bounds, name, params
    def sample_boundary(self, n, **kwargs):
        x0,x1,y0,y1 = self.bounds
        r = np.random.random(n)
        if self.name in ('inlet','outlet'):
            x = np.full(n,x0 if self.name=='inlet' else x1)
            y = y0+(y1-y0)*r
            nx,ny = np.ones(n),np.zeros(n)  # original Line normal=1
        else:
            x = x0+(x1-x0)*r
            top = np.random.random(n) >= .5
            y = np.where(top,y1,y0)
            nx,ny = np.zeros(n),np.where(top,1.,-1.)
        return {k:np.asarray(v,dtype=np.float32).reshape(-1,1) for k,v in
                dict(x=x,y=y,normal_x=nx,normal_y=ny,**{k:np.full(n,v) for k,v in self.params.items()}).items()}


def write_multiblock(path, groups):
    root=ET.Element('VTKFile',type='vtkMultiBlockDataSet',version='1.0',byte_order='LittleEndian')
    mb=ET.SubElement(root,'vtkMultiBlockDataSet')
    for i,(group,names) in enumerate(groups.items()):
        block=ET.SubElement(mb,'Block',index=str(i),name=group)
        for j,name in enumerate(names):
            ET.SubElement(block,'DataSet',index=str(j),name=name,file=f'{group}/{name}.vtp')
    ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=['ke','ns'],default='ke')
    p.add_argument('--config',type=Path,help='Default: conf/config.yaml or conf/config_ns.yaml')
    p.add_argument('--out',type=Path,default=Path('preview_sampling'))
    p.add_argument('--epoch',type=int,default=0)
    p.add_argument('--native',action='store_true',help='Use original Warp CPU geometry and PhysicsNeMo outer-boundary samplers; requires those packages.')
    a=p.parse_args()
    if a.epoch<0: p.error('epoch must be nonnegative')
    cfgpath=a.config or Path('conf')/('config.yaml' if a.model=='ke' else 'config_ns.yaml')
    if not cfgpath.is_file(): p.error(f'Configuration not found: {cfgpath}; use --config PATH')
    if a.out.exists(): p.error(f'Output already exists: {a.out}; choose --out NEW_FOLDER')
    cfg=yaml.safe_load(cfgpath.read_text(encoding='utf-8'))
    try:
        c,b=cfg['custom'],cfg['batch_size']
        params={}
        for key in ('alpha','camber','thickness'):
            low,high=float(c[key+'_min']),float(c[key+'_max'])
            if low!=high: raise ValueError(f'{key}_min and {key}_max must be equal for this graded sampler')
            params[key]=low
        re=float(c['reynolds_number']); seed=int(c['sampling_seed']); n=int(c['airfoil_resolution'])
        ext=outer_bounds(float(c['farfield_chords']))
        yplus=float(c['sampling_target_y_plus']); ratio=float(c['sampling_growth_ratio'])
        counts={key:int(b[key]) for key in ('inlet','outlet','top_bot','airfoil','interior_near_field','interior_far_field')}
        if min(counts.values())<1 or n<3: raise ValueError('Invalid batch sizes or resolution')
    except (KeyError,TypeError,ValueError) as err:
        p.error(f'Cannot read literal sampling settings from {cfgpath}: {err}. Hydra interpolations/overrides must be resolved in the supplied YAML.')
    mode=str(c.get('interior_quadrature','jacobian'))
    if mode not in ('jacobian','voronoi'): p.error('Unknown interior_quadrature')
    if mode=='voronoi' and c.get('rad_enabled',False): p.error('Voronoi mode requires rad_enabled=false')
    near=(-.32,1.28,-.5,.5)
    x0,x1,y0,y1=ext
    param=SimpleNamespace(param_ranges={k:(v,v) for k,v in params.items()})
    if a.native:
        from custom_airfoil_geometry import AirfoilInChannel
        from physicsnemo.sym.geometry import Parameterization, Parameter
        from physicsnemo.sym.geometry.primitives_2d import Channel2D, Line
        param=Parameterization({Parameter(k):(v,v) for k,v in params.items()})
        source=AirfoilInChannel(x_min=near[0],x_max=near[1],y_min=near[2],y_max=near[3],params=param,airfoil_resolution=n,device='cpu')
        # Same coordinate arithmetic as the training entrypoint.
        length=x1-x0; height=y1-y0; f=-x0/length
        left=-length*f; right=length*(1-f)
        boundary={'inlet':Line((left,-height/2),(left,height/2),normal=1),
                  'outlet':Line((right,-height/2),(right,height/2),normal=1),
                  'top_bot':Channel2D((left,-height/2),(right,height/2))}
    else:
        source=NumpyAirfoil(n,near)
        boundary={k:OuterBoundary(ext,k,params) for k in ('inlet','outlet','top_bot')}
    gn,gf=make_graded_regions(source,param,near,ext,reynolds=re,target_y_plus=yplus,growth_ratio=ratio,
                              near_batch_size=counts['interior_near_field'],far_batch_size=counts['interior_far_field'])
    u=1.; k=1.5*(u*.001)**2; ep=.09*k*k/(10./re)
    bc={'inlet':{'u':u,'v':0},'outlet':{'p':0},'top_bot':{'u':u,'v':0},'airfoil':{'u':0,'v':0}}
    eq=['continuity','momentum_x','momentum_y']
    if a.model=='ke':
        for name in ('inlet','top_bot'): bc[name].update(k_bc_rel=0,ep_bc_rel=0)
        bc['airfoil']['k_wall_scaled']=0
        eq+=['k_equation','ep_equation']
    specs=[]
    for name in ('inlet','outlet','top_bot'):
        specs.append((name,boundary[name],True,counts[name],bc[name],2*(x1-x0) if name=='top_bot' else y1-y0,False))
    specs.append(('airfoil',gn,True,counts['airfoil'],bc['airfoil'],None,False))
    if a.model=='ke':
        init={k:0 for k in ('u_init','v_init','p_init','k_init','ep_init')}
        specs.extend([('interior_init',gn,False,counts['interior_near_field'],init,None,False),
                      ('interior_init_far_field',gf,False,counts['interior_far_field'],init,None,False)])
    if a.model=='ke':
        if mode!='voronoi' or not c.get('normalize_interior_by_area',True):
            p.error('FF requires Voronoi and full area normalization')
        full=FullFieldGeometry(gn,gf,counts['interior_near_field'],counts['interior_far_field'])
        total=full.near_count+full.far_count
        specs=[spec for spec in specs if spec[2]]
        specs.extend([('interior_init',full,False,total,init,None,False),
                      ('interior_full_field',full,False,total,dict.fromkeys(eq,0),None,False)])
    else:
        specs.extend([('interior_far_field',gf,False,counts['interior_far_field'],dict.fromkeys(eq,0),None,False),
                      ('interior_near_field',gn,False,counts['interior_near_field'],dict.fromkeys(eq,0),None,False)])
    a.out.mkdir(parents=True)
    groups={'constraints':{},'inferencers':{}}
    for group in groups: (a.out/group).mkdir()
    for name,geo,wall,count,target,measure,weighted in specs:
        cache=(FullFieldCache(geo,name,seed) if isinstance(geo,FullFieldGeometry) else
               CachedGeometry(geo,constraint_seed(name,seed),measure,explicit_seed=geo in (gn,gf)))
        cache.reset(a.epoch)
        method=cache.sample_boundary if wall else cache.sample_interior
        kwargs={'parameterization':param}
        # Native PointwiseInteriorConstraint default requests SDF derivatives=False;
        # GradedRegionGeometry always emits near SDF and its derivatives.
        if not wall: kwargs['compute_sdf_derivatives']=False
        data=dict(method(count,**kwargs))
        if isinstance(geo,FullFieldGeometry):
            data['jacobian_area']=cache.jacobian_area.copy()
        for key,val in target.items():
            data['true_'+key]=np.full((count,1),val,dtype=np.float32)
            data['lambda_'+key]=np.ones((count,1),np.float32)
        if a.model=='ke' and name in ('inlet','top_bot','airfoil'):
            data['target_k_physical']=np.full((count,1),0 if name=='airfoil' else k,np.float32)
            if name!='airfoil': data['target_ep_physical']=np.full((count,1),ep,np.float32)
        if a.model=='ke' and not wall:
            divisor=geo.area if isinstance(geo,FullFieldGeometry) else region_measure(geo,bool(c.get('normalize_interior_by_area',True)))
            data['objective_area']=data['area']/divisor
        write_cloud(a.out/'constraints'/name,data)
        groups['constraints'][name]=count
        print(f'{name}: {count:,} points',flush=True)
    if a.model=='ke':
        a_near=gn.sample_interior(20000,rand_seed=0,parameterization=param)
        a_far=gf.sample_interior(20000,rand_seed=10000,parameterization=param)
        data={key:np.concatenate((a_near[key],a_far[key]),axis=0) for key in ('x','y','area','alpha','camber','thickness')}
        write_cloud(a.out/'inferencers'/'full_field_1',data)
        groups['inferencers']['full_field_1']=40000
        inf_specs=[('boundary_1',gn,True,512,0)]
    else:
        inf_specs=[('near_field_1',gn,False,20000,0),('boundary_1',gn,True,512,0),('far_field_1',gf,False,20000,10000)]
    for name,geo,wall,count,s in inf_specs:
        method=geo.sample_boundary if wall else geo.sample_interior
        raw=method(count,rand_seed=s,parameterization=param)
        keys=['x','y','area','alpha','camber','thickness']+(['normal_x','normal_y'] if wall else [])
        data={key:raw[key] for key in keys}
        write_cloud(a.out/'inferencers'/name,data)
        groups['inferencers'][name]=count
        print(f'{name}: {count:,} points',flush=True)
    if a.model=='ke' and c.get('diagnostics_enabled',True):
        for name,data in diagnostic_sets(gn,gf,param,ext,near[0],int(c['diagnostics_seed']),
                int(c['diagnostics_points_per_region']),int(c['diagnostics_boundary_points'])).items():
            write_cloud(a.out/'inferencers'/name,data)
            groups['inferencers'][name]=len(data['x'])
    for group in groups: write_multiblock(a.out/(group+'.vtm'),{group:groups[group]})
    write_multiblock(a.out/'all_sampling.vtm',groups)
    info={'model':a.model,'config':str(cfgpath.resolve()),'epoch':a.epoch,'sampling_seed':seed,'native_geometry':a.native,
          'note':'Geometric (non-RAD) preview, even for epoch > 0. RAD requires trained weights and PDE residuals. All pointwise lambdas are 1. NumPy mode approximates native outer boundary RNG and Warp precision.',
          'mesh':gn.mesh.summary(),'parameters':params,'point_counts':groups}
    if a.model=='ke':
        info['interior_quadrature']=mode
        info['diagnostic_quadrature']='jacobian (unchanged independent comparison)'
        info['pde_reference_scales']=dict(zip(('k_ref','ep_ref'),reference_scales(k,ep,c['pde_reference_mode'],c['pde_k_ref_factor'],c['pde_ep_ref_factor'])))
        info['interior_loss_divisors']={'full':full.area}
        info['sampling_strata']={'near':full.near_count,'far':full.far_count}
    (a.out/'manifest.json').write_text(json.dumps(info,indent=2)+'\n')
    (a.out/'preview_config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    print(f'Open {a.out.resolve()/"all_sampling.vtm"} in ParaView.')

if __name__=='__main__': main()
