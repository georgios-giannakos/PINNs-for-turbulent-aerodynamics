# SPDX-License-Identifier: Apache-2.0
"""Periodic refresh with optional residual-guided replacement of PDE batches."""
import json
from pathlib import Path
import numpy as np
from physicsnemo.sym.solver import Solver
from dynamic_sampling import CachedGeometry, constraint_seed, refresh_due
from custom_airfoil_geometry import AirfoilInChannel
from adaptive_sampling import score_graph, select_rad
from cloud_io import write_cloud
from diagnostics import record_diagnostics
from gradient_diagnostics import record_gradient_norms
from full_field import FullFieldGeometry, FullFieldCache


class InferenceScheduledResamplingSolver(Solver):
    def __init__(self,cfg,domain,caches,interval):
        self.caches=caches
        self.interval=interval
        self.rad_enabled=bool(cfg.custom.get('rad_enabled',True))
        self.rad_start=int(cfg.custom.get('rad_start_step',30000 if 'interior_init' in domain.constraints else 10000))
        self.rad_pool=int(cfg.custom.get('rad_candidate_points',229000))
        self.rad_chunk=int(cfg.custom.get('rad_score_batch_size',512))
        self.rad_exponent=float(cfg.custom.get('rad_exponent',1.0))
        self.rad_floor=float(cfg.custom.get('rad_floor',1.0))
        self.pde_budget=int(cfg.custom.get('rad_pde_budget',14000))
        self.full_field='interior_full_field' in domain.constraints
        self.active={name:int(getattr(cfg.batch_size,name)) for name in ('interior_near_field','interior_far_field')}
        if self.full_field:
            self.active={'interior_full_field':sum(self.active.values())}
            if self.rad_enabled:
                raise ValueError('RAD is unsupported in full-field VW mode')
        self.total_budget=int(cfg.custom.get('rad_total_budget',0))
        self.total_points=sum(self.active.values())*(2 if 'interior_init' in domain.constraints else 1)+sum(int(getattr(cfg.batch_size,k)) for k in ('inlet','outlet','top_bot','airfoil'))
        if self.total_budget>0 and self.total_points>self.total_budget:
            raise ValueError(f'Total constraint point count {self.total_points} exceeds {self.total_budget}; reduce batch sizes')
        self.last_refresh=-1
        self.last_diagnostics=-1
        self.last_gradient=-1
        self.gradient_enabled=bool(cfg.custom.get('gradient_diagnostics_enabled',False))
        self.gradient_interval=int(cfg.custom.get('gradient_diagnostics_interval',1000))
        if self.gradient_enabled and (not bool(cfg.custom.get('diagnostics_enabled',False)) or self.gradient_interval<1 or self.gradient_interval%int(cfg.training.rec_inference_freq) or int(cfg.custom.gradient_batch_size)<1):
            raise ValueError('Gradient diagnostics require enabled fixed diagnostics, positive chunk and interval multiple of inference frequency')
        self.diagnostics_enabled=bool(cfg.custom.get('diagnostics_enabled',False))
        if self.diagnostics_enabled and 'np' not in cfg.save_filetypes:
            raise ValueError('Diagnostics require save_filetypes containing np')
        self.is_training_run=cfg.get('run_mode','train')=='train'
        if self.rad_start<0 or not 1<=self.rad_chunk<=self.pde_budget or not np.isfinite(self.rad_exponent) or self.rad_exponent<0 or not np.isfinite(self.rad_floor) or self.rad_floor<=0:
            raise ValueError('Invalid RAD settings')
        if self.rad_enabled and (sum(self.active.values())>self.pde_budget or self.rad_pool<sum(self.active.values())):
            raise ValueError('RAD pool must cover PDE batches; PDE batch budget exceeded')
        super().__init__(cfg,domain)
        if (self.rad_enabled or self.diagnostics_enabled) and self.manager.distributed:
            raise ValueError('RAD integration supports single-process training only')
        print(f'Constraint point counts: PDE={sum(self.active.values())}, all={self.total_points}; RAD chunk={self.rad_chunk}',flush=True)

    def _adapt(self,cache,step,n,pool):
        constraint=self.domain.constraints[cache.name]
        # Use exactly the live graph used for the corresponding PDE constraint.
        equations=['continuity','momentum_x','momentum_y']
        if 'interior_init' in self.domain.constraints:
            equations+=['k_equation','ep_equation']
        epoch=step//self.interval
        seeds=np.random.SeedSequence([cache.seed,epoch,9173]).generate_state(2)
        data=cache.source.sample_interior(pool,rand_seed=int(seeds[0])%2147483647)
        scores=score_graph(constraint.model,data,constraint.device,self.rad_chunk,equations)
        selected,stats=select_rad(data,scores,n,int(seeds[1]),self.rad_exponent,self.rad_floor)
        return selected,stats

    def record_inferencers(self,step):
        result=super().record_inferencers(step)
        step=int(step)
        if self.diagnostics_enabled and self.is_training_run and step!=self.last_diagnostics:
            record_diagnostics(self.network_dir,step)
            self.last_diagnostics=step
        if self.gradient_enabled and self.is_training_run and step%self.gradient_interval==0 and step!=self.last_gradient:
            record_gradient_norms(self.domain,self.caches,self.cfg,self.network_dir,step)
            self.last_gradient=step
        if not self.is_training_run or not refresh_due(step,self.interval) or step==self.last_refresh:
            return result
        epoch=step//self.interval
        adapt=self.rad_enabled and step>=self.rad_start
        updated={}
        stats={}
        if adapt:
            total=sum(self.active.values())
            near=self.rad_pool*self.active['interior_near_field']//total
            pools={'interior_near_field':near,'interior_far_field':self.rad_pool-near}
            # Prepare both regions before changing any active cache.
            for cache in self.caches:
                if cache.name in self.active:
                    updated[cache.name],stats[cache.name]=self._adapt(cache,step,self.active[cache.name],pools[cache.name])
        for cache in self.caches:
            cache.reset(epoch)
            if cache.name in updated:
                cache.cache[('sample_interior',self.active[cache.name])]=updated[cache.name]
        self.last_refresh=step
        mode='full-field-voronoi' if self.full_field else ('RAD-HT' if adapt else ('graded-voronoi' if self.cfg.custom.get('interior_quadrature','jacobian')=='voronoi' else 'graded'))
        log={'step':step,'epoch':epoch,'mode':mode,'regions':stats}
        path=Path(self.network_dir)/'sampling_history.jsonl'
        path.parent.mkdir(parents=True,exist_ok=True)
        if adapt:
            latest=path.parent/'rad_latest'
            latest.mkdir(exist_ok=True)
            for name,data in updated.items():
                eq=['continuity','momentum_x','momentum_y']
                if 'interior_init' in self.domain.constraints:
                    eq+=['k_equation','ep_equation']
                fields=dict(data)
                for key in eq:
                    fields['lambda_'+key]=np.ones_like(data['x'])
                write_cloud(latest/name,fields)
            (latest/'step.json').write_text(json.dumps(log,indent=2))
        with path.open('a') as f: f.write(json.dumps(log)+'\n')
        print(f'[step {step}] {mode} refresh; {stats}',flush=True)
        return result


def sampling_setup(cfg):
    interval=int(cfg.custom.resample_interval_steps)
    if interval<=0 or interval!=int(cfg.training.rec_inference_freq) or cfg.cuda_graphs:
        raise ValueError('Match inference and resample intervals; disable CUDA graphs.')
    mode=str(cfg.custom.get('interior_quadrature','jacobian'))
    if mode not in ('jacobian','voronoi'):
        raise ValueError('interior_quadrature must be jacobian or voronoi')
    if mode=='voronoi' and bool(cfg.custom.get('rad_enabled',True)):
        raise ValueError('Active-set Voronoi weighting and RAD-HT are distinct quadrature schemes; set rad_enabled=false or interior_quadrature=jacobian')
    print(f'Interior quadrature: {mode}',flush=True)
    caches=[]
    def cached(name,source,measure=None):
        if isinstance(source,FullFieldGeometry):
            if mode != 'voronoi' or bool(cfg.custom.get('rad_enabled',False)):
                raise ValueError('Full-field VW requires Voronoi mode and RAD disabled')
            c=FullFieldCache(source,name,cfg.custom.sampling_seed)
            caches.append(c)
            return c
        c=CachedGeometry(source,constraint_seed(name,cfg.custom.sampling_seed),measure,
                         explicit_seed=(isinstance(source,AirfoilInChannel) or getattr(source,'supports_rand_seed',False)),
                         interior_quadrature=mode)
        c.name=name
        caches.append(c)
        return c
    return caches,interval,cached
