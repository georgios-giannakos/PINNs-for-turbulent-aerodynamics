# SPDX-License-Identifier: Apache-2.0
"""One active interior point set, preserving the parent's two sampling strata."""
import numpy as np
from dynamic_sampling import CachedGeometry, constraint_seed
from voronoi_weighting import clipped_voronoi_areas


class FullFieldGeometry:
    def __init__(self, near, far, near_count, far_count):
        if near.mesh is not far.mesh or near.region != "near" or far.region != "far":
            raise ValueError("Expected the two regions of the same graded mesh")
        self.near, self.far = near, far
        self.near_count, self.far_count = int(near_count), int(far_count)
        self.mesh = near.mesh
        self.area = float(self.mesh.near.area + self.mesh.far.area)
        self.dims = near.dims
        if min(self.near_count, self.far_count) < 1:
            raise ValueError("Positive sampling counts required")

    def domain(self):
        from shapely.geometry import Polygon, box
        x0,x1,y0,y1 = self.mesh.outer_bounds
        domain = box(x0,y0,x1,y1).difference(Polygon(self.mesh.polygon))
        if not domain.is_valid or not np.isclose(domain.area,self.area,rtol=1e-9,atol=1e-12):
            raise RuntimeError("Invalid full-fluid clipping domain")
        return domain

    def combine(self, near, far):
        # SDF is not consumed by any loss/node in the parent and is only emitted
        # by the near sampler. No artificial SDF values are manufactured.
        keys = ("x","y","alpha","camber","thickness","area")
        data = {k:np.concatenate((near[k],far[k]),axis=0) for k in keys}
        jacobian = data["area"].copy()
        xy = np.column_stack((data["x"].reshape(-1),data["y"].reshape(-1)))
        weights = clipped_voronoi_areas(xy,self.domain())
        data["area"] = weights.astype(jacobian.dtype).reshape(-1,1)
        if np.any(data["area"]<=0) or not np.isclose(data["area"].sum(dtype=np.float64),self.area,rtol=1e-7):
            raise RuntimeError("Invalid full-field Voronoi quadrature")
        return data, jacobian


class FullFieldCache:
    """Use exactly the original near/far seeds, counts and epoch schedule.
    Only the combined batch is given to the framework; no interface loss split.
    """
    def __init__(self, source, name, base_seed):
        if name == "interior_full_field":
            names = ("interior_near_field","interior_far_field")
        elif name == "interior_init":
            names = ("interior_init","interior_init_far_field")
        else:
            raise ValueError(f"Unsupported full-field cache {name}")
        self.source, self.name = source, name
        self.dims = source.dims
        self.parts = tuple(CachedGeometry(g,constraint_seed(k,base_seed),explicit_seed=True,
                                         interior_quadrature="jacobian")
                           for g,k in zip((source.near,source.far),names))
        self.reset(0)

    def reset(self, epoch):
        self.epoch = int(epoch)
        self.cache = {}
        self.jacobian_area = None
        for part in self.parts:
            part.reset(epoch)

    def sample_interior(self,n_points,**kwargs):
        if int(n_points) != self.source.near_count+self.source.far_count:
            raise ValueError("Full-field batch size must equal original near + far sizes")
        key = ("sample_interior",int(n_points))
        if key not in self.cache:
            near = self.parts[0].sample_interior(self.source.near_count,**kwargs)
            far = self.parts[1].sample_interior(self.source.far_count,**kwargs)
            data,self.jacobian_area = self.source.combine(near,far)
            self.cache[key] = data
        return self.cache[key]
