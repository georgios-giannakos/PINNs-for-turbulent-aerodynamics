# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
import numpy as np
from full_field import FullFieldGeometry, FullFieldCache
from dynamic_sampling import CachedGeometry, constraint_seed


class FullFieldTests(unittest.TestCase):
    def test_exact_parent_samples_and_global_area(self):
        mesh=SimpleNamespace(outer_bounds=(0,4,0,2),near_bounds=(0,2,0,2),
            polygon=np.array([[.75,.75],[1.25,.75],[1.25,1.25],[.75,1.25]]),
            near=SimpleNamespace(area=3.75),far=SimpleNamespace(area=4.))
        class Geo:
            dims=["x","y"]
            def __init__(self,region): self.mesh,self.region=mesh,region
            def sample_interior(self,n,rand_seed,**kwargs):
                rng=np.random.default_rng(rand_seed)
                x=rng.uniform(.05,.6,n) if self.region=="near" else rng.uniform(2.1,3.95,n)
                y=rng.uniform(.05,1.95,n)
                d={k:np.asarray(v,np.float32).reshape(-1,1) for k,v in dict(x=x,y=y,
                    alpha=np.zeros(n),camber=np.zeros(n),thickness=np.full(n,.12),
                    area=np.full(n,getattr(mesh,self.region).area/n)).items()}
                if self.region=="near": d["sdf"]=np.ones((n,1),np.float32)
                return d
        near,far=Geo("near"),Geo("far")
        geometry=FullFieldGeometry(near,far,50,40)
        for name,oldnames in (("interior_full_field",("interior_near_field","interior_far_field")),
                              ("interior_init",("interior_init","interior_init_far_field"))):
            cache=FullFieldCache(geometry,name,1701)
            old=[CachedGeometry(g,constraint_seed(k,1701),explicit_seed=True)
                 for g,k in zip((near,far),oldnames)]
            for epoch in (0,1,16,100):
                cache.reset(epoch)
                for c in old: c.reset(epoch)
                actual=cache.sample_interior(90)
                a,b=old[0].sample_interior(50),old[1].sample_interior(40)
                for key in ("x","y","alpha","camber","thickness"):
                    np.testing.assert_array_equal(actual[key],np.concatenate((a[key],b[key])))
                self.assertIs(actual,cache.sample_interior(90))
                self.assertTrue(np.all(actual["area"]>0))
                self.assertAlmostEqual(actual["area"].sum(dtype=np.float64),7.75,places=6)
                self.assertNotIn("sdf",actual)
                # Across the former interface, cells can extend between strata.
                self.assertGreater(abs(float(actual["area"][:50].sum())-3.75),0.01)
                np.testing.assert_array_equal(cache.jacobian_area,np.concatenate((a["area"],b["area"])))
            with self.assertRaises(ValueError): cache.sample_interior(89)

if __name__=="__main__": unittest.main(verbosity=2)
