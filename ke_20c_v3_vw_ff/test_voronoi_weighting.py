# SPDX-License-Identifier: Apache-2.0
import unittest
import numpy as np
from types import SimpleNamespace
from shapely.geometry import box
from voronoi_weighting import clipped_voronoi_areas, apply_interior_quadrature
from dynamic_sampling import CachedGeometry


class VoronoiTests(unittest.TestCase):
    def test_irregular_spacing(self):
        xy = np.array([[.1,.5],[.3,.5],[.8,.5]])
        np.testing.assert_allclose(clipped_voronoi_areas(xy,box(0,0,1,1)),[.2,.35,.45],atol=1e-12)

    def test_hole_and_permutation(self):
        domain = box(0,0,2,2).difference(box(.75,.75,1.25,1.25))
        xy = np.array([[.2,.2],[1.8,.2],[.2,1.8],[1.8,1.8]])
        a = clipped_voronoi_areas(xy,domain)
        np.testing.assert_allclose(a,np.full(4,3.75/4),atol=1e-12)
        perm = [3,0,2,1]
        np.testing.assert_allclose(clipped_voronoi_areas(xy[perm],domain),a[perm],atol=1e-12)

    def test_coincident_sites_share(self):
        xy = np.array([[.25,.5],[.25,.5],[.75,.5]])
        np.testing.assert_allclose(clipped_voronoi_areas(xy,box(0,0,1,1)),[.25,.25,.5],atol=1e-12)

    def test_one_site_and_invalid(self):
        np.testing.assert_allclose(clipped_voronoi_areas([[.5,.5]],box(0,0,1,1)),[1.])
        with self.assertRaises(ValueError):
            clipped_voronoi_areas([[np.nan,.5]],box(0,0,1,1))

    def test_cache_and_original_area(self):
        class Geometry:
            region = 'far'
            mesh = SimpleNamespace(near_bounds=(.4,.6,.4,.6),outer_bounds=(0,1,0,1),far=SimpleNamespace(area=.96))
            def __init__(self): self.calls = 0
            def sample_interior(self,n,rand_seed):
                self.calls += 1
                x = np.array([.1,.3,.8],np.float32).reshape(-1,1)
                return {'x':x,'y':np.full_like(x,.2),'area':np.full_like(x,.32)}
        g=Geometry()
        original=g.sample_interior(3,1)
        result=apply_interior_quadrature(original,g,'voronoi')
        np.testing.assert_allclose(original['area'],.32)
        self.assertIs(apply_interior_quadrature(original,g,'jacobian'),original)
        self.assertAlmostEqual(float(result['area'].sum()),.96,places=6)
        c=CachedGeometry(g,1701,explicit_seed=True,interior_quadrature='voronoi')
        a=c.sample_interior(3)
        self.assertIs(a,c.sample_interior(3))
        self.assertEqual(g.calls,2)
        c.reset(1)
        self.assertIsNot(a,c.sample_interior(3))
        self.assertEqual(g.calls,3)
        np.testing.assert_allclose(a['area'],result['area'])


if __name__=='__main__': unittest.main(verbosity=2)
