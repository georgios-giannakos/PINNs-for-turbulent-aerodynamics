# SPDX-License-Identifier: Apache-2.0
"""NumPy-only regression tests for the new domain and sampler."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from graded_sampling import (GradedMesh, GradedRegionGeometry, outer_bounds,
                             first_layer_estimate, fixed_parameters, progression)
from dynamic_sampling import CachedGeometry, constraint_seed, refresh_due


def reference_airfoil(n=501):
    # Independent NASA TMR polynomial; the production polygon still comes
    # from the unmodified Warp geometry, not from this reference.
    x = 0.5*(1-np.cos(np.linspace(0, np.pi, n)))
    y = 0.594689181*(0.298222773*np.sqrt(x)-0.127125232*x
                    -0.357907906*x**2+0.291984971*x**3-0.105174606*x**4)
    y[[0, -1]] = 0
    return np.concatenate([np.column_stack([x, y])[::-1],
                           np.column_stack([x, -y])[1:-1]])


def reference_sdf(points, polygon):
    """Independent point/segment distance and crossing-number inside test."""
    a, b = polygon, np.roll(polygon, -1, axis=0)
    e = b-a
    l2 = np.sum(e*e, axis=1)
    answer = []
    for start in range(0, len(points), 128):
        q = points[start:start+128, None, :]
        delta = q-a
        t = np.clip(np.sum(delta*e, axis=2)/l2, 0, 1)
        d = np.min(np.linalg.norm(delta-t[:, :, None]*e, axis=2), axis=1)
        crosses = ((a[:, 1] > q[:, :, 1]) != (b[:, 1] > q[:, :, 1])) & (
            q[:, :, 0] < a[:, 0] + (q[:, :, 1]-a[:, 1])*e[:, 0] /
            np.where(e[:, 1] != 0, e[:, 1], 1))
        d[np.count_nonzero(crosses, axis=1) % 2 == 1] *= -1
        answer.extend(d)
    return np.asarray(answer)


def polygon_moments(p):
    """Independent signed area, first x moment, and second x moment."""
    q = np.roll(p, -1, axis=0)
    c = p[:, 0]*q[:, 1]-q[:, 0]*p[:, 1]
    return np.array([c.sum()/2, ((p[:, 0]+q[:, 0])*c).sum()/6,
                     ((p[:, 0]**2+p[:, 0]*q[:, 0]+q[:, 0]**2)*c).sum()/12])


class GradedSamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.polygon = reference_airfoil()
        cls.mesh = GradedMesh(cls.polygon)

    def test_domain_coverage_and_no_inverted_cells(self):
        mesh = self.mesh
        self.assertEqual(outer_bounds(), (-20., 21., -20., 20.))
        self.assertAlmostEqual(mesh.near.area + mesh.far.area,
                               41*40 - polygon_moments(self.polygon)[0], places=9)
        # All four corners, including near corners, must actually be covered.
        for block, bounds in ((mesh.near, mesh.near_bounds), (mesh.far, mesh.outer_bounds)):
            for corner in ((bounds[0], bounds[2]), (bounds[1], bounds[2]),
                           (bounds[1], bounds[3]), (bounds[0], bounds[3])):
                self.assertLess(np.min(np.linalg.norm(block.grid[-1]-corner, axis=1)), 1e-10)
            for u, v in ((0, 0), (1, 0), (0, 1), (1, 1)):
                self.assertGreater(block.jacobian(u, v).min(), 0)

    def test_thinning_and_interface_with_unchanged_budgets(self):
        m = self.mesh
        for block in (m.near, m.far):
            areas = block.areas.reshape(block.layers, block.sectors)
            self.assertTrue(np.all(np.diff(areas, axis=0) > 0))
            widths = np.linalg.norm(np.diff(block.grid, axis=0), axis=2)
            np.testing.assert_allclose(widths[1:]/widths[:-1], 1.15, rtol=2e-8)
            # Density must decrease within a cell and across radial faces.
            j0 = block.jacobian(0.5, 0).reshape(block.layers, -1)
            j1 = block.jacobian(0.5, 1).reshape(block.layers, -1)
            self.assertTrue(np.all(j1 >= j0*(1-1e-10)))
            self.assertTrue(np.all(j0[1:] >= j1[:-1]*(1-1e-10)))
        self.assertLessEqual(m.interface_density_ratio, 1+1e-10)
        near_density = 7000/m.near.count/m.near.areas.reshape(m.near.layers, -1)[-1]
        far_density = 6000/m.far.count/m.far.areas.reshape(m.far.layers, -1)[0]
        self.assertTrue(np.all(far_density <= near_density))
        self.assertLessEqual(m.first_heights.max(), first_layer_estimate()['first_cell_height'])
        self.assertGreaterEqual(m.interface_growth.min(), 1)

    def test_points_are_in_correct_fluid_region(self):
        near, far = self.mesh.near.sample(7000, 1701)[0], self.mesh.far.sample(6000, 1702)[0]
        self.assertGreaterEqual(reference_sdf(near, self.polygon).min(), -1e-12)
        for xy, bounds in ((near, self.mesh.near_bounds), (far, self.mesh.outer_bounds)):
            self.assertTrue(np.all((xy[:, 0] >= bounds[0]) & (xy[:, 0] <= bounds[1]) &
                                   (xy[:, 1] >= bounds[2]) & (xy[:, 1] <= bounds[3])))
        self.assertTrue(np.all((far[:, 0] <= -.32) | (far[:, 0] >= 1.28) |
                               (far[:, 1] <= -.5) | (far[:, 1] >= .5)))
        self.assertTrue(np.any(far[:, 0] < -19))
        self.assertTrue(np.any(far[:, 0] > 20))
        self.assertTrue(np.any(far[:, 1] < -19))
        self.assertTrue(np.any(far[:, 1] > 19))

    def test_jacobian_quadrature_against_analytic_moments(self):
        # Integrate 1,x,x^2 using independent Gauss quadrature and polygon
        # moments. This catches missing Jacobians, corner gaps, and overlaps.
        nodes, weights = np.polynomial.legendre.leggauss(3)
        nodes, weights = (nodes+1)/2, weights/2
        for block, outer, inner in (
            (self.mesh.near, np.array([[-.32,-.5],[1.28,-.5],[1.28,.5],[-.32,.5]]), self.polygon),
            (self.mesh.far, np.array([[-20,-20],[21,-20],[21,20],[-20,20]]),
             np.array([[-.32,-.5],[1.28,-.5],[1.28,.5],[-.32,.5]]))):
            integral = np.zeros(3)
            for u, wu in zip(nodes, weights):
                for v, wv in zip(nodes, weights):
                    xy = block.a+u*block.b+v*block.d+u*v*block.e
                    j = block.jacobian(u, v)
                    integral += wu*wv*np.array([j.sum(), (j*xy[:,0]).sum(), (j*xy[:,0]**2).sum()])
            np.testing.assert_allclose(integral, polygon_moments(outer)-polygon_moments(inner),
                                       rtol=1e-10, atol=1e-10)

    def test_monte_carlo_weights_integrate_physical_area(self):
        # Stratified random sampler, not merely the deterministic mesh.
        for block, n in ((self.mesh.near, 7000), (self.mesh.far, 6000)):
            totals = [block.sample(n, seed)[1].sum() for seed in range(40)]
            np.testing.assert_allclose(np.mean(totals), block.area, rtol=.015)
            self.assertLess(np.std(totals)/block.area, .10)

    def test_wall_normals_and_surface_quadrature(self):
        xy, normals, weights = self.mesh.sample_boundary(512, 1701)
        self.assertEqual(len(xy), 512)
        np.testing.assert_allclose(reference_sdf(xy, self.polygon), 0, atol=2e-12)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-12)
        self.assertGreater(np.mean(reference_sdf(xy+1e-7*normals, self.polygon) < 0), .99)
        length = np.linalg.norm(np.roll(self.polygon,-1,axis=0)-self.polygon,axis=1).sum()
        averages = [self.mesh.sample_boundary(512, seed)[2].sum() for seed in range(20)]
        np.testing.assert_allclose(np.mean(averages), length, rtol=.005)
        self.assertTrue(np.all(weights > 0))

    def test_cache_refresh_and_seed_independence(self):
        params = dict(alpha=0., camber=0., thickness=.12)
        adapter = GradedRegionGeometry(self.mesh, 'far', None, params)
        cache = CachedGeometry(adapter, constraint_seed('far', 1701), explicit_seed=True)
        first = cache.sample_interior(6000)
        self.assertIs(cache.sample_interior(6000), first)
        for step in (0, 1, 999, 1001, 1999):
            self.assertFalse(refresh_due(step, 1000))
        for step in (1000, 2000, 3000):
            self.assertTrue(refresh_due(step, 1000))
        cache.reset(1)
        second = cache.sample_interior(6000)
        self.assertFalse(np.array_equal(first['x'], second['x']))
        cache.reset(1)
        np.testing.assert_array_equal(second['x'], cache.sample_interior(6000)['x'])
        other = CachedGeometry(adapter, constraint_seed('far_init', 1701), explicit_seed=True)
        self.assertFalse(np.array_equal(first['x'], other.sample_interior(6000)['x']))
        self.assertEqual(first['x'].shape, (6000, 1))
        self.assertTrue(all(v.dtype == np.float32 for v in first.values()))
        self.assertGreater(np.ptp(first['area']), 0)  # no constant-area overwrite

    def test_float32_geometry_and_supported_parameters(self):
        rounded = GradedMesh(self.polygon.astype(np.float32))
        xy = rounded.near.sample(7000, 1701)[0].astype(np.float32)
        self.assertGreater(reference_sdf(xy, rounded.polygon).min(), -5e-7)
        params = SimpleNamespace(param_ranges={'alpha': (0.,0.), 'camber': (0.,0.),
                                              'thickness': (.12,.12)})
        self.assertEqual(fixed_parameters(params)['thickness'], .12)
        params.param_ranges['alpha'] = (0., .1)
        with self.assertRaisesRegex(ValueError, 'fixed profile'):
            fixed_parameters(params)
        with self.assertRaises(ValueError):
            progression(4, 1.)
        with self.assertRaises(ValueError):
            GradedMesh(self.polygon[::-1])

    def test_config_batches_cadence_and_new_output_names(self):
        root = Path(__file__).parent
        for name in ('config.yaml', 'config_ns.yaml'):
            config = root/'conf'/name
            if not config.exists():
                continue  # actual user YAML not supplied in this patch package
            text = config.read_text()
            for line in ('  inlet: 640', '  outlet: 640', '  top_bot: 640',
                         '  airfoil: 512', '  interior_far_field: 6000',
                         '  interior_near_field: 7000', '  rec_inference_freq: 1000',
                         '  resample_interval_steps: 1000', '  farfield_chords: 20.0'):
                self.assertIn(line, text)
            # Run directory is intentionally user-controlled.
        # Confirm both entrypoints construct the seeded adapter with the
        # configured budgets and keep every constraint dynamically cached.
        for name in ('airfoil_ke_corrected.py', 'airfoil_ns.py'):
            tree = ast.parse((root/name).read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    if node.func.id in ('PointwiseInteriorConstraint', 'PointwiseBoundaryConstraint'):
                        args = {kw.arg: kw.value for kw in node.keywords}
                        self.assertIs(args['fixed_dataset'].value, False)
                        self.assertEqual(args['num_workers'].value, 0)
                        self.assertEqual(args['geometry'].func.id, 'cached')
                    if node.func.id == 'make_graded_regions':
                        self.assertTrue({'near_batch_size','far_batch_size'} <= {k.arg for k in node.keywords})


if __name__ == '__main__':
    unittest.main(verbosity=2)

