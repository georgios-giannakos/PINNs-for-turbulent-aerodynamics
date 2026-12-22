"""Run with NASA_GRID=/path/to/naca0012numerics-grids.zip python -m unittest -v."""

import os
import unittest

import numpy as np
import torch

from grid import load
from mesh import Mesh
from physics import CP, GAMMA, M, U, V, closure, residuals, sources, vortex
from train import evaluate, network


class Physics(unittest.TestCase):
    def test_sa_constants_and_zero_strain_limit(self):
        one = torch.ones(1, dtype=torch.float64)
        mu, mut, chi, fv1 = closure(one, one, 3 * one)
        self.assertEqual(mu.item(), 1.0)
        self.assertAlmostEqual(mut.item(), 0.210438, places=6)
        a = (3 * one).requires_grad_()
        src = sources(a, chi, fv1, 0 * one, one)
        self.assertTrue(torch.isfinite(torch.autograd.grad(src.sum(), a)[0]).all())
        self.assertLess(src.item(), 0.0)

    def test_vortex(self):
        xy = torch.tensor([[500.0, 0.0], [0.25, 500.0]], dtype=torch.float64)
        cl = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        rho, u, v, T, _ = vortex(xy, cl).unbind(-1)
        self.assertLess(v[0], V)
        self.assertGreater(u[1], U)
        torch.testing.assert_close(CP * T + 0.5 * (u * u + v * v), torch.full_like(T, CP + 0.5))
        torch.testing.assert_close(rho ** (GAMMA - 1), T)
        self.assertGreater(torch.autograd.grad(u[1], cl)[0], 0.0)


class FamilyII(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(7)
        level = int(os.environ.get("NASA_LEVEL", "7"))
        xy, _ = load(os.environ["NASA_GRID"], level)
        cls.m = Mesh(xy, "cpu")
        cls.model = network("cpu")
        with torch.no_grad():
            cls.q, cls.coeff, _, _ = cls.m.project(cls.model(cls.m.nodes))

    def test_count_gradients_and_distance(self):
        m = self.m
        nj, ni = m.xy.shape[:2]
        self.assertEqual(m.d.numel(), (nj - 2) * (ni - 2) + m.k - 1)
        self.assertTrue((m.d > 0).all())
        x, y = m.xy.unbind(-1)
        fx, fy = m.grad(2 * x - 3 * y)
        self.assertLess((fx - 2).abs().max(), 1e-6)
        self.assertLess((fy + 3).abs().max(), 1e-6)
        w = m.w.numpy()
        e = np.diff(w, axis=0)
        for j, i in [(1, 2 * m.k), (nj // 2, ni // 2), (0, 1)]:
            p = m.xy[j, i].numpy()
            t = ((p - w[:-1]) * e).sum(1) / (e * e).sum(1)
            dist = np.linalg.norm(p - w[:-1] - np.clip(t, 0, 1)[:, None] * e, axis=1).min()
            ix = (j - 1) * (ni - 2) + i - 1 if j else (nj - 2) * (ni - 2)
            self.assertAlmostEqual(m.d[ix].item(), dist, places=11)

    def test_wall_and_wake(self):
        m, q = self.m, self.q
        self.assertEqual(q[0, m.wall][:, [1, 2, 4]].abs().max(), 0.0)
        torch.testing.assert_close(q[0, : m.k + 1], q[0].flip(0)[: m.k + 1], atol=0, rtol=0)
        tx, ty = m.grad(q[..., 3])
        normal = (torch.stack((tx, ty), -1)[0, m.wall] * m.norm).sum(-1)
        self.assertLess(normal.abs().max(), 2e-8)

    def test_characteristics(self):
        m, q = self.m, self.q
        b, i = q[m.bj, m.bi], q[m.ij, m.ii]
        e = vortex(m.far, self.coeff["CL"])

        def un(z):
            return (z[:, 1:3] * m.fn).sum(-1)

        for sign, origin in ((1, i), (-1, e)):

            def invariant(z, sign=sign):
                return un(z) + sign * 2 * z[:, 3].sqrt() / (M * (GAMMA - 1))

            torch.testing.assert_close(invariant(b), invariant(origin), rtol=1e-13, atol=1e-13)
        pick = torch.where((un(b) < 0)[:, None], e, i)
        for z in (
            lambda a: a[:, 4],
            lambda a: a[:, 3] * a[:, 0] ** (1 - GAMMA),
            lambda a: a[:, 1:3] - un(a)[:, None] * m.fn,
        ):
            torch.testing.assert_close(z(b), z(pick), rtol=1e-13, atol=1e-13)

    def test_linear_pressure_gradient(self):
        from physics import P

        m = self.m
        x, y = m.xy.unbind(-1)
        rho = 1 + (0.01 * x - 0.02 * y) / P
        one = torch.ones_like(rho)
        q = torch.stack([rho, 0 * one, 0 * one, one, 3 * one], -1)
        R = residuals(m, q)
        target = R.new_tensor([0.0, 0.01, -0.02, 0.0]).expand_as(R[:, :4])
        torch.testing.assert_close(R[:, :4], target, atol=1e-7, rtol=0.0)

    def test_uniform_flow_and_pde_only_loss(self):
        m = self.m
        q = torch.tensor([1.0, U, V, 1.0, 3.0], dtype=torch.float64).expand_as(self.q)
        R = residuals(m, q)
        self.assertEqual(R.shape, (m.d.numel(), 5))
        self.assertLess(R[:, :4].abs().max(), 1e-7)
        self.assertTrue((R[:, 4] > 0).all())  # standard SA does have freestream sources
        mse, _, q, _, _ = evaluate(self.model, m, 1024)
        torch.testing.assert_close(mse, residuals(m, q).square().mean(0))
        mse.sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.model.parameters()))
        self.assertGreater(self.model[-1].weight.grad.norm(), 0.0)


if __name__ == "__main__":
    unittest.main()
