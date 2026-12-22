import unittest
import torch
import numpy as np
from mesh import grid
from physics import gradient, rhs, frozen_fw
from solver import Model, Subproblem
from types import SimpleNamespace


class Checks(unittest.TestCase):
    def test_grid(self):
        z, m, h, d, xy, w = grid()
        self.assertEqual(z.shape, (400, 100, 2))
        np.testing.assert_allclose(xy[:w, 0], xy[-w:, 0][::-1], atol=1e-12)
        self.assertTrue(np.isfinite(h).all())
        self.assertGreater(d[:, 1:].min(), 0)
        self.assertLess(d[w:-w, 1].max(), 5e-6)

    def test_metric_derivative(self):
        # x=exp(xi), y=eta. Omitting Eq.12 would return 4 instead of 2.
        z = torch.tensor([[0.3, 0.7]], dtype=torch.double, requires_grad=True)
        x = z[:, 0].exp()
        m = torch.eye(2, dtype=z.dtype)[None]
        m[:, 0, 0] = 1 / x.detach()
        h = z.new_zeros(1, 2, 2, 2)
        h[:, 0, 0, 0] = -m[:, 0, 0]
        D = gradient(z, m, h)
        torch.testing.assert_close(D(D(x * x)[0])[0], x.new_tensor([2.0]))

    def test_uniform(self):
        z = torch.randn(8, 2, dtype=torch.double, requires_grad=True)
        D = gradient(
            z, torch.eye(2, dtype=z.dtype).expand(8, 2, 2), z.new_zeros(8, 2, 2, 2)
        )
        zero = z[:, 0] ** 3 * 0
        q = torch.stack([zero, zero + 1, zero, zero], 1)
        fw = frozen_fw(q, D, zero + 1, 1e5)
        self.assertFalse(fw.requires_grad)
        torch.testing.assert_close(
            rhs(q, D, zero + 1, 1e5, fw, "printed"), torch.zeros_like(q)
        )

    def test_diffusion_and_conservative_momentum(self):
        z = torch.tensor([[0.0, 0.0]], dtype=torch.double, requires_grad=True)
        x, y = z.unbind(1)
        D = gradient(z, torch.eye(2, dtype=z.dtype)[None], z.new_zeros(1, 2, 2, 2))
        # n=0 at origin with Laplacian 4. nt and its gradient vanish.
        # u=1+x^2, v=2y, p=3x+y. div(u*U)=2 at origin.
        q = torch.stack([3 * x + y + x**3, 1 + x**2, 2 * y + y**3, x**2 + y**2], 1)
        for form, expected in [("printed", -0.06), ("standard", 0.06)]:
            f = rhs(q, D, x + 1, 100, x.detach(), form)
            torch.testing.assert_close(f, q.new_tensor([[-2.0, -4.98, -1.0, expected]]))

    def test_swirl_and_sa_terms(self):
        z = torch.tensor([[0.0, 0.0]], dtype=torch.double, requires_grad=True)
        x, y = z.unbind(1)
        D = gradient(z, torch.eye(2, dtype=z.dtype)[None], z.new_zeros(1, 2, 2, 2))
        q = torch.stack([x**3, y + x**3, -x + y**3, 3 + x + y**3], 1)
        fw = frozen_fw(q, D, 1 + x, 100.0)
        self.assertFalse(fw.requires_grad)
        fv1 = 27 / (27 + 7.1**3)
        s = (4 + 1e-8) ** 0.5 + 3 * (1 - 3 / (1 + 3 * fv1)) / (100 * 0.41**2)
        r = 3 / (s * 0.41**2 * 100)
        g = 0.7 * r + 0.3 * r**6
        expected = g * (65 / (g**6 + 64)) ** (1 / 6)
        self.assertAlmostEqual(fw.item(), expected)
        ft = 1.2 * np.exp(-4.5)
        dest = ((0.1355 / 0.41**2 + 1.622 * 1.5) * expected - 0.1355 * ft / 0.41**2) * 9
        target = 0.1355 * (1 - ft) * s * 3 - (dest + 1.622 * 1.5) / 100
        self.assertAlmostEqual(
            rhs(q, D, 1 + x, 100.0, fw, "printed")[0, 3].item(), target
        )

    def test_frozen_chunked_subproblem(self):
        torch.manual_seed(7)
        model = Model(True).double()
        *fields, w = grid()
        data = tuple(map(torch.as_tensor, fields)) + (w,)

        def compute(chunk):
            torch.manual_seed(42)
            args = SimpleNamespace(
                parametric=True, sa_form="printed", re=1e5, points=31, chunk=chunk
            )
            sub = Subproblem(model, data, args)
            torch.testing.assert_close(sub.bc[-w:, 2], sub.bc[-2 * w : -w, 2])
            model.zero_grad()
            loss, rms = sub.objective(True)
            grad = torch.cat([p.grad.flatten() for p in model.parameters()])
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.norm().item(), 0.0)
            return loss, rms, grad, sub

        loss, rms, grad, sub = compute(31)
        a, b, c, _ = compute(7)
        for x, y in [(a, loss), (b, rms), (c, grad)]:
            torch.testing.assert_close(x, y, rtol=1e-9, atol=1e-7)
        old, fw = sub.chunks[0][-2:]
        snapshots = old.clone(), fw.clone()
        with torch.no_grad():
            model.net[-1].bias[3].add_(0.1)
        self.assertNotEqual(loss.item(), sub.objective()[0].item())
        torch.testing.assert_close((old, fw), snapshots)
        self.assertFalse(old.requires_grad or fw.requires_grad)

    def test_force_signs(self):
        from evaluate import loads

        # Flat plate: constant Cf, lower pressure coefficient exceeds upper by 1.
        plate = np.array(
            [
                [1.0, 0.0, 1.0, 0.01],
                [0.0, 0.0, 1.0, 0.01],
                [0.0, 0.0, 0.0, 0.01],
                [1.0, 0.0, 0.0, 0.01],
            ]
        )
        self.assertAlmostEqual(loads(plate, 0)["CL"], 1.0)
        self.assertAlmostEqual(loads(plate, 0)["CD"], 0.02)
        self.assertAlmostEqual(loads(plate, 90)["CD"], 1.0)
