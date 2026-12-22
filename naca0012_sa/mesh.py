"""Centered second-order mapped differences and hard boundary operators."""

import numpy as np
import torch

from grid import distances
from physics import RE, P, U, V, riemann, stresses, viscosity, vortex


def diff(a, axis=0):
    return torch.gradient(a, dim=(axis,), edge_order=2)[0]


def unit(z):
    return z / torch.linalg.vector_norm(z, dim=-1, keepdim=True)


def rotate(z):
    return torch.stack((-z[..., 1], z[..., 0]), -1)


class Mesh:
    def __init__(self, xy, device):
        def tensor(a):
            return torch.as_tensor(a, device=device, dtype=torch.float64)

        nj, ni, _ = xy.shape
        self.xy = tensor(xy)
        k = self.k = 3 * (ni - 1) // 14
        self.wall = slice(k, -k)
        self.d = self.fluid(tensor(distances(xy)))
        self.nodes = torch.stack(
            torch.meshgrid(
                tensor(np.linspace(-1, 1, ni)), tensor(np.linspace(0, 1, nj)), indexing="xy"
            ),
            dim=-1,
        )

        self.w = w = self.xy[0, self.wall]
        self.t = diff(w)
        self.norm = unit(rotate(self.t))
        # Quadratic wall stencil in local arc length, in units of the first
        # interval. Uniform index extrapolation reverses some L7 normals.
        steps = torch.linalg.vector_norm(torch.diff(self.xy[:3, self.wall], dim=0), dim=-1)
        b = steps[1] / steps[0]
        self.c1 = (1 + b) / b
        self.c2 = -1 / (b * (1 + b))
        eta = self.eta(self.xy)
        self.s = eta[0, self.wall]
        self.skew = (self.t * self.s).sum(-1) / (self.t**2).sum(-1)
        self.height = (self.norm * self.s).sum(-1)
        xi = self.xi(self.xy)
        self.xi_x, self.xi_y = xi.unbind(-1)  # x_xi, y_xi
        self.et_x, self.et_y = eta.unbind(-1)
        self.J = self.xi_x * self.et_y - self.xi_y * self.et_x
        if not (torch.all(self.J > 0) and torch.all(self.height > 0)):
            raise ValueError("Folded C-grid or inverted boundary metric")
        self.boundary_indices(nj, ni)

    def boundary_indices(self, nj, ni):
        # Trace from lower wake exit along bottom, around upstream arc, then
        # back along the upper downstream cut. Endpoints represent one node.
        j = torch.arange(nj, device=self.xy.device)
        i = torch.arange(1, ni - 1, device=self.xy.device)
        self.bj = torch.cat((j, torch.full_like(i, nj - 1), j.flip(0)))
        self.bi = torch.cat((torch.zeros_like(j), i, torch.full_like(j, ni - 1)))
        self.ij = self.bj.clamp(max=nj - 2)
        self.ii = self.bi.clamp(1, ni - 2)
        self.far = self.xy[self.bj, self.bi]
        # Clockwise traversal. Central chord gives a length-weighted corner normal.
        self.fn = unit(rotate(diff(self.far)))
        self.fn[0] = self.fn[-1] = unit(self.fn[0] + self.fn[-1])

    def fluid(self, f):
        # Include the wake seam once, excluding its two ends (TE and farfield).
        return torch.cat((f[1:-1, 1:-1].reshape(-1), f[0, 1 : self.k]))

    def xi(self, f):
        # One-sided tangents at the two distinct wall traces of the sharp TE.
        g = diff(f, 1)
        g[0, self.wall] = diff(f[0, self.wall])
        return g

    def eta(self, f):
        g = diff(f, 0)
        w = self.wall
        expand = (slice(None),) + (None,) * (f.ndim - 2)
        g[0, w] = self.c1[expand] * (f[1, w] - f[0, w]) + self.c2[expand] * (f[2, w] - f[0, w])
        across = 0.5 * (f[1] - f[1].flip(0))
        g[0, : self.k] = across[: self.k]
        g[0, -self.k :] = across[-self.k :]
        return g

    def grad(self, f):
        fi, fj = self.xi(f), self.eta(f)
        return (
            (self.et_y * fi - self.xi_y * fj) / self.J,
            (self.xi_x * fj - self.et_x * fi) / self.J,
        )

    def div(self, fx, fy):
        # Differentiate Cartesian conservative fluxes with the inverse Jacobian.
        return self.fluid(
            (
                self.et_y * self.xi(fx)
                - self.xi_y * self.eta(fx)
                + self.xi_x * self.eta(fy)
                - self.et_x * self.xi(fy)
            )
            / self.J
        )

    def adiabatic(self, T):
        # Solve D_eta T = (r_eta . r_xi / |r_xi|^2) D_xi T for T_1.
        # T_0 remains free. Two one-sided tangents give two TE constraints.
        w = self.wall
        out = T.clone()
        out[1, w] = T[0, w] + (self.skew * diff(T[0, w]) - self.c2 * (T[2, w] - T[0, w])) / self.c1
        return out

    def surface(self, q):
        w = self.wall
        rho, _u, _v, T, _ = q[0, w].unbind(-1)
        cp = 2 * P * (rho * T - 1)
        un, vn = (
            (self.c1[:, None] * q[1, w, 1:3] + self.c2[:, None] * q[2, w, 1:3])
            / self.height[:, None]
        ).unbind(-1)
        nx, ny = self.norm.unbind(-1)
        xx, xy, yy = stresses(viscosity(T) / RE, un * nx, un * ny, vn * nx, vn * ny)
        visc = 2 * torch.stack((xx * nx + xy * ny, xy * nx + yy * ny), -1)
        shear = visc - (visc * self.norm).sum(-1, keepdim=True) * self.norm
        dr = self.w[1:] - self.w[:-1]
        dp = -0.5 * (cp[1:] + cp[:-1])[:, None] * rotate(dr)
        dv = 0.5 * (visc[1:] + visc[:-1]) * torch.linalg.vector_norm(dr, dim=-1, keepdim=True)
        drag = self.w.new_tensor([U, V])
        force = dp + dv
        cl = force.sum(0) @ rotate(drag)
        cdp, cdv = dp.sum(0) @ drag, dv.sum(0) @ drag
        mid = 0.5 * (self.w[1:] + self.w[:-1]) - self.w.new_tensor([0.25, 0])
        cm = -(rotate(mid) * force).sum()  # positive nose-up
        return {"CL": cl, "CD": cdp + cdv, "CDp": cdp, "CDv": cdv, "Cm": cm}, cp, shear[:, 0]

    def project(self, raw):
        # Extend the wake matching correction smoothly into the network field.
        # Taper from unit strength at the TE to zero at the LE along the wall.
        xi, eta = self.nodes.unbind(-1)
        b = (xi[0].abs() / xi[0, self.k].abs()).clamp(max=1)
        taper = b * b * (3 - 2 * b)
        jump = 0.5 * (raw[0] - raw[0].flip(0))
        z = raw - ((1 - eta) * taper)[..., None] * jump
        # Write the same trace bit-for-bit on both sides, including the TE.
        z[0, -self.k - 1 :] = z[0, : self.k + 1].flip(0).clone()
        r, du, dv, t, log_a = z.unbind(-1)
        ramp = torch.zeros_like(xi[0])
        ramp[: self.k] = 1 - torch.arange(self.k, device=r.device, dtype=r.dtype) / self.k
        ramp[-self.k :] = ramp[: self.k].flip(0).clone()
        mask = eta + (1 - eta) * ramp
        rho = torch.exp(r / P)
        T = self.adiabatic(torch.exp(t / P))
        q = torch.stack((rho, mask * (U + du), mask * (V + dv), T, mask * 3 * log_a.exp()), -1)
        coeff, cp, cf = self.surface(q)
        exterior = vortex(self.far, coeff["CL"])
        bc = riemann(q[self.ij, self.ii], exterior, self.fn)
        out = q.clone()
        out[self.bj, self.bi] = bc
        if not torch.isfinite(out).all() or not (out[..., (0, 3)] > 0).all():
            raise FloatingPointError("Nonphysical density or temperature")
        if not (self.fluid(out[..., 4]) > 0).all():
            raise FloatingPointError("Nonpositive SA variable in the fluid")
        return out, coeff, cp, cf
