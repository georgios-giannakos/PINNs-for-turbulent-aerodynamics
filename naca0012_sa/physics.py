"""Cao et al. (2025), Eqs. 1–4, 8–12. State order is (p,u,v,nu_hat)."""

import torch

K2, CB1, CB2, SIGMA = 0.41**2, 0.1355, 0.622, 2 / 3
CW1 = CB1 / K2 + (1 + CB2) / SIGMA
WT = 0.1


def gradient(z, m, dm):
    # m[a,i] = d computational coordinate a / d physical coordinate i.
    # Reinstate derivatives of the FD metrics for a second AD pass (Eq. 12).
    metric = m + torch.einsum("naik,nk->nai", dm, z[:, :2] - z[:, :2].detach())

    def grad(q):
        g = torch.autograd.grad(q, z, torch.ones_like(q), create_graph=True)[0][:, :2]
        return torch.einsum("na,nai->ni", g, metric).unbind(1)

    return grad


def closure_terms(n, uy, vx, scale):
    # nu_hat is in molecular viscosity units, so chi=nu_hat.
    fv1 = n**3 / (n**3 + 7.1**3)
    nt = n * fv1
    s_hat = torch.sqrt((uy - vx) ** 2 + 1e-8) + (1 - n / (1 + nt)) * n / scale
    return nt, s_hat


def frozen_fw(q, D, d, re):
    _, u, v, n = q.unbind(1)
    uy, vx = D(u)[1], D(v)[0]
    with torch.no_grad():
        scale = K2 * re * d.square()
        _, s = closure_terms(n, uy, vx, scale)
        # Eq. 4 has only an upper bound on r. Avoid a 0/0 at s=0.
        r = torch.where(s == 0, 10.0, n / (s * scale)).clamp_max(10.0)
        # For |r| > 1e4, fw equals the positive asymptote at double precision.
        r = r.clamp_min(-1e4)
        g = r + 0.3 * (r**6 - r)
        return g * (65 / (g**6 + 64)) ** (1 / 6)


def rhs(q, D, d, re, fw, sa_form):
    """Unweighted steady RHS. Only fw is held at the previous pseudo time."""
    p, u, v, n = q.unbind(1)
    ux, uy = D(u)
    vx, vy = D(v)
    nx, ny = D(n)
    nt, s = closure_terms(n, uy, vx, re * K2 * d.square())

    def div(a, b):
        return D(a)[0] + D(b)[1]

    ft2 = 1.2 * torch.exp(-0.5 * n**2)
    production = CB1 * (1 - ft2) * s * n
    destruction = (CW1 * fw - CB1 * ft2 / K2) * (n / d) ** 2
    diffusion = (div((1 + n) * nx, (1 + n) * ny) + CB2 * (nx**2 + ny**2)) / SIGMA
    # Printed Eq. (3) places both terms inside the negative braces.
    sign = {"printed": -1, "standard": 1}[sa_form]
    sa = production - u * nx - v * ny + (sign * diffusion - destruction) / re
    shear = nt * (uy + vx)
    mx = div((1 + 2 * nt) * ux / re - u * u - p, (uy + shear) / re - u * v)
    my = div((vx + shear) / re - u * v, (1 + 2 * nt) * vy / re - v * v - p)
    return torch.stack((-(ux + vy), mx, my, sa), 1)
