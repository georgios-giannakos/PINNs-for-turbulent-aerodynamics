"""Steady, compressible RANS and standard SA in freestream/chord units."""

import math

import torch

M, RE, GAMMA = 0.15, 6_000_000.0, 1.4
PR, PRT = 0.72, 0.9
ALPHA = math.radians(10.0)
U, V = math.cos(ALPHA), math.sin(ALPHA)
P = 1 / (GAMMA * M * M)
CP = 1 / ((GAMMA - 1) * M * M)
CB1, CB2, KAPPA, SIGMA = 0.1355, 0.622, 0.41, 2 / 3
CW1 = CB1 / KAPPA**2 + (1 + CB2) / SIGMA


def viscosity(T):
    """mu / mu_inf (temperatures scaled by 540 degrees Rankine)."""
    return T**1.5 * (540.0 + 198.6) / (540.0 * T + 198.6)


def closure(rho, T, a):
    # a = nu_tilde / nu_inf. Both dynamic viscosities are in mu_inf units.
    mu = viscosity(T)
    chi = rho * a / mu
    fv1 = chi**3 / (chi**3 + 7.1**3)
    return mu, rho * a * fv1, chi, fv1


def sources(a, chi, fv1, omega, d):
    """Production minus destruction for fluid points only, d>0, a>0."""
    fv2 = 1 - chi / (1 + chi * fv1)
    ft2 = 1.2 * torch.exp(-0.5 * chi**2)
    scale = RE * (KAPPA * d) ** 2
    s = omega + a * fv2 / scale
    # TMR note 1(a) for r. Below the cap threshold, including S<=0,
    # use r=10 directly. Never evaluate the singular quotient there.
    capped = 10 * s * scale <= a
    r = torch.where(capped, 10.0, a / torch.where(capped, 1.0, s * scale))
    g = r + 0.3 * (r**6 - r)
    fw = g * (65 / (g**6 + 64)) ** (1 / 6)
    return CB1 * (1 - ft2) * s * a - (CW1 * fw - CB1 * ft2 / KAPPA**2) * (a / d) ** 2 / RE


def vortex(xy, cl):
    """Thomas–Salas compressible far state, positive lift clockwise."""
    x, y = xy.unbind(-1)
    x = x - 0.25
    f = cl * math.sqrt(1 - M * M) / (4 * math.pi * (x * x + y * y - M * M * (y * U - x * V) ** 2))
    u, v = U + f * y, V - f * x
    T = 1 + (1 - u * u - v * v) / (2 * CP)
    rho = T ** (1 / (GAMMA - 1))
    return torch.stack((rho, u, v, T, torch.full_like(T, 3.0)), -1)


def riemann(interior, exterior, normal):
    """Outward normal. R+ from inside and R- from outside (subsonic)."""

    def acoustic(q):
        return (q[:, 1:3] * normal).sum(-1), torch.sqrt(q[:, 3]) / M

    ui, ci = acoustic(interior)
    ue, ce = acoustic(exterior)
    plus = ui + 2 * ci / (GAMMA - 1)
    minus = ue - 2 * ce / (GAMMA - 1)
    un = 0.5 * (plus + minus)
    c = 0.25 * (GAMMA - 1) * (plus - minus)
    pick = torch.where((un < 0)[:, None], exterior, interior)
    up, _ = acoustic(pick)
    uv = pick[:, 1:3] + (un - up)[:, None] * normal
    T = (M * c) ** 2
    rho = pick[:, 0] * (T / pick[:, 3]) ** (1 / (GAMMA - 1))
    if not torch.all(un.abs() < c):
        raise ValueError("Invalid subsonic characteristic state")
    return torch.stack((rho, *uv.unbind(-1), T, pick[:, 4]), -1)


def stresses(mu, ux, uy, vx, vy):
    div3 = (ux + vy) / 3
    return 2 * mu * (ux - div3), mu * (uy + vx), 2 * mu * (vy - div3)


def residuals(mesh, q):
    rho, u, v, T, a = q.unbind(-1)
    p = P * rho * T
    H = CP * T + 0.5 * (u * u + v * v)
    mu, mut, chi, fv1 = closure(rho, T, a)
    ux, uy = mesh.grad(u)
    vx, vy = mesh.grad(v)
    Tx, Ty = mesh.grad(T)
    ax, ay = mesh.grad(a)
    xx, xy, yy = stresses((mu + mut) / RE, ux, uy, vx, vy)
    k = CP / RE * (mu / PR + mut / PRT)
    ru, rv = rho * u, rho * v
    div = mesh.div
    mass = div(ru, rv)
    mx = div(ru * u + p - xx, rv * u - xy)
    my = div(ru * v - xy, rv * v + p - yy)
    energy = div(ru * H - u * xx - v * xy - k * Tx, rv * H - u * xy - v * yy - k * Ty)
    diffusivity = (mu / rho + a) / (RE * SIGMA)
    fluid = mesh.fluid
    src = sources(fluid(a), fluid(chi), fluid(fv1), fluid((vx - uy).abs()), mesh.d)
    sa = (
        fluid(u * ax + v * ay - CB2 / (RE * SIGMA) * (ax * ax + ay * ay))
        - div(diffusivity * ax, diffusivity * ay)
        - src
    )
    return torch.stack((mass, mx, my, energy, sa), -1)
