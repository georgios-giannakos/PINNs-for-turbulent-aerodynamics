"""Reconstructed C grid, indexed from lower wake through nose to upper wake."""

import numpy as np


def thickness(x):
    return 0.6 * (
        0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4
    )


def distance(x, y):
    # Minimize squared distance in sqrt(x) on the nearer half of the profile.
    y = np.abs(y)

    def cost(t):
        return (t * t - x) ** 2 + (thickness(t * t) - y) ** 2

    lo = np.zeros_like(x)
    hi = np.ones_like(x)
    for _ in range(53):
        a, b = (2 * lo + hi) / 3, (lo + 2 * hi) / 3
        left = cost(a) < cost(b)
        lo, hi = np.where(left, lo, a), np.where(left, b, hi)
    return np.sqrt(np.minimum(cost((lo + hi) / 2), np.minimum(cost(0.0), cost(1.0))))


def grid(nx=400, ny=100):
    xi = np.linspace(-1, 1, nx)
    eta = np.linspace(0, 1, ny)
    w = nx // 5
    s = np.abs(xi[:, None]) / xi[-w - 1]
    t = np.minimum(s, 1)
    wake = np.maximum(s - 1, 0) / (s.max() - 1)
    # Truncate the cosine spacing slightly so the TE and wake spacings match.
    chord = (np.sin(0.48 * np.pi * t) / np.sin(0.48 * np.pi)) ** 2
    x0 = chord + 19 * np.expm1(6.9 * wake) / np.expm1(6.9)
    y0 = np.where(t < 1, thickness(chord), 0.0)
    # Wall normals, tapered to vertical at the sharp TE to join the wake cut.
    a = np.sqrt(chord)
    nx0 = -0.6 * (
        0.2969 / 2
        + a * (-0.126 + chord * (-0.7032 + chord * (0.8529 - 0.4144 * chord)))
    )
    taper = np.minimum(1.0, (1.0 - chord) / 0.15)
    nx0 *= taper**2 * (3 - 2 * taper)
    length = np.hypot(nx0, a)
    nx0, ny0 = nx0 / length, a / length
    angle = np.minimum(t * (np.pi / 2 + 1 / 15), np.pi / 2)
    x1 = (
        -15 * np.cos(angle)
        + np.maximum(t * (15 * np.pi / 2 + 1) - 15 * np.pi / 2, 0)
        + 19 * wake
    )
    y1 = 15 * np.sin(angle)
    f = np.expm1(13 * eta) / np.expm1(13)
    # Transition from nearly orthogonal wall lines to the outer C contour.
    r = 15 * f
    blend = 16.5 * f / (r + 1.5)
    x = x0 + (1 - blend) * r * nx0 + blend * f * (x1 - x0)
    y = np.sign(xi[:, None]) * (y0 + (1 - blend) * r * ny0 + blend * f * (y1 - y0))

    def diff(a):
        return np.stack(np.gradient(a, xi, eta, axis=(0, 1), edge_order=2), -1)

    jac = np.stack([diff(x), diff(y)], -2)
    if not (np.linalg.det(jac) > 0).all():
        raise ValueError("Folded mesh")
    m = np.linalg.inv(jac)
    z = np.stack(np.meshgrid(xi, eta, indexing="ij"), -1)
    return z, m, diff(m), distance(x, y), np.stack([x, y], -1), w
