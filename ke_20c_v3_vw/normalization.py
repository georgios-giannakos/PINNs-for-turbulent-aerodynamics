# SPDX-License-Identifier: Apache-2.0
"""Fixed, non-learned reference scales for v3."""
import math


def reference_scales(k_inlet, ep_inlet, mode="freestream", k_factor=1., ep_factor=1.):
    if mode == "freestream":
        k, ep = float(k_inlet), float(ep_inlet)
    elif mode == "v2":
        k, ep = 1e-3, 1e-2
    else:
        raise ValueError("pde_reference_mode must be freestream or v2")
    k, ep = k*float(k_factor), ep*float(ep_factor)
    if not all(math.isfinite(x) and x > 0 for x in (k, ep)):
        raise ValueError("PDE reference scales must be positive and finite")
    return k, ep


def region_measure(geometry, enabled=True):
    """Use deterministic geometry area, never a realized sample-weight sum."""
    area = float(getattr(geometry.mesh, geometry.region).area)
    if not math.isfinite(area) or area <= 0:
        raise ValueError("Invalid physical region measure")
    return area if enabled else 1.0
