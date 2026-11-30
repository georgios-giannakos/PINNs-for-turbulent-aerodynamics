# SPDX-License-Identifier: Apache-2.0
"""Positive turbulence outputs with reference scales independent of inlet."""
import math
import torch.nn as nn
import torch.nn.functional as F


def inverse_softplus(value):
    """Stable inverse for a strictly positive finite scalar."""
    if not math.isfinite(value) or value <= 0:
        raise ValueError("inverse_softplus requires a positive finite value")
    return value + math.log(-math.expm1(-value))


class PositiveTurbulenceFields(nn.Module):
    def __init__(self, k_inlet, ep_inlet, floor=1e-12, k_scale=1e-3, ep_scale=1e-2):
        super().__init__()
        vals = (k_inlet, ep_inlet, floor, k_scale, ep_scale)
        if not all(math.isfinite(v) for v in vals) or not (0 < floor < min(k_inlet, ep_inlet)) or min(k_scale, ep_scale) <= 0:
            raise ValueError("Invalid turbulence scales or positivity floor")
        self.floor = float(floor)
        self.k_scale, self.ep_scale = float(k_scale), float(ep_scale)
        self.k_shift = inverse_softplus((k_inlet-floor)/k_scale)
        self.ep_shift = inverse_softplus((ep_inlet-floor)/ep_scale)

    def forward(self, invar):
        return {
            "k": self.floor + self.k_scale * F.softplus(invar["k_star"] + self.k_shift),
            "ep": self.floor + self.ep_scale * F.softplus(invar["ep_star"] + self.ep_shift),
        }
