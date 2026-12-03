# SPDX-License-Identifier: Apache-2.0
"""Bounded mean-gradient learning-rate annealing on live training losses."""
import math
import torch

ACTIVE_KEYS = ("u", "v", "k_bc_rel", "ep_bc_rel", "p", "k_wall_scaled",
               "continuity", "momentum_x", "momentum_y", "k_equation", "ep_equation")


def mean_abs_gradient(loss, params):
    """Mean over elements of connected trainable tensors, as in PhysicsNeMo LRA."""
    if not loss.requires_grad:
        return None
    grads = torch.autograd.grad(loss, params, retain_graph=True, create_graph=False,
                                allow_unused=True)
    parts = [g.detach() for g in grads if g is not None]
    count = sum(g.numel() for g in parts)
    if not count:
        return None
    # Reduce on the current device; transfer only a scalar. No .grad mutation.
    total = torch.stack([g.abs().sum(dtype=torch.float64) for g in parts]).sum()
    return float((total/count).cpu())


def annealing_targets(means, reference, eps, low, high):
    """None means unconnected, zero or nonfinite: hold that weight unchanged."""
    ref = means[reference]
    if ref is None or not math.isfinite(ref) or ref <= eps:
        return None
    return {
        key: (1.0 if key == reference else
              min(high, max(low, ref/(g+eps))))
        if g is not None and math.isfinite(g) and g > 0 else None
        for key,g in means.items()
    }


def phase_weights(step, device):
    t = torch.as_tensor(step, device=device, dtype=torch.float32)
    init = (torch.tanh((20000-t)*0.0005)+1.0)*0.5
    return init, 1.0-init
