# SPDX-License-Identifier: Apache-2.0
"""Fixed-size residual-guided sampling, with design-unbiased area quadrature."""
import numpy as np


def rad_weights(residual, exponent=1.0, floor=1.0):
    r = np.asarray(residual, dtype=np.float64).reshape(-1)
    if not len(r) or not np.isfinite(r).all() or np.any(r < 0):
        raise ValueError('RAD residuals must be finite and nonnegative')
    if not np.isfinite(exponent) or exponent < 0 or not np.isfinite(floor) or floor <= 0:
        raise ValueError('RAD requires exponent >= 0 and positive floor')
    if exponent == 0 or r.max() == 0:
        return np.ones_like(r)
    z = (r/r.max())**exponent
    return z/z.mean() + floor


def inclusion_probabilities(weights, n):
    """Find pi_i=min(1,a*w_i), sum(pi_i)=n, including certainty units."""
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    n = int(n)
    if not 0 < n <= len(w) or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError('Invalid sample count or weights')
    if n == len(w):
        return np.ones_like(w)
    lo, hi = 0., 1./w.min()
    for _ in range(64):
        mid = (lo+hi)/2
        if np.minimum(1., mid*w).sum() < n:
            lo = mid
        else:
            hi = mid
    pi = np.minimum(1., ((lo+hi)/2)*w)
    if not np.isclose(pi.sum(), n, atol=1e-8, rtol=0):
        raise RuntimeError('Inclusion probability solver failed')
    return pi


def select_rad(data, residual, n, seed, exponent=1., floor=1.):
    """Random-order systematic PPS: n distinct candidate indices, HT areas."""
    w = rad_weights(residual, exponent, floor)
    if any(len(v) != len(w) for v in data.values()):
        raise ValueError('Candidate arrays do not match residual length')
    pi = inclusion_probabilities(w, n)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(w))
    cumulative = np.cumsum(pi[perm], dtype=np.float64)
    cumulative[-1] = n  # guard floating point rounding at last boundary
    idx = perm[np.searchsorted(cumulative, rng.random()+np.arange(n), side='right')]
    if len(np.unique(idx)) != n:
        raise RuntimeError('Systematic sampling produced repeated indices')
    selected = {k: np.asarray(v)[idx].copy() for k,v in data.items()}
    # Candidate area already contains 1/M; divide by inclusion probability.
    a = np.asarray(selected['area'], dtype=np.float64)
    if not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError('Candidate area weights must be positive and finite')
    selected['area'] = (a/pi[idx].reshape(-1,1)).astype(selected['area'].dtype)
    if not np.isfinite(selected['area']).all() or np.any(selected['area'] <= 0):
        raise ValueError('Corrected areas are not finite/positive')
    return selected, {'pool':len(w), 'selected':int(n), 'residual_mean':float(np.mean(residual)),
                      'selected_residual_mean':float(np.mean(np.asarray(residual)[idx])),
                      'pi_min':float(pi.min()), 'pi_max':float(pi.max()),
                      'area_sum':float(selected['area'].sum(dtype=np.float64))}


def score_graph(model, data, device, chunk_size, equations):
    """Use live PhysicsNeMo graph; AD on, no backward/optimizer, CPU scores."""
    import torch
    n = len(data['x'])
    if chunk_size < 1:
        raise ValueError('chunk size must be positive')
    scores = np.empty(n, dtype=np.float64)
    # Do NOT use no_grad/inference_mode: PDEs require second derivatives.
    with torch.enable_grad(), torch.autocast(device_type=torch.device(device).type, enabled=False):
        for start in range(0,n,chunk_size):
            end = min(start+chunk_size,n)
            batch = {k:torch.as_tensor(v[start:end],device=device).detach().requires_grad_(True)
                     for k,v in data.items()}
            pred = model(dict(batch))
            vals = np.column_stack([pred[k].detach().cpu().numpy().reshape(-1).astype(np.float64)
                                    for k in equations])
            if not np.isfinite(vals).all():
                raise FloatingPointError(f'Nonfinite PDE residuals in candidates {start}:{end}')
            scores[start:end] = np.linalg.norm(vals,axis=1)/np.sqrt(len(equations))
            del batch,pred,vals
    return scores
