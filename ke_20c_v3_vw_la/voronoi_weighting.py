# SPDX-License-Identifier: Apache-2.0
"""Clipped Euclidean Voronoi quadrature of the active 2-D collocation set."""
import numpy as np


def clipped_voronoi_areas(xy, domain):
    """One positive physical area per site; coincident sites share their cell.

    domain: Shapely Polygon (holes allowed). No artificial wall distances,
    k-nearest-neighbor approximation, random jitter or silent renormalization.
    """
    from scipy.spatial import Voronoi, QhullError
    from shapely.geometry import Polygon

    xy = np.asarray(xy, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) == 0 or not np.isfinite(xy).all():
        raise ValueError('Expected finite nonempty (N,2) points')
    if not domain.is_valid or domain.is_empty or domain.area <= 0:
        raise ValueError('Invalid clipping domain')
    x0, y0, x1, y1 = domain.bounds
    span = max(x1-x0, y1-y0)
    center = np.array([(x0+x1)/2, (y0+y1)/2])
    # Float32 sampler can round points to a boundary. Guard only the bbox;
    # clipping excludes solid/near hole regardless of the rounded coordinates.
    tol = 1e-6*span
    if np.any(xy < np.array([x0,y0])-tol) or np.any(xy > np.array([x1,y1])+tol):
        raise ValueError('Collocation coordinates outside clipping bounding box')
    unique, inverse, counts = np.unique(xy, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    # Isotropic scaling preserves Euclidean distances. Four remote sites make
    # every real region finite without influencing any point in the domain.
    p = (unique-center)/span
    guards = np.array([[-4.,-4.],[-4.,4.],[4.,-4.],[4.,4.]])
    try:
        vor = Voronoi(np.concatenate((p, guards)), qhull_options='Qbb Qc Qz')
    except QhullError as exc:
        raise RuntimeError('Voronoi construction failed; no weight fallback applied') from exc
    areas = np.empty(len(unique), dtype=np.float64)
    for i, rid in enumerate(vor.point_region[:len(unique)]):
        if rid < 0:
            raise RuntimeError('Qhull omitted a distinct collocation site')
        ids = vor.regions[rid]
        if len(ids) < 3 or -1 in ids:
            raise RuntimeError('Unexpected infinite/degenerate collocation cell')
        cell = Polygon(vor.vertices[ids]*span+center)
        if not cell.is_valid:
            raise RuntimeError('Invalid Voronoi cell; no weight fallback applied')
        areas[i] = cell.intersection(domain).area
    if not np.isfinite(areas).all() or np.any(areas <= 0):
        raise RuntimeError('Nonpositive/nonfinite clipped Voronoi area')
    if not np.isclose(areas.sum(), domain.area, rtol=1e-7, atol=1e-12):
        raise RuntimeError(f'Voronoi cells do not cover domain: {areas.sum()} != {domain.area}')
    return areas[inverse]/counts[inverse]


def region_domain(geometry):
    from shapely.geometry import Polygon, box
    mesh = geometry.mesh
    def rectangle(bounds):
        x0,x1,y0,y1 = bounds
        return box(x0,y0,x1,y1)
    near = rectangle(mesh.near_bounds)
    if geometry.region == 'near':
        domain = near.difference(Polygon(mesh.polygon))
    elif geometry.region == 'far':
        domain = rectangle(mesh.outer_bounds).difference(near)
    else:
        raise ValueError('Voronoi quadrature requires a graded near/far region')
    expected = float(getattr(mesh, geometry.region).area)
    if not np.isclose(domain.area, expected, rtol=1e-9, atol=1e-12):
        raise RuntimeError('Clipping area does not match mesh measure')
    return domain


def apply_interior_quadrature(data, geometry, mode):
    if mode == 'jacobian':
        return data
    if mode != 'voronoi':
        raise ValueError('interior_quadrature must be jacobian or voronoi')
    if 'area' not in data:
        raise ValueError('Expected existing physical area array')
    xy = np.column_stack((data['x'].reshape(-1), data['y'].reshape(-1)))
    w = clipped_voronoi_areas(xy, region_domain(geometry))
    out = dict(data)
    out['area'] = w.astype(data['area'].dtype).reshape(-1,1)
    if np.any(out['area'] <= 0) or not np.isclose(out['area'].sum(dtype=np.float64), w.sum(), rtol=1e-7):
        raise RuntimeError('Voronoi area lost precision during conversion')
    return out
