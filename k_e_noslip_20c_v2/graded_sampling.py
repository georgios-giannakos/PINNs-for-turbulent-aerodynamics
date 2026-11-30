# SPDX-License-Identifier: Apache-2.0
"""CPU-only body-fitted geometric grading with unbiased spatial quadrature.

The virtual cells guide sampling; they are not a CFD discretization. Each
refresh draws new points in computational coordinates. The bilinear Jacobian
is essential: equal numbers of samples in unequal cells are NOT uniform in
physical space. No cell arrays or extra PDE samples are placed on the GPU.
"""
import math
import numpy as np


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def polygon_area(vertices):
    return float(0.5 * cross(vertices, np.roll(vertices, -1, axis=0)).sum())


def outer_bounds(distance=20.0):
    """Unit chord: distance upstream of LE, downstream of TE, and vertically."""
    distance = float(distance)
    if not np.isfinite(distance) or distance < 2:
        raise ValueError("farfield_chords must be finite and at least 2.")
    return (-distance, 1.0 + distance, -distance, distance)


def first_layer_estimate(reynolds=6e6, target_y_plus=0.5):
    """Yang & Zhang (2022), Eqs. 13-18, U=c=1; estimate, not achieved y+."""
    if not np.isfinite(reynolds) or reynolds <= 1e4:
        raise ValueError("This turbulent flat-plate estimate requires Re > 1e4.")
    if not np.isfinite(target_y_plus) or target_y_plus <= 0:
        raise ValueError("target_y_plus must be positive.")
    cf = (2 * math.log10(reynolds) - 0.65) ** -2.3
    u_tau = math.sqrt(cf / 2)
    return {"cf_estimate": cf, "u_tau_over_u": u_tau,
            "first_cell_height": 2 * target_y_plus / (reynolds * u_tau)}


def progression(n, ratio):
    """s_j=(q**j-1)/(q**N-1); consecutive interval lengths have ratio q."""
    if n < 1 or not (1 < ratio <= 1.3):
        raise ValueError("Need positive layer count and 1 < growth_ratio <= 1.3.")
    return np.expm1(np.arange(n + 1) * math.log(ratio)) / math.expm1(n * math.log(ratio))


def box_corners(bounds):
    x0, x1, y0, y1 = bounds
    if not (x0 < x1 and y0 < y1 and np.isfinite(bounds).all()):
        raise ValueError("Invalid rectangle.")
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def ray_box(center, directions, bounds):
    limits = np.array([[bounds[0], bounds[2]], [bounds[1], bounds[3]]])
    if not ((center > limits[0]).all() and (center < limits[1]).all()):
        raise ValueError("Ray origin must be inside the rectangle.")
    end = np.where(directions > 0, limits[1], limits[0])
    distances = np.full_like(directions, np.inf)
    np.divide(end - center, directions, out=distances, where=np.abs(directions) > 1e-15)
    return np.min(distances, axis=1)


class CellBlock:
    """A complete ring of bilinear cells; geometry remains in CPU float64."""
    def __init__(self, inner, outer, layers, ratio):
        self.layers = int(layers)
        self.sectors = len(inner)
        s = progression(self.layers, ratio)
        self.grid = inner[None] + s[:, None, None] * (outer - inner)[None]
        a = self.grid[:-1]
        b = np.roll(a, -1, axis=1)
        d = self.grid[1:]
        c = np.roll(d, -1, axis=1)
        self.a = a.reshape(-1, 2)
        self.b = (b - a).reshape(-1, 2)
        self.d = (d - a).reshape(-1, 2)
        self.e = (c - b - d + a).reshape(-1, 2)
        self.count = len(self.a)
        determinants = np.stack([self.jacobian(u, v) for u, v in
                                 ((0, 0), (1, 0), (0, 1), (1, 1))])
        if not np.isfinite(determinants).all() or np.min(determinants) <= 0:
            raise ValueError("Inverted/degenerate cell; profile must be star-shaped.")
        # A bilinear mapping's determinant is affine in (u,v).
        self.areas = self.jacobian(0.5, 0.5)
        self.area = float(self.areas.sum())

    def jacobian(self, u, v, indices=None):
        b, d, e = self.b, self.d, self.e
        if indices is not None:
            b, d, e = b[indices], d[indices], e[indices]
        return cross(d + u * e, b + v * e)

    def sample(self, n, seed):
        n = int(n)
        if n < 1:
            raise ValueError("Positive sample count required.")
        rng = np.random.default_rng(int(seed))
        # Stratification of the uniform cell-index distribution prevents an
        # entire radial band from disappearing by chance with fixed batches.
        ids = np.floor((np.arange(n) + rng.random(n)) * self.count / n).astype(int)
        rng.shuffle(ids)
        u, v = rng.random((2, n, 1))
        xy = self.a[ids] + u*self.b[ids] + v*self.d[ids] + u*v*self.e[ids]
        weights = self.count * self.jacobian(u, v, ids) / n
        return xy, weights, ids


class GradedMesh:
    def __init__(self, polygon, near=(-0.32, 1.28, -0.5, 0.5),
                 outer=(-20.0, 21.0, -20.0, 20.0), growth_ratio=1.15,
                 reynolds=6e6, target_y_plus=0.5,
                 near_batch_size=7000, far_batch_size=6000):
        self.polygon = np.asarray(polygon, dtype=float)
        self.near_bounds, self.outer_bounds = tuple(near), tuple(outer)
        self.ratio = float(growth_ratio)
        self.near_batch_size, self.far_batch_size = int(near_batch_size), int(far_batch_size)
        if min(self.near_batch_size, self.far_batch_size) < 1:
            raise ValueError("Positive near/far batch sizes required.")
        if not (1 < self.ratio <= 1.3):
            raise ValueError("Use 1 < growth_ratio <= 1.3.")
        near_corners, outer_corners = box_corners(near), box_corners(outer)
        if not (outer[0] < near[0] < near[1] < outer[1] and
                outer[2] < near[2] < near[3] < outer[3]):
            raise ValueError("Near rectangle must be strictly inside outer box.")
        if self.polygon.ndim != 2 or self.polygon.shape[1] != 2 or not np.isfinite(self.polygon).all():
            raise ValueError("Expected finite polygon vertices (N,2).")
        self.solid_area = polygon_area(self.polygon)
        if self.solid_area <= 0:
            raise ValueError("Expected a counterclockwise, nondegenerate polygon.")
        nxt = np.roll(self.polygon, -1, axis=0)
        edge = nxt - self.polygon
        products = cross(self.polygon, nxt)
        self.center = ((self.polygon + nxt)*products[:, None]).sum(axis=0)/(6*self.solid_area)
        if np.any(cross(edge, self.center - self.polygon) <= 0):
            raise ValueError("Profile must be strictly star-shaped about its centroid.")
        # Include BOTH rectangles' corner rays. Without them, straight cell
        # edges cut corners off the rectangles and leave unsampled triangles.
        rays = np.concatenate([self.polygon, near_corners, outer_corners]) - self.center
        angles = np.sort(np.mod(np.arctan2(rays[:, 1], rays[:, 0]), 2*np.pi))
        angles = angles[np.r_[True, np.diff(angles) > 1e-12]]
        if len(angles) > 1 and angles[0] + 2*np.pi - angles[-1] < 1e-12:
            angles = angles[:-1]
        direction = np.column_stack([np.cos(angles), np.sin(angles)])
        radii = []
        a = self.polygon - self.center
        # Small CPU chunks avoid allocating all point/segment pairs at once.
        for start in range(0, len(direction), 128):
            r = direction[start:start+128, None, :]
            den = cross(r, edge[None])
            safe = np.where(np.abs(den) > 1e-16, den, np.nan)
            t = cross(a, edge)[None] / safe
            u = cross(a[None], r) / safe
            valid = (t > 0) & (u >= -1e-10) & (u <= 1+1e-10)
            radii.append(np.min(np.where(valid, t, np.inf), axis=1))
        body_r = np.concatenate(radii)
        near_r = ray_box(self.center, direction, near)
        outer_r = ray_box(self.center, direction, outer)
        if not np.isfinite(body_r).all() or np.any(near_r <= body_r):
            raise ValueError("Profile/ray intersection invalid or outside near box.")
        self.wall = self.center + body_r[:, None]*direction
        interface = self.center + near_r[:, None]*direction
        exterior = self.center + outer_r[:, None]*direction
        self.layer_estimate = first_layer_estimate(reynolds, target_y_plus)
        near_depth = near_r - body_r
        h = self.layer_estimate['first_cell_height']
        n_near = max(1, math.ceil(math.log1p((self.ratio-1)*near_depth.max()/h)/math.log(self.ratio)))
        last_near = near_depth * np.diff(progression(n_near, self.ratio))[-1]
        far_depth = outer_r - near_r
        # First require radial cell widths not to shrink at the split.
        n_far = max(1, math.floor(math.log1p((self.ratio-1)*np.min(far_depth/last_near))/math.log(self.ratio)))
        self.near = CellBlock(self.wall, interface, n_near, self.ratio)
        # Fixed budgets also matter: expected physical sample density is
        # batch_size / (cell_count * J). Check BOTH endpoints of each shared
        # face (J is affine in u). Coarsen the far block until density cannot
        # increase across that face, without changing either training batch.
        for n_far in range(n_far, 0, -1):
            self.far = CellBlock(interface, exterior, n_far, self.ratio)
            density_ratios = []
            for u in (0.0, 1.0):
                j_near = self.near.jacobian(u, 1).reshape(n_near, -1)[-1]
                j_far = self.far.jacobian(u, 0).reshape(n_far, -1)[0]
                density_ratios.append(self.far_batch_size*self.near.count*j_near /
                                      (self.near_batch_size*self.far.count*j_far))
            self.interface_density_ratio = float(np.max(density_ratios))
            if self.interface_density_ratio <= 1 + 1e-10:
                break
        else:
            raise ValueError("Requested budgets cannot give decreasing density at this domain size.")
        for block in (self.near, self.far):
            if np.any(np.diff(block.areas.reshape(block.layers, -1), axis=0) <= 0):
                raise ValueError("Cell areas must grow away from the body in each sector.")
        expected_near = (near[1]-near[0])*(near[3]-near[2])-self.solid_area
        expected_far = (outer[1]-outer[0])*(outer[3]-outer[2])-(near[1]-near[0])*(near[3]-near[2])
        if not np.allclose([self.near.area, self.far.area], [expected_near, expected_far], rtol=1e-10, atol=1e-10):
            raise ValueError("Cell partition does not cover the complete fluid domain.")
        self.first_heights = near_depth * np.diff(progression(n_near, self.ratio))[0]
        self.interface_growth = far_depth*np.diff(progression(n_far, self.ratio))[0]/last_near
        self.wall_edges = np.roll(self.wall, -1, axis=0)-self.wall
        self.wall_lengths = np.linalg.norm(self.wall_edges, axis=1)

    def sample_boundary(self, n, seed):
        n = int(n)
        if n < 1:
            raise ValueError("Positive sample count required.")
        rng = np.random.default_rng(int(seed))
        m = len(self.wall)
        ids = np.floor((np.arange(n)+rng.random(n))*m/n).astype(int)
        rng.shuffle(ids)
        xy = self.wall[ids]+rng.random((n, 1))*self.wall_edges[ids]
        e = self.wall_edges[ids]
        normals = np.column_stack([-e[:, 1], e[:, 0]])/self.wall_lengths[ids, None]
        return xy, normals, m*self.wall_lengths[ids]/n

    def summary(self):
        return {"outer_bounds": self.outer_bounds, "near_bounds": self.near_bounds,
                "growth_ratio": self.ratio, "sectors": len(self.wall),
                "near_layers": self.near.layers, "far_layers": self.far.layers,
                "near_area": self.near.area, "far_area": self.far.area,
                "first_ray_interval_min": float(self.first_heights.min()),
                "first_ray_interval_max": float(self.first_heights.max()),
                "minimum_interface_growth": float(self.interface_growth.min()),
                "maximum_far_to_near_interface_density": self.interface_density_ratio,
                "near_batch_size": self.near_batch_size,
                "far_batch_size": self.far_batch_size,
                **self.layer_estimate}


def fixed_parameters(parameterization):
    ranges = {str(k): v for k, v in parameterization.param_ranges.items()}
    result = {}
    for name, default in (("alpha", 0.0), ("camber", 0.0), ("thickness", 0.12)):
        values = np.asarray(ranges.get(name, default), dtype=float).reshape(-1)
        if not np.isfinite(values).all() or not np.all(values == values[0]):
            raise ValueError("v2 graded sampling supports one fixed profile per run; "
                             f"set {name}_min == {name}_max.")
        result[name] = float(values[0])
    return result


class GradedRegionGeometry:
    dims = ["x", "y"]
    supports_rand_seed = True

    def __init__(self, mesh, region, source, parameters):
        self.mesh, self.region = mesh, region
        self.source, self.parameters = source, dict(parameters)

    def _check(self, parameterization, criteria, quasirandom, bounds=None):
        if criteria is not None or quasirandom or bounds is not None:
            raise ValueError("Graded cells already partition the domain; filters/Halton are unsupported.")
        if parameterization is not None and fixed_parameters(parameterization) != self.parameters:
            raise ValueError("Inferencer parameters must match the trained fixed profile.")

    def _data(self, xy, weights):
        data = {"x": xy[:, :1].astype(np.float32), "y": xy[:, 1:].astype(np.float32),
                "area": weights.reshape(-1, 1).astype(np.float32)}
        for key, value in self.parameters.items():
            data[key] = np.full((len(xy), 1), value, dtype=np.float32)
        return data

    def sample_interior(self, n_points, rand_seed=0, bounds=None, criteria=None,
                        parameterization=None, compute_sdf_derivatives=False, quasirandom=False):
        self._check(parameterization, criteria, quasirandom, bounds)
        xy, weights, _ = getattr(self.mesh, self.region).sample(n_points, rand_seed)
        data = self._data(xy, weights)
        if self.region == "near":
            sdf = self.source.fluid_sdf(np.column_stack([data['x'][:, 0], data['y'][:, 0]]),
                                        **self.parameters)
            # Float32 coordinate rounding can put the closest samples exactly
            # on a face. Tolerance is numerical, not a wall offset/exclusion.
            if sdf[:, 0].min() < -5e-7:
                raise RuntimeError("Graded near samples entered the solid.")
            data.update(sdf=np.maximum(sdf[:, :1], 0).astype(np.float32),
                        sdf__x=sdf[:, 1:2].astype(np.float32),
                        sdf__y=sdf[:, 2:3].astype(np.float32))
        return data

    def sample_boundary(self, n_points, rand_seed=0, criteria=None,
                        parameterization=None, quasirandom=False):
        self._check(parameterization, criteria, quasirandom)
        if self.region != 'near':
            raise ValueError("Use native Line/Channel2D for inlet, outlet, top/bottom.")
        xy, normal, weights = self.mesh.sample_boundary(n_points, rand_seed)
        data = self._data(xy, weights)
        data.update(normal_x=normal[:, :1].astype(np.float32),
                    normal_y=normal[:, 1:].astype(np.float32))
        return data


def make_graded_regions(source, parameterization, near_bounds, exterior_bounds,
                        reynolds, target_y_plus=0.5, growth_ratio=1.15,
                        near_batch_size=7000, far_batch_size=6000):
    params = fixed_parameters(parameterization)
    polygon, _ = source.polygon(**params)
    mesh = GradedMesh(polygon, near_bounds, exterior_bounds, growth_ratio,
                      reynolds, target_y_plus, near_batch_size, far_batch_size)
    print("Graded sampling:", mesh.summary(), flush=True)
    return (GradedRegionGeometry(mesh, 'near', source, params),
            GradedRegionGeometry(mesh, 'far', source, params))
