# SPDX-FileCopyrightText: Copyright (c) 2023 - 2024 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import torch
from sympy import Symbol

import physicsnemo.sym
from physicsnemo.sym.key import Key
from physicsnemo.sym.node import Node
from physicsnemo.sym.hydra import instantiate_arch, PhysicsNeMoConfig
from physicsnemo.sym.domain import Domain
from physicsnemo.sym.geometry.primitives_2d import Line, Channel2D
from physicsnemo.sym.domain.constraint import (
    PointwiseBoundaryConstraint,
    PointwiseInteriorConstraint,
)
from physicsnemo.sym.geometry import Parameterization, Parameter
from physicsnemo.sym.domain.inferencer import PointwiseInferencer
from physicsnemo.sym.utils.io import InferencerPlotter

from custom_airfoil_geometry import AirfoilInChannel
from graded_sampling import outer_bounds, make_graded_regions
from sampling_solver import InferenceScheduledResamplingSolver, sampling_setup
# Importing the custom k-epsilon models and initialization
from custom_k_ep_corrected import kEpsilonInit, kEpsilon, TurbulenceBoundaryDiagnostics
from turbulence_scaling import PositiveTurbulenceFields
from diagnostics import diagnostic_sets, diagnostic_outputs
from normalization import reference_scales, region_measure
from region_loss import RegionMeanLoss


@physicsnemo.sym.main(config_path="conf", config_name="config")
def run(cfg: PhysicsNeMoConfig) -> None:
    ##########
    # Geometry
    ##########

    x, y = Symbol("x"), Symbol("y")  # Physical coordinates

    # A range of min/max values for the airfoil parameters
    # fmt: off
    parameterization = Parameterization({
        Parameter("alpha"): (float(cfg.custom.alpha_min), float(cfg.custom.alpha_max)),
        Parameter("camber"): (float(cfg.custom.camber_min), float(cfg.custom.camber_max)),
        Parameter("thickness"): (float(cfg.custom.thickness_min), float(cfg.custom.thickness_max)),
    })
    # fmt: on

    # 20c upstream of LE and downstream of TE; top/bottom at +/-20c.
    exterior_bounds = outer_bounds(float(cfg.custom.farfield_chords))
    outer_xmin, outer_xmax, outer_ymin, outer_ymax = exterior_bounds
    channel_length = outer_xmax - outer_xmin
    channel_height = outer_ymax - outer_ymin
    x_fraction = -outer_xmin / channel_length

    channel = Channel2D(
        (-channel_length * x_fraction, -channel_height / 2),
        (channel_length * (1 - x_fraction), channel_height / 2),
    )
    inlet_geom = Line(
        (-channel_length * x_fraction, -channel_height / 2),
        (-channel_length * x_fraction, channel_height / 2),
        normal=1,
    )
    outlet_geom = Line(
        (channel_length * (1 - x_fraction), -channel_height / 2),
        (channel_length * (1 - x_fraction), channel_height / 2),
        normal=1,
    )

    near_field_channel_length = 1.6
    near_field_channel_height = 1.0
    x_fraction_near_field = 0.2
    near_xmin = -near_field_channel_length * x_fraction_near_field
    near_xmax = near_field_channel_length * (1 - x_fraction_near_field)
    near_ymin = -near_field_channel_height / 2
    near_ymax = near_field_channel_height / 2
    volume_near_field = AirfoilInChannel(
        x_min=near_xmin,
        y_min=near_ymin,
        x_max=near_xmax,
        y_max=near_ymax,
        params=parameterization,
        include_channel_boundary=False,
        airfoil_resolution=int(cfg.custom.airfoil_resolution),
        device="cpu",
    )

    # Disjoint body-fitted near block and geometrically graded outer block.
    # The adapter retains physical Jacobian weights; do not override their area.
    volume_near_field, volume_far_field = make_graded_regions(
        volume_near_field, parameterization,
        (near_xmin, near_xmax, near_ymin, near_ymax), exterior_bounds,
        reynolds=float(cfg.custom.reynolds_number),
        target_y_plus=float(cfg.custom.sampling_target_y_plus),
        growth_ratio=float(cfg.custom.sampling_growth_ratio),
        near_batch_size=int(cfg.batch_size.interior_near_field),
        far_batch_size=int(cfg.batch_size.interior_far_field),
    )

    ###########
    # Equations
    ###########
    u_inlet = 1.0
    chord = 1.0
    reynolds_number = float(cfg.custom.reynolds_number)
    if reynolds_number <= 0:
        raise ValueError("Reynolds number must be positive.")
    nu = u_inlet * chord / reynolds_number  # Kinematic viscosity

    # ==========================================
    # Calculate inlet freestream conditions for k and ep
    # Using Viscosity Ratio (R_T) approach for consistent physics across Reynolds numbers
    # ==========================================
    I = 0.001  # Turbulence Intensity of 0.1% (realistic for external flow/wind tunnels)
    R_T = 10.0 # Turbulent Viscosity Ratio (mu_t / mu). Best practice: 1 to 10
    C_mu = 0.09 # Empirical constant from the k-epsilon model, used in calculating ep from k and R_T, Launder & Spalding (1974)

    # 1. Calculate free-stream turbulent kinetic energy (k)
    k_inlet_val = 1.5 * (u_inlet * I) ** 2

    # 2. Calculate free-stream dissipation rate (ep) based on desired R_T and current nu
    # Since nu_t = R_T * nu, and nu_t = C_mu * (k^2 / ep)
    # Therefore: ep = C_mu * k^2 / (R_T * nu)
    ep_inlet_val = C_mu * (k_inlet_val ** 2) / (R_T * nu)


    # Initialize the RANS k-epsilon turbulence model and its initialization phase
    k_ep_init = kEpsilonInit(u_inlet=u_inlet, k_inlet=k_inlet_val, ep_inlet=ep_inlet_val)
    k_ref, ep_ref = reference_scales(
        k_inlet_val, ep_inlet_val, str(cfg.custom.pde_reference_mode),
        float(cfg.custom.pde_k_ref_factor), float(cfg.custom.pde_ep_ref_factor),
    )
    k_ep_model = kEpsilon(nu=nu, rho=1.0, k_ref=k_ref, ep_ref=ep_ref,
                          chord=chord, u_ref=u_inlet)
    use_region_mean = bool(cfg.custom.normalize_interior_by_area)
    near_measure = region_measure(volume_near_field, use_region_mean)
    far_measure = region_measure(volume_far_field, use_region_mean)
    print(f"v3: k_ref={k_ref:.9g}, ep_ref={ep_ref:.9g}; interior loss divisors near={near_measure:.9g}, far={far_measure:.9g}", flush=True)

    ###########
    # Networks
    ###########
    # Same network initialization seed in both matched experiments.
    torch.manual_seed(int(cfg.custom.network_seed))
    # Decoupled architecture: Separate networks for velocity, pressure, and turbulence variables.
    # This prevents the different scales and gradients from interfering with each other (feature bleed).
    input_keys_list = [Key("x"), Key("y"), Key("alpha"), Key("camber"), Key("thickness")]

    flow_net = instantiate_arch(
        input_keys=input_keys_list,
        output_keys=[Key("u"), Key("v")],
        cfg=cfg.arch.fully_connected,
    )
    p_net = instantiate_arch(
        input_keys=input_keys_list,
        output_keys=[Key("p")],
        cfg=cfg.arch.fully_connected,
    )
    
    # Note: Networks output k_star and ep_star. Positivity constraints are applied below.
    k_net = instantiate_arch(
        input_keys=input_keys_list,
        output_keys=[Key("k_star")],
        cfg=cfg.arch.fully_connected,
    )
    ep_net = instantiate_arch(
        input_keys=input_keys_list,
        output_keys=[Key("ep_star")],
        cfg=cfg.arch.fully_connected,
    )

    #############
    # Nodes
    #############
    # Native PyTorch softplus avoids symbolic log(2) and Max/Abs lambdify
    # problems, remains stable for large finite inputs, and preserves higher
    # derivatives for RANS PDE residuals. At raw outputs 0: k=k_inf, ep=ep_inf.
    # Real airfoil k=0 is approximated to the small strictly positive floor.
    nodes: list = (
        k_ep_init.make_nodes()
        + k_ep_model.make_nodes()
        + TurbulenceBoundaryDiagnostics(nu, k_inlet_val, ep_inlet_val).make_nodes()
        + [
            Node(
                inputs=["k_star", "ep_star"],
                outputs=["k", "ep"],
                evaluate=PositiveTurbulenceFields(
                    k_inlet_val, ep_inlet_val, floor=1.0e-12,
                    k_scale=float(cfg.custom.k_output_scale),
                    ep_scale=float(cfg.custom.ep_output_scale)
                ),
                name="positive_turbulence_fields",
            )
        ]
        + [flow_net.make_node(name="flow_network")]
        + [p_net.make_node(name="p_network")]
        + [k_net.make_node(name="k_network")]
        + [ep_net.make_node(name="ep_network")]
    )

    #############
    # Constraints
    #############

    domain = Domain()
    caches, interval, cached = sampling_setup(cfg)

    # Inlet
    inlet_bc = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=cached("inlet", inlet_geom, channel_height),
        outvar={"u": u_inlet, "v": 0, "k_bc_rel": 0, "ep_bc_rel": 0},
        batch_size=cfg.batch_size.inlet,
        lambda_weighting={'u': 1.0, 'v': 1.0, 'k_bc_rel': 1.0, 'ep_bc_rel': 1.0},
        fixed_dataset=False,
        num_workers=0,
        parameterization=parameterization,
    )
    domain.add_constraint(inlet_bc, "inlet")

    # Outlet
    outlet_bc = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=cached("outlet", outlet_geom, channel_height),
        outvar={"p": 0},
        batch_size=cfg.batch_size.outlet,
        lambda_weighting={'p': 1.0},
        fixed_dataset=False,
        num_workers=0,
        parameterization=parameterization,
    )
    domain.add_constraint(outlet_bc, "outlet")

    # Freestream (channel top and bottom)
    top_bot_bc = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=cached("top_bot", channel, 2*channel_length),
        outvar={"u": u_inlet, "v": 0, "k_bc_rel": 0, "ep_bc_rel": 0},
        batch_size=cfg.batch_size.top_bot,
        lambda_weighting={'u': 1.0, 'v': 1.0, 'k_bc_rel': 1.0, 'ep_bc_rel': 1.0},
        fixed_dataset=False,
        num_workers=0,
        parameterization=parameterization,
    )
    domain.add_constraint(top_bot_bc, "top_bot")

    # Physical no-slip and k=0 on the actual airfoil; no wall functions or wall offset.
    # This remains a high-Re standard k-epsilon baseline, not a low-Re closure.
    airfoil_bc = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=cached("airfoil", volume_near_field),
        outvar={"u": 0, "v": 0, "k_wall_scaled": 0},
        batch_size=cfg.batch_size.airfoil,
        lambda_weighting={'u': 1.0, 'v': 1.0, 'k_wall_scaled': 1.0},
        fixed_dataset=False,
        num_workers=0,
        parameterization=parameterization,
    )
    domain.add_constraint(airfoil_bc, "airfoil")

    # Interior initialization constraint (helps the RANS model find a stable starting field)
    interior_init = PointwiseInteriorConstraint(
        nodes=nodes,
        geometry=cached("interior_init", volume_near_field),
        loss=RegionMeanLoss(near_measure),
        outvar={"u_init": 0, "v_init": 0, "p_init": 0, "k_init": 0, "ep_init": 0},
        batch_size=cfg.batch_size.interior_near_field,
        lambda_weighting={'u_init': 1.0, 'v_init': 1.0, 'p_init': 1.0, 'k_init': 1.0, 'ep_init': 1.0},
        fixed_dataset=False,
        num_workers=0,
        parameterization=parameterization,
    )
    domain.add_constraint(interior_init, "interior_init")

        # Interior initialization constraint (helps the RANS model find a stable starting field)
    interior_init_far_field = PointwiseInteriorConstraint(
        nodes=nodes,
        geometry=cached("interior_init_far_field", volume_far_field),
        loss=RegionMeanLoss(far_measure),
        outvar={"u_init": 0, "v_init": 0, "p_init": 0, "k_init": 0, "ep_init": 0},
        batch_size=cfg.batch_size.interior_far_field,
        lambda_weighting={'u_init': 1.0, 'v_init': 1.0, 'p_init': 1.0, 'k_init': 1.0, 'ep_init': 1.0},
        fixed_dataset=False,
        num_workers=0,
        parameterization=parameterization,
    )
    domain.add_constraint(interior_init_far_field, "interior_init_far_field")

    # Interior constraints for the far-field: outside the near rectangle.
    # The graded far block excludes the near rectangle by construction.
    interior_far_field = PointwiseInteriorConstraint(
        nodes=nodes,
        geometry=cached("interior_far_field", volume_far_field),
        loss=RegionMeanLoss(far_measure),
        outvar={"continuity": 0, "momentum_x": 0, "momentum_y": 0, "k_equation": 0, "ep_equation": 0},
        batch_size=cfg.batch_size.interior_far_field,
        lambda_weighting={'continuity': 1.0, 'momentum_x': 1.0, 'momentum_y': 1.0, 'k_equation': 1.0, 'ep_equation': 1.0},
        fixed_dataset=False,
        num_workers=0,
        parameterization=parameterization,
    )
    domain.add_constraint(interior_far_field, "interior_far_field")

    # Constant pointwise lambda; SDF retained only as geometry metadata.
    interior_near_field = PointwiseInteriorConstraint(
        nodes=nodes,
        geometry=cached("interior_near_field", volume_near_field),
        loss=RegionMeanLoss(near_measure),
        outvar={"continuity": 0, "momentum_x": 0, "momentum_y": 0, "k_equation": 0, "ep_equation": 0},
        batch_size=cfg.batch_size.interior_near_field,
        lambda_weighting={
            "continuity": 1.0,
            "momentum_x": 1.0,
            "momentum_y": 1.0,
            "k_equation": 1.0,
            "ep_equation": 1.0,
        },
        fixed_dataset=False,
        num_workers=0,
        parameterization=parameterization,
    )
    domain.add_constraint(interior_near_field, "interior_near_field")

    ##############
    # Inferencers
    ##############
    inferencer_id: int = 0

    def add_inferencer(
        alpha_inference: float = 0.0,
        camber_inference: float = 0.0,
        thickness_inference: float = 0.12,
        n_interior_points: int = 20000,
        n_boundary_points: int = 512,
    ) -> None:
        """
        Adds an inferencer to the domain.
        """
        nonlocal inferencer_id

        parameterization = Parameterization(
            {
                Parameter("alpha"): (alpha_inference, alpha_inference),
                Parameter("camber"): (camber_inference, camber_inference),
                Parameter("thickness"): (thickness_inference, thickness_inference),
            }
        )

        sample_near_field = volume_near_field.sample_interior(
            n_interior_points,
            rand_seed=inferencer_id,
            parameterization=parameterization,
        )
        sample_boundary = volume_near_field.sample_boundary(
            n_boundary_points,
            rand_seed=inferencer_id,
            parameterization=parameterization,
        )
        sample_far_field = volume_far_field.sample_interior(
            n_interior_points,
            rand_seed=10000 + inferencer_id,
            parameterization=parameterization,
        )
        
        # Output names updated to record turbulent kinetics
        grid_inference = PointwiseInferencer(
            nodes=nodes,
            invar={
                "x": sample_near_field["x"],
                "y": sample_near_field["y"],
                "area": sample_near_field["area"],
                "alpha": alpha_inference * np.ones_like(sample_near_field["y"]),
                "camber": camber_inference * np.ones_like(sample_near_field["y"]),
                "thickness": thickness_inference * np.ones_like(sample_near_field["y"]),
            },
            output_names=["u", "v", "p", "k", "ep", "nu_t_over_nu"],
            batch_size=min(n_interior_points, int(cfg.custom.get("inference_batch_size", 1024))),
            plotter=InferencerPlotter(),
        )
        domain.add_inferencer(grid_inference, f"near_field_{inferencer_id + 1}")

        grid_inference = PointwiseInferencer(
            nodes=nodes,
            invar={
                "x": sample_boundary["x"],
                "y": sample_boundary["y"],
                "alpha": alpha_inference * np.ones_like(sample_boundary["y"]),
                "camber": camber_inference * np.ones_like(sample_boundary["y"]),
                "thickness": thickness_inference * np.ones_like(sample_boundary["y"]),
                # Retain surface quadrature and fluid-outward normals for drag analysis.
                "normal_x": sample_boundary["normal_x"],
                "normal_y": sample_boundary["normal_y"],
                "area": sample_boundary["area"],
            },
            output_names=["u", "v", "p", "k", "ep", "nu_t_over_nu", "k_wall_scaled", "u__x", "u__y", "v__x", "v__y"],
            batch_size=n_boundary_points,
            requires_grad=True,  # Record wall velocity derivatives using AD.
            plotter=InferencerPlotter(),
        )
        domain.add_inferencer(grid_inference, f"boundary_{inferencer_id + 1}")

        grid_inference = PointwiseInferencer(
            nodes=nodes,
            invar={
                "x": sample_far_field["x"],
                "y": sample_far_field["y"],
                "area": sample_far_field["area"],
                "alpha": alpha_inference * np.ones_like(sample_far_field["y"]),
                "camber": camber_inference * np.ones_like(sample_far_field["y"]),
                "thickness": thickness_inference * np.ones_like(sample_far_field["y"]),
            },
            output_names=["u", "v", "p", "k", "ep", "nu_t_over_nu"],
            batch_size=min(n_interior_points, int(cfg.custom.get("inference_batch_size", 1024))),
            plotter=InferencerPlotter(),
        )
        domain.add_inferencer(grid_inference, f"far_field_{inferencer_id + 1}")

        inferencer_id += 1

    add_inferencer(alpha_inference=(float(cfg.custom.alpha_min)+float(cfg.custom.alpha_max))/2,
                   camber_inference=(float(cfg.custom.camber_min)+float(cfg.custom.camber_max))/2,
                   thickness_inference=(float(cfg.custom.thickness_min)+float(cfg.custom.thickness_max))/2)

    # Fixed independent diagnostic sets; never enter the training cache or RAD pool.
    if bool(cfg.custom.diagnostics_enabled):
        for name, data in diagnostic_sets(
            volume_near_field, volume_far_field, parameterization, exterior_bounds,
            near_xmin, int(cfg.custom.diagnostics_seed),
            int(cfg.custom.diagnostics_points_per_region),
            int(cfg.custom.diagnostics_boundary_points),
        ).items():
            outputs, needs_ad = diagnostic_outputs(name)
            domain.add_inferencer(PointwiseInferencer(
                nodes=nodes, invar=data, output_names=outputs,
                batch_size=int(cfg.custom.diagnostics_batch_size),
                requires_grad=needs_ad,
            ), name)

    # Random inferencers (disabled for the single 0-degree baseline).
    # rng = np.random.default_rng(42)

    # for i in range(6):
    #     alpha_inference = rng.uniform(float(cfg.custom.alpha_min), float(cfg.custom.alpha_max))
    #     camber_inference = rng.uniform(float(cfg.custom.camber_min), float(cfg.custom.camber_max))
    #     thickness_inference = rng.uniform(float(cfg.custom.thickness_min), float(cfg.custom.thickness_max))
    #     add_inferencer(
    #         alpha_inference=alpha_inference,
    #         camber_inference=camber_inference,
    #         thickness_inference=thickness_inference,
    #     )

    ##############
    # Solver
    #############
    slv = InferenceScheduledResamplingSolver(cfg, domain, caches, interval)
    slv.solve()


if __name__ == "__main__":
    run()
