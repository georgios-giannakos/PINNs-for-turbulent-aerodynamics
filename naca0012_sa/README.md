# NACA 0012 | Compressible RANS with standard Spalart–Allmaras

This standalone PyTorch experiment targets the [TMR Numerical Analysis case](https://tmbwg.github.io/turbmodels/naca0012numerics_val.html) at 10°, Mach 0.15, chord Reynolds number 6,000,000 and static temperature 540 °R. It uses Family II, level **3** (1793 × 513) by default. It leaves the incompressible examples in this repository unchanged.

The code solves for a steady field by minimizing discrete PDE residuals. The benchmark specifies flow conditions, geometry and reference calculations. The neural representation and second-order finite differences here are separate numerical choices. CFL3D and FUN3D use different discretizations. A successful smoke test establishes execution and boundary enforcement. Aerodynamic convergence remains unverified.

## Run

From this directory use Python 3.10+ and a PyTorch installation suited to your device. Install a CUDA build of PyTorch first for GPU training. The download is 2,981,888,037 bytes. Keep the ZIP intact.

```bash
python -m pip install -r requirements.txt
export NASA_GRID="$PWD/naca0012numerics-grids.zip"
python grid.py "$NASA_GRID" --download
NASA_LEVEL=7 python -m unittest -v
python train.py "$NASA_GRID" --level 3 --steps 1 --seed 7 --output runs/smoke
python compare.py runs/smoke
```

If the [official archive](https://www.nasa.gov/wp-content/uploads/2026/02/naca0012numerics-grids.zip) is already present, omit `--download`. You can also supply a single compressed PLOT3D file with its original name and matching level. Set `NASA_LEVEL=3` for the larger test suite. For an independent training run choose the seed and total optimizer iterations explicitly.

```bash
python train.py "$NASA_GRID" --level 3 --device cuda --seed "$SEED" \
    --steps "$STEPS" --output runs/familyII_3
```

Resume by adding `--resume` and increasing the total step count. Keep the grid, seed, device, PyTorch version and chunk size fixed. Checkpoints include the L-BFGS state. An interrupted log extending past the last checkpoint is archived before replay. The default `--save-every 10` also saves at the initial and final steps.

## Grid and method

- [NASA Family II](https://tmbwg.github.io/turbmodels/naca0012numerics_grids.html) levels 1–7 run from 7169 × 2049 to 113 × 33. The loader checks SHA-256 of each **decompressed** PLOT3D stream against the February 2026 NASA archive. The names in `familyII.sha256` identify the compressed members. It reads the supplied coordinates as float64 with i varying fastest. It rejects the original validation grid and other families. There is no interpolation, manufactured geometry, random sampling or truncation of the farfield.
- The [level 3 map](https://tmbwg.github.io/turbmodels/NACA0012numerics_grids/n0012familyII.3.nmf) locates the wall at i = 385…1409, j = 1 (one-based). The 1-to-1 wake cut connects opposing traces. Of the 919,809 stored node entries, 1791 × 511 + 383 = **915,584** distinct interior nodes enter each MSE. Each SA distance is the minimum Euclidean distance to the piecewise-linear wall, including segment endpoints.
- The MLP maps normalized grid indices ξ in [−1,1] and η in [0,1] through six 128-unit tanh layers. All trainable layers use PyTorch Linear initialization and float64. A smooth extension of the seam jump correction matches both traces, with a final shared assignment at the cut. For raw channels r, du, dv, t, z, density and preliminary temperature are exp(r/P∞), exp(t/P∞). The factor m = η + (1−η) b uses b = 0 on wall columns and a linear increase from TE to exit on wake columns. Velocity is m times the freestream vector plus the learned perturbation inside the same factor. The SA variable is m × 3 exp(z). These are trial functions. The differential operators use physical grid coordinates.
- Centered differences in the interior, one-sided wall stencils and inverse grid metrics give physical derivatives. Viscous fluxes are differentiated after construction from nodal gradients. The code differentiates Cartesian flux components in strong form. The discrete method does not guarantee exact finite-volume conservation or eliminate odd–even modes. PyTorch differentiates the complete discrete residual with respect to the network weights.
- Strong-Wolfe L-BFGS uses initial step 1, history 100, one iteration per outer call, evaluation budget 26 and no scheduler. `--chunk 8192` partitions only network evaluation with activation recomputation. Every closure evaluates the full mesh and uses the sum of five equally weighted interior MSEs. Reducing the chunk does not reduce the storage needed for full-grid fields and their gradients. Levels 1 and 2 can require substantial device memory.

## Equations and hard constraints

Lengths, velocities, density, temperature and SA working viscosity use c, U∞, ρ∞, T∞ and ν∞ respectively. Pressure uses ρ∞U∞². The [compressible equations](https://tmbwg.github.io/turbmodels/implementrans.html) include continuity, both momenta and total energy with perfect gas γ = 1.4, P∞ = 1/(γM²), Sutherland viscosity (S = 198.6 °R), viscous work, Pr = 0.72 and Pr_t = 0.9. As usual for SA the unresolved k terms are omitted.

The fifth equation is [standard SA](https://tmbwg.github.io/turbmodels/spalart.html) in nonconservative form, including ft2 and excluding the trip term. With a = ν̃/ν∞ and μ scaled by μ∞, χ = ρa/μ and μ_t = ρa fv1. Note 1(a) applies when forming r. The implementation directly selects the capped value 10 whenever the positive-limit quotient saturates, including nonpositive modified strain. The production term retains the specified modified strain. Source terms are evaluated only on fluid nodes. No wall functions, artificial source damping, frozen terms or CFD labels enter training.

1. The wall has u = v = a = 0. Wall pressure is free. The first off-wall temperature is solved algebraically from DηT = (rη·rξ / |rξ|²) DξT, ensuring zero physical normal heat flux on a skew grid. The normal stencil is quadratic in local grid-line arc length. Two one-sided TE tangents share a single TE state. The adjacent nodes still participate in the PDE residual.
2. On the outer arc and both downstream edges, the outgoing Riemann invariant comes from the adjacent interior point and the incoming invariant from the external state. The sign of the reconstructed normal velocity selects the upwind entropy, tangential velocity and a (3 on inflow, adjacent value on outflow). Corners use the combined normal and diagonal interior point. Invalid subsonic states raise an error.
3. The compressible point vortex is centered at quarter chord with clockwise circulation magnitude scaled as CL/2 for positive lift. The predicted pressure and viscous forces supply CL on each forward pass, preserving the gradient path. The external temperature and density preserve total enthalpy and entropy.
4. Mirrored neighbors give centered cross-wake differences. The wake is an internal connection. There are no boundary or interface terms in the objective.

## Outputs and interpretation

`history.csv` records the loss, five residual **RMS** values and CL, CD, CDp, CDv, Cm. `surface.csv` gives x, y, Cp and the x component of tangential skin friction from lower TE to upper TE. Forces use wall pressure and total viscous traction. The quarter-chord moment is positive nose-up. `fields.npz` contains xy, the final step and the (j,i,5) array rho_u_v_T_a. The run directory also holds config.json and latest.pt.

[The NASA SA results with point vortex](https://tmbwg.github.io/turbmodels/naca0012numerics_val_sa_withpv.html) provide [CFL3D coefficients](https://tmbwg.github.io/turbmodels/NACA0012numerics_val/cfl3d_results_sa_withN.dat). Only `compare.py` uses these data, matching the level by cell count. For level 3 the reference is CL = 1.089737006 and CD = 0.012221260434. NASA provides no level 7 value in this table. Published surface traces on that page are for level 1. TAU noPV extracts use different boundary physics.

Check all residuals, force histories, surface profiles and grid sensitivity before interpreting predictions. In a CPU smoke run with seed 7 on level 3, the energy term dominated the initial objective. One L-BFGS update gave CL ≈ 0.00735, far from the reference. This experiment supplies no converged weights.

## Literature

- Spalart and Allmaras (1994), *A One-Equation Turbulence Model for Aerodynamic Flows*, Recherche Aérospatiale 1, 5–21, with the standard-model clarifications on TMR.
- [Spalart and Rumsey (2007)](https://doi.org/10.2514/1.29373) on effective inflow conditions.
- [Thomas and Salas (1986)](https://doi.org/10.2514/3.9394) on farfield boundary conditions for lifting flows.
- [TMR numerical analysis study (2016)](https://doi.org/10.2514/1.J054555) on grid convergence and sensitivity to trailing-edge spacing.
- [Cao et al. (2025)](https://doi.org/10.1063/5.0245918) motivated the architecture, C-grid coordinates and L-BFGS. Their incompressible TSONN, pseudo-time stepping, frozen terms and soft boundary penalties are excluded here. The strong-Wolfe settings are implementation choices.
