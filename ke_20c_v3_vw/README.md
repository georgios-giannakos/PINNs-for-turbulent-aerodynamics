# ke_20c_v3_vw — active-point Voronoi volumetric weighting

[Training results at 100,000 steps](#training-results-at-100000-steps)

Separate experimental variant of [k_e_noslip_20c_v3](../k_e_noslip_20c_v3/README.md), pinned parent commit `c3936f508809058b55206780eba772b6dcd5f531`. This version changes only the interior spatial quadrature scheme, not the physical PDE, the residual reference scales, the network, region normalization or the pointwise lambda. The parent v3 already has individual Jacobian weights; VW replaces those weights with a local, distance-based estimate for the actual active collocation sites. In this 2-D model, volume means area per unit span.

## 1. How it works

<p align="center">
  <img src="figures/voronoi_weighting.svg" alt="Schematic of small representative cells around densely sampled collocation points and larger cells around sparsely sampled points" width="680">
</p>

*Figure 1 — Schematic illustration of the Voronoi weighting principle, reproduced from the original explanation. The cells are illustrative, not a numerically computed tessellation.*

Each collocation point receives its own representative cell, defined by its distance to the other points. The area of the cell inside the fluid region is used as the quadrature weight. Dense points generally receive smaller weights, while isolated points receive larger weights.

$
V_i=\{x:\|x-x_i\|\leq\|x-x_j\|,\ \forall j\}
$

$
a_i=\operatorname{Area}(V_i\cap\Omega_g)
$

The resulting region-normalized loss for equation $j$ is

$
\boxed{L_{g,j}=\frac{1}{|\Omega_g|}\sum_{i=1}^{N_g}a_i\widehat R_{i,j}^{\,2}}
$

**The pointwise loss multiplier remains $\lambda_{i,j}=1$ everywhere.** The previous v3 already used individual Jacobian quadrature weights. In this variant those weights are **replaced**, not multiplied, by the clipped Voronoi areas calculated from the actual active collocation coordinates.

### Implementation details

For every active point x_i in a region g, define its Euclidean nearest-site cell

```text
V_i = { x : ||x-x_i|| <= ||x-x_j|| for every other site j }
a_i = area(V_i intersect Omega_g)
L[g,j] = (1/A_g) sum_i a_i lambda_i,j Rhat_i,j^2
lambda_i,j = 1
```

Here A_g is the exact fluid-region area from the existing geometry. The cell edges are the perpendicular bisectors between neighboring sites. Dense samples receive smaller representative areas, isolated samples larger areas, with the exact geometry restricting the cells. This is different from using SDF, inverse-distance loss multipliers, or approximate pi times nearest-neighbor distance squared. There is no second multiplication by the old Jacobian weight.

- Near region: near rectangle minus the actual polygonal airfoil.
- Far region: outer rectangle minus the near rectangle.
- Separate tessellation for each of the four active interior sets: 7,000 near PDE, 6,000 far PDE, 7,000 near initialization, 6,000 far initialization.
- Isotropic coordinate scaling for Qhull, four remote guard sites outside the physical box so real cells are finite, then polygon intersection with the fluid region. Guards cannot win any nearest-site competition inside the domain.
- Exact coincident sites share one cell equally; no random jitter is used.
- Validate positive finite cell weights, domain coverage and float32 conversion. A failure raises an explicit error rather than silently reverting or renormalizing. Clipping is a polygonal computation subject to floating-point tolerance.
- Recalculate only on the first sample of each cached set/epoch (every 1000 training steps), CPU only. Subsequent optimizer steps reuse the same points and weights. The original seed and sampling positions are unchanged.
- Keep the original v3 RegionMeanLoss divisor and all unit pointwise lambdas. The physical area array is replaced once, not multiplied by a second local weighting.

The quadrature integrates constants to the exact polygonal domain area within numerical tolerance. It approximates integrals of varying residuals; it is not exact or necessarily superior to the original stratified Jacobian estimator. Voronoi area depends on the entire active set and is not generally an unbiased Monte Carlo estimate. With highly anisotropic sampling, Euclidean cells can assign a portion of fluid across a solid/hole to the nearest site on its other side; clipping excludes solid area, but does not impose a geodesic visibility criterion. Large isolated cells can still have high influence. No claim is made that this fixes the turbulence collapse.

## 2. Scope and compatibility

Boundary constraints retain the v3 line quadrature: no 2-D volume is assigned to inlet, outlet, wall or top/bottom points. Existing independent diagnostics and gradient norms retain their original Jacobian quadrature, to provide a common, fixed evaluation yardstick against v3. They estimate the same continuous region-normalized functional but are not the exact gradients of a VW training batch. Inferencer point sets are also unchanged. Native training constraint VTPs expose the VW physical weights as area. CPU preview also exports jacobian_area (old weight) and objective_area (VW weight divided by region area).

**RAD remains off.** Active-set Voronoi quadrature and the existing candidate-based HT correction are distinct estimators. Multiplying a newly constructed active-cell area by 1/pi would double-correct sampling density and is not justified. The solver rejects their simultaneous use. For the original v3 RAD-HT algorithm, explicitly select custom.interior_quadrature=jacobian and custom.rad_enabled=true, in a fresh output directory. That is not a VW run. NS comparator stays on the original quadrature.

## 3. Change log

| Category | File / setting / function | v3 | VW version / reason |
|---|---|---|---|
| Geometry | near/far bounds, polygon, growth ratio, first layer, point counts | parent | unchanged |
| Geometry / weights | voronoi_weighting.clipped_voronoi_areas | absent | distance-based, clipped Voronoi area per active site |
| Geometry / weights | voronoi_weighting.region_domain | absent | exact region clipping and area check |
| Weights | apply_interior_quadrature | absent | replace physical area, preserve original input data and dtype |
| Weights | custom.interior_quadrature | absent (Jacobian) | voronoi; jacobian option for matched control |
| Weights | area (four interior caches) | stratified Jacobian | clipped Voronoi |
| Weights | objective normalization | exact region area | unchanged |
| Weights | lambda_weighting | 1 | unchanged |
| Weights | boundary area | line quadrature | unchanged |
| Sampling | CachedGeometry.__init__ | original | new optional interior_quadrature argument |
| Sampling | CachedGeometry._sample | cached Jacobian data | compute VW once per new interior cache; boundary data unchanged |
| Sampling | sampling_setup | original | validate mode and RAD incompatibility, pass quadrature into cache |
| Sampling | sampling_history mode | graded | graded-voronoi |
| Adaptive sampling | RAD/HT algorithm | off by default | off, only compatible with jacobian mode |
| PDE | k/ep freestream scales, factor switches, equations | v3 | unchanged |
| Training | initial seed, network, optimizer, scheduler, initialization blend, all batches | v3 | unchanged |
| Diagnostics | fixed sets / gradient norms | original Jacobian | unchanged for comparison |
| Preview | interior area | Jacobian | VW area + jacobian_area + objective_area |
| Preview | manifest | v3 | record chosen interior and diagnostic quadrature |
| Config | network_dir | parent | network_checkpoint_ke_20c_v3_vw (NS comparator separately named) |
| Dependencies | requirements-vw.txt | absent | SciPy Qhull and Shapely clipping, CPU only |
| Tests | test_voronoi_weighting.py | absent | irregular spacing, holes, duplicates, cache, invalid data |
| Archive | shared tools/archive_training.py | 50k | unchanged |

## 4. Run instructions

From the repository root:

```bash
git fetch origin ke_20c_v3_vw
git switch -c ke_20c_v3_vw origin/ke_20c_v3_vw
cd ke_20c_v3_vw
```

Install additional dependencies only if needed (keep the existing PhysicsNeMo/PyTorch environment):

```bash
conda activate pinnsgk
python -m pip install -r requirements-vw.txt
python -m unittest -v test_voronoi_weighting test_v3 test_v2 test_adaptive_sampling test_graded_sampling
```

CPU preview (no checkpoint/GPU):

```bash
python -u preview_sampling.py --model ke --out preview_vw
```

In ParaView, open preview_vw/all_sampling.vtm. The four interior blocks have area, jacobian_area, objective_area and unit lambda fields. For the default geometry their VW area sums should be approximately 1.519228 (near) and 1638.4 (far); objective_area sums should be approximately 1 in each interior block. Compare another epoch using --epoch 1 --out preview_vw_epoch1.

Server smoke test:

```bash
cd ~/giannakos/PINNs-for-turbulent-aerodynamics/ke_20c_v3_vw
set -o pipefail
python -u ../tools/archive_training.py --interval 10 -- airfoil_ke_corrected.py \
    training.max_steps=20 training.rec_constraint_freq=10 training.rec_inference_freq=10 \
    custom.resample_interval_steps=10 custom.gradient_diagnostics_interval=10 \
    custom.rad_enabled=false network_dir=network_checkpoint_ke_20c_v3_vw_smoke \
    hydra.run.dir=outputs/ke_20c_v3_vw_smoke 2>&1 | tee smoke.log
```

Main run, initially capped at 50k to match archive cadence, with early review during 15–30k transition:

```bash
python -u ../tools/archive_training.py --interval 50000 -- airfoil_ke_corrected.py \
    custom.rad_enabled=false training.max_steps=50000 \
    hydra.run.dir=outputs/ke_20c_v3_vw \
    2>&1 | tee training_vw.log
```

For a matched Jacobian control using this exact code, add custom.interior_quadrature=jacobian, choose a new network_dir and Hydra run directory. Keep all other settings identical. Compare the original v3 and VW with fixed diagnostics, gradient norms, boundary errors, k/epsilon/nu_t/nu and aerodynamic quantities. Do not start a full million-step run before checking the transition. The existing high-Re near-wall limitation, initialization cost, and incomplete restart archive remain unchanged.

## 5. Verification

Five new CPU unit tests passed using SciPy 1.17.0, Shapely 2.1.2 and NumPy 2.3.5. Twenty additional local full-size geometry/quadrature cases passed using the NumPy preview geometry and the original graded sampler: four interior sets at epochs 0,1,16,50,80, 7000/6000 rows. All weights were positive and finite; sums agreed with the respective region area within float32 rounding. Per-set Voronoi CPU calculation took approximately 0.27–1.01 seconds in this test environment, not a server benchmark. This does not constitute a PhysicsNeMo/Warp/CUDA training or convergence test; the training diagnostics above are separate evidence from the server run. No full v3/vw project test suite was run in this local check.

## Flow fields at 200,000 steps

![M18 speed, pressure, turbulent kinetic energy and dissipation at step 200000](fields_200000.png)

**Failure analysis.** The median speed in the off-wall sample reached only 12.0% of the freestream speed. Surface pressure varied by just 3.00e-5 in model units. The extensive low-ε regions above and below the airfoil coincide with a broader failure to recover the outer flow.

The median uses 535 raw near-field points with 0.1 < x/c < 0.9 and 0.10 < |y/c| < 0.25. The maps linearly interpolate near, far and wall samples from the VTP export. Pressure uses a separate scale for each model. The turbulence panels show base-10 logarithms. Outer-edge shapes are sensitive to sparse sampling.

The optimizer step and the near, far and wall diagnostic extrema agree with this export. The 100,000-step comparison below uses the independent history records.

## Training results at 100,000 steps

**The near-field residuals decreased while the far-field viscosity ratio became extreme.** From step 50,000 to 100,000 the near-field continuity RMS fell from 0.002076 to 0.0004918. Over the same interval the largest sampled far-field νₜ/ν rose from 236.5 to 981,492.

### Why this case was run

Does weighting each interior point by its Voronoi cell area preserve turbulence through the transition from the far field to the airfoil? The diagnostic samples probe that transition independently of the training batches. The [annealing variant](../ke_20c_v3_vw_la/README.md#training-results-at-100000-steps) tests a further change to the loss weights.

### What the archive shows

The near and far samples each contain 2,048 fixed diagnostic points. Each other sample contains 512 points. Both runs record `graded-voronoi` at sampling epoch 100. RMS is the unweighted point statistic for the recorded residual. The gradient columns give the L2 norm of each equation's diagnostic loss gradient over network parameters.

| Equation | Near RMS | Far RMS | Near gradient L2 | Far gradient L2 |
| --- | --- | --- | --- | --- |
| Continuity | 0.0004918 | 0.00261 | 0.0001714 | 0.0001023 |
| x-momentum | 0.0003202 | 0.01057 | 0.0001356 | 0.0001629 |
| y-momentum | 6.512e-05 | 0.001452 | 1.263e-05 | 0.0002081 |
| k transport | 6.708e-06 | 0.008701 | 1.479e-06 | 0.009509 |
| ε transport | 1.637e-05 | 0.01081 | 1.203e-06 | 0.2978 |

### Near and far fields

Arithmetic means over sampled points can be sensitive to extreme values. The last column reports the largest sampled viscosity ratio.

| Sample | Mean k | Mean ε | Mean νₜ/ν | Max νₜ/ν |
| --- | --- | --- | --- | --- |
| inlet | 1.5e-06 | 1.216e-07 | 9.995 | 10.04 |
| upstream | 6.383e-07 | 4.568e-08 | 5.012 | 10.21 |
| near | 1.24e-12 | 1.016e-12 | 1.965e-06 | 0.002379 |
| far | 3.358e-07 | 1.649e-08 | 7562 | 9.815e+05 |
| outlet | 7.531e-07 | 7.752e-09 | 9.263e+04 | 9.171e+05 |
| top_bot | 1.5e-06 | 1.215e-07 | 9.999 | 10.03 |

### Boundary residuals

RMS values use the recorded boundary targets. The inlet and outer-edge turbulence errors are relative to the prescribed freestream values.

| Sample | u | v | Relative k | Relative ε |
| --- | --- | --- | --- | --- |
| inlet | 1.236e-05 | 1.575e-05 | 0.000128 | 0.0006766 |
| top_bot | 1.221e-05 | 2.893e-05 | 0.0001139 | 0.0003921 |

At the airfoil, the RMS no-slip residuals are 0.000258 for u and 9.213e-05 for v. The outlet pressure RMS is 1.878e-06.

### Interpretation

The inlet and outer edges reproduce a mean νₜ/ν close to 10. Near the airfoil, mean k and ε both approach the 1e-12 floor. Even the largest sampled near-field νₜ/ν stays below 0.0024. The small transport residuals are compatible with a nearly inactive turbulence closure there.

In the far field the ε loss gradient norm is about 31 times that of k and over 1,400 times the largest momentum gradient norm. The far-field viscosity peak was already 868,545 at step 90,000. The large value at 100,000 is therefore part of a pattern spanning at least two observations. These measurements alone cannot isolate the effect of Voronoi weighting.

### Surface and force comparisons

The wall residuals measure the no-slip condition. Computing pressure and friction coefficients, integrated lift and drag, or net mass flux requires spatial data at the same step. The supplied archive has no field export tied to step 100,000. Later or unversioned fields are excluded from this comparison.

### Source and reproducibility

In `network_checkpoint_ke_20c_v3_vw.zip`, select exactly `step == 100000` from `diagnostics_history.jsonl`, `gradient_history.jsonl` and `sampling_history.jsonl`. The diagnostic history extends to 200,000. Read `groups.*.residuals.*.rms`, `groups.*.fields.*.{mean,max}` and `regions.*.equations.*.l2`. Values are rounded after calculation.

## 6. Sources

- [SciPy spatial.Voronoi](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.Voronoi.html): Qhull Voronoi cells, vertex and region representation.
- [Shapely intersection](https://shapely.readthedocs.io/en/stable/reference/shapely.intersection.html): polygon clipping.
- [Voronoi weights as approximate quadrature](https://arxiv.org/abs/1903.10206), Definition 3.5: cell areas as integration weights. The present implementation is an engineering extension to the specific 2-D airfoil domain; no proof of PINN convergence is inferred from this source.
- [v3 methodology and references](../k_e_noslip_20c_v3/README.md).
