# k-epsilon no-slip 20c v3 — region means, PDE scaling and gradient diagnostics

[Training results at 100,000 steps](#training-results-at-100000-steps)

Based on [v2](../k_e_noslip_20c_v2/README.md), commit `da0460a376d874d770ce00a800e2e58e565719a3`. This is an experimental troubleshooting run after the v2 near-field turbulence collapse around 16–17k steps. **Standard high-Re k–epsilon remains physically limited at the no-slip wall.** No new low-Re model, positivity transformation, optimizer or adaptive loss algorithm is introduced. RAD is disabled by default.

## 1. Motivation from v2

The supplied v2 training diagnostics show mean near-field nu_t/nu falling from approximately 9.84 at 15k to 3.17 at 17k, 0.000148 at 50k and 1.34e-6 at 86k. These are pointwise means on fixed diagnostic samples, not volume integrals. The v2 geometry log reports near area 1.51922834 and far area 1638.4 (ratio approximately 1078.44). Smaller global loss alone did not signify a better turbulence solution. The temporal association with initialization decay is evidence, not proof of a unique causal mechanism.

## 2. Region-normalized objective

For each of the four k-epsilon interior constraints (near/far initialization and near/far PDE), replace the original L2 integral by:

```text
L[g,j] = (1/A_g) sum_i a_i lambda[g,j,i] (prediction_i - target_i)^2
A_g = exact area of the corresponding fluid region
lambda[g,j,i] = 1
```

RegionMeanLoss subclasses NVIDIA's PointwiseLossNorm and divides the scalar returned for each equation by the **fixed physical measure**. It does not modify the geometry, area arrays, cache, sampling probability or HT correction. The denominator is NOT the realized sum of sampled areas; that would be a ratio estimator and would change RAD-HT's conditional unbiasedness. The reference measures come from the actual mesh near/far region properties, not hardcoded constants.

The two regional means are summed, not multiplied by their areas again. With identical mean-square residuals the two regions have equal contributions, whereas previously far was ~1078 times larger. This is a deliberate change in the objective, not a bug fix in the quadrature. Both initialization regions are normalized to prevent geometry size from dominating the initialization phase.

**Boundary losses are deliberately unchanged from v2**, including their physical line integration and normalized turbulence residuals. Changing the interior objective therefore also changes the relative BC/interior balance; monitor gradient magnitudes and BC errors. Boundary length normalization is not silently added. All spatial lambda arrays remain exactly 1. In the CPU preview, physical area is preserved and objective_area=area/A_g is exported separately for interior constraints. Native training VTPs still contain the physical area and unit lambdas; use the documented divisor to reconstruct training losses.

## 3. PDE reference scales

The governing symbolic PDEs are byte-identical to v2. The only change is the reference values supplied to their constructor:

| PDE | v2 divisor | v3 divisor |
|---|---|---|
| Continuity | U/c | unchanged |
| x,y momentum | U²/c | unchanged |
| k transport | 1e-3 U/c | k_inf U/c |
| epsilon transport | 1e-2 U/c | ep_inf U/c |

Here U=1, c=1, I=0.001, R_T=10, nu=Uc/Re, C_mu=0.09.
k_inf=1.5(UI)² and ep_inf=C_mu k_inf²/(R_T nu).
At Re=6e6 the references are k_inf=1.5e-6, ep_inf=1.215e-7.

Relative to v2, the normalized k residual is multiplied by ~666.67 and the epsilon residual by ~82304.53; their squared losses are multiplied by ~4.44e5 and ~6.77e9, respectively, before the new area normalization. This is a **large, explicit scaling experiment**. The freestream convective reference is physically dimensionally consistent, but not a proven optimal scale for the boundary layer. Large near-wall residuals or gradients may require a less aggressive scale. The positive softplus output scales stay 1e-3 and 1e-2 independently. No floor change, no epsilon wall BC, no new physics.

The config exposes pde_reference_mode=freestream (default) or v2, and pde_k_ref_factor / pde_ep_ref_factor (positive factors multiplying the selected reference). Increasing a factor lowers the associated normalized residual and gradient magnitude. For example, factors 10 and 100 attenuate the v3 squared terms by 100 and 10000; this is a possible follow-up sensitivity run, not the default. Do not compare normalized turbulence residuals across v2/v3 without undoing their normalization; physical residual = normalized residual times the relevant reference divisor.

RAD uses exactly the same normalized PDE residuals if enabled later; hence its score changes consistently with PDE scaling. Its fixed point budget, HT correction, warm-up, sampling schedule, geometric proposal and exponent/floor remain unchanged.

## 4. Gradient diagnostics (read-only)

Every 1000 steps (at the existing inference callback), evaluate the five PDE equations on the same fixed independent 2048-point near and far sets already used by v2. Use 128-point chunks, full precision and spatial AD; the parameter-gradient calculation differentiates the squared PDE residual through spatial derivatives. For each region/equation compute:

```text
g[g,j] = sum_chunks grad_theta(L[g,j,chunk])
norm[g,j] = ||g[g,j]||_2
norm_combined[j] = ||g[near,j] + g[far,j]||_2
```

The norm is taken **after** vector accumulation, not by adding chunk norms. Parameters are deduplicated by identity across the two live graphs; missing gradients are treated as zeros. CPU float64 accumulation limits persistent GPU memory. Also report parameter RMS, number of connected parameters, nonfinite flags and the norm multiplied by the existing physics-phase weight. Parameter gradients are computed with torch.autograd.grad, not backward(); no optimizer update, automatic loss reweighting, or .grad mutation. These are **fixed diagnostic-set estimates of the per-equation objective gradients**, not exact gradients on the current training batch, not Adam updates, not BC/init gradient norms. Do not infer imbalance with BC/initialization from these alone. Current training retains the original tanh aggregator.

Outputs:
- gradient_history.jsonl (all records; region and combined)
- inferencers/gradient_norms_latest.csv (latest 15 rows, 5 equations x 3 groups; automatically captured in the existing 50k archive at matching events)
- existing diagnostics_history.jsonl and field inferencers (unchanged)
- log line [gradient step ...].

Gradient diagnostics use the real constraint graphs and require the fixed diagnostic NPZs, full precision, single-process training and a diagnostic interval that is a multiple of rec_inference_freq. Extra gradient computations and CPU transfers increase runtime/host memory; chunk size is tunable and GPU peak must be checked. For disabling only the diagnostic use custom.gradient_diagnostics_enabled=false; this does not change the training objective. Do not use this flag for the primary troubleshooting run unless diagnosing an integration or memory problem.

## 5. Changes relative to v2

| Category | File / setting or function | v2 | v3 / reason |
|---|---|---|---|
| Geometry | near/far regions, TMR polygon, 20c bounds, graded mesh | v2 | unchanged |
| Weights | lambda_weighting | 1 everywhere | unchanged |
| Weights | region_loss.RegionMeanLoss | absent | original L2 integral divided by exact region measure |
| Weights | normalize_interior_by_area | absent | true, four k-e interior constraints only |
| Weights | normalization.region_measure | absent | exact mesh area or 1 for v2 integral control |
| Weights | area / HT weights | physical | unchanged |
| Weights | BC and initialization time blend | v2 | unchanged BC integration and tanh schedule; initialization spatial means now normalized |
| PDE | custom_k_ep_corrected.py | v2 | byte-identical |
| PDE | normalization.reference_scales | hardcoded in entrypoint | configurable positive reference scales |
| PDE | pde_reference_mode | absent | freestream (alternative v2) |
| PDE | pde_k_ref_factor / pde_ep_ref_factor | absent | 1 / 1 |
| PDE | k_ref / ep_ref at Re=6e6 | 1e-3 / 1e-2 | 1.5e-6 / 1.215e-7 |
| Output | softplus scales/offsets, positivity floor | v2 | unchanged |
| Adaptive sampling | RAD settings and algorithm | disabled by default | unchanged; no new adaptive loss weights |
| Diagnostics | gradient_diagnostics_enabled | absent | true |
| Diagnostics | gradient_diagnostics_interval | absent | 1000 |
| Diagnostics | gradient_batch_size | absent | 128 |
| Functions | parameter_union | absent | deduplicate live graph parameters |
| Functions | accumulate_equation_gradients | absent | chunked AD, sum parameter gradients before norm |
| Functions | vector_norm / phase_weight | absent | norm, RMS, nonfinite flags, original phase factor |
| Functions | record_gradient_norms | absent | JSONL/CSV/logging |
| Functions | solver.record_inferencers | v2 diagnostics/refresh | add gradient diagnostics before cache refresh |
| Functions | solver.last_gradient | absent | avoid duplicate same-step record |
| Preview | preview_sampling.py | v2 | physical area + objective_area; reference/divisor metadata |
| Config | network_dir | v2 directory | fresh v3 graded directory |
| Config | optimizer, scheduler, batches, architecture, seed, max_steps | v2 | unchanged |
| Tests | test_v3.py | absent | scale, measure, AD chunk equivalence, phase, AST wiring |
| Archive | tools/archive_training.py | 50k field snapshots | unchanged, includes latest gradient CSV from inferencers |

NS comparator is retained with a separate output directory. It does not use v3 k-epsilon region normalization or gradient diagnostics. Do not mistake its results for a matched area-normalized NS control. Existing versions and shared archive tool are untouched.

## 6. Run instructions

Use a fresh checkpoint directory; do not resume v2 weights for the main experiment. From the repository root:

```bash
git fetch origin k_e_noslip_20c_v3
git switch -c k_e_noslip_20c_v3 origin/k_e_noslip_20c_v3
cd k_e_noslip_20c_v3
```

CPU preview (numpy and pyyaml):

```bash
python -u preview_sampling.py --model ke --out preview_v3
```

Open preview_v3/all_sampling.vtm. Verify physical area, objective_area, unit lambdas and manifest.json. The preview does not need checkpoint or GPU.

Server preflight:

```bash
conda activate pinnsgk
cd ~/giannakos/PINNs-for-turbulent-aerodynamics/k_e_noslip_20c_v3
set -o pipefail
python -m unittest -v test_v3 test_v2 test_adaptive_sampling test_graded_sampling
python preflight_geometry.py --device cpu
python -u ../tools/archive_training.py --interval 10 -- airfoil_ke_corrected.py \
    training.max_steps=20 training.rec_constraint_freq=10 training.rec_inference_freq=10 \
    custom.resample_interval_steps=10 custom.gradient_diagnostics_interval=10 \
    custom.rad_enabled=false network_dir=network_checkpoint_ke_20c_v3_smoke \
    2>&1 | tee smoke.log
```

Verify step 0/10/20 gradient records, finite gradient metrics and archive CSV. If needed reduce gradient_batch_size to 64, keeping all training batches unchanged. A smoke run does not establish convergence.

**Main control: cap the initial run at 50k and evaluate at 30k–40k** (existing config max_steps remains 1e6 to preserve the baseline; explicit override limits this experiment). The 50k cap aligns with the archive schedule. If diagnostics warrant stopping sooner, copy the latest checkpoint and outputs separately; the archive only runs at multiples of 50k.

```bash
python -u ../tools/archive_training.py --interval 50000 -- airfoil_ke_corrected.py \
    custom.rad_enabled=false training.max_steps=50000 \
    hydra.run.dir=outputs/ke_20c_v3_control \
    2>&1 | tee training_graded.log
```

To resume only if diagnostics justify it, rerun with the original same Hydra output directory (Hydra job paths can change with overrides; check the actual restore path in training.log). Prefer explicitly pinning hydra.run.dir and hydra.job.chdir on the first run, or reuse the resolved checkpoint path and confirm optimizer restoration. Never overwrite archived snapshots.

If v3 fails, isolate changes using independent fresh runs (same seed):
- region means only: custom.pde_reference_mode=v2
- reference scales only: custom.normalize_interior_by_area=false
- v2 objective control: both overrides together (gradient diagnostics still on)
- intermediate reference factors if gradients show severe stiffness.

Use unique network_dir values for each variant. Only start the optional RAD comparison once control is physically credible:
```bash
python -u ../tools/archive_training.py --interval 50000 -- airfoil_ke_corrected.py \
    custom.rad_enabled=true network_dir=network_checkpoint_ke_20c_v3_rad \
    2>&1 | tee training_rad.log
```

Do not infer a fully reproducible restart from the archive tool; it stores constraints/inferencers, not complete optimizer/adaptive cache state. Initialization graphs still execute with a near-zero aggregator coefficient. No changes were made to the framework's training loop.

## Flow fields at 142,000 steps

![M17 speed, pressure, turbulent kinetic energy and dissipation at step 142000](fields_142000.png)

**Failure analysis.** The low-speed band extends upstream of the leading edge and well beyond the wall. The median speed in the off-wall sample was only 6.55% of the freestream speed. Surface pressure varied by just 1.08e-4 in model units, leaving little evidence of a leading-edge pressure rise.

The median uses 535 raw near-field points with 0.1 < x/c < 0.9 and 0.10 < |y/c| < 0.25. The maps linearly interpolate near, far and wall samples from the VTP export. Pressure uses a separate scale for each model. The turbulence panels show base-10 logarithms. Outer-edge shapes are sensitive to sparse sampling.

The optimizer step and the near, far and wall diagnostic extrema agree with this export. The 100,000-step comparison below uses the independent history records.

## Training results at 100,000 steps

**The near-field continuity error decreased, but turbulent transport remained weak near the airfoil.** At 100,000 steps the mean near-field k was 6.459e-12, about 4.3 millionths of its inlet mean. The largest sampled near-field νₜ/ν was only 0.003082. In the far field the same ratio reached 823,780.

### Training history

| Step | Near continuity RMS | Near mean k | Far max νₜ/ν | Far ε equation RMS |
|---|---|---|---|---|
| 10,000 | 0.0004056 | 1.5e-06 | 10.01 | 0.1556 |
| 25,000 | 0.07813 | 6.398e-08 | 48.64 | 0.07394 |
| 50,000 (first) | 0.002129 | 7.392e-11 | 6.347e+05 | 0.0122 |
| 50,000 (second) | 0.002182 | 7.396e-11 | 6.655e+05 | 0.01149 |
| 75,000 | 0.001064 | 5.138e-12 | 7.444e+05 | 0.009443 |
| 90,000 | 0.0009661 | 4.669e-12 | 7.265e+05 | 0.008395 |
| 100,000 | 0.000732 | 6.459e-12 | 8.238e+05 | 0.01145 |

Both records at 50,000 are shown in file order. Relative to either record, near-field continuity RMS fell by about two thirds by 100,000. Far-field ε transport RMS increased between 90,000 and 100,000, so the two regions did not improve together.

### Equation diagnostics at 100,000 steps

The near and far samples each contain 2,048 fixed diagnostic points. Each other sample contains 512 points. RMS is the unweighted point statistic. Gradient L2 is the norm of the corresponding diagnostic loss gradient over network parameters.

| Equation | Near RMS | Far RMS | Near gradient L2 | Far gradient L2 |
| --- | --- | --- | --- | --- |
| Continuity | 0.000732 | 0.002475 | 0.0001433 | 0.0001026 |
| x-momentum | 0.0002661 | 0.00994 | 0.0001471 | 0.0002993 |
| y-momentum | 6.702e-05 | 0.00138 | 8.537e-06 | 0.0001793 |
| k transport | 1.748e-05 | 0.007782 | 5.84e-06 | 0.01208 |
| ε transport | 3.783e-05 | 0.01145 | 5.29e-05 | 0.233 |

### Near and far fields

Arithmetic means over sampled points can be sensitive to extreme values. The last column reports the largest sampled viscosity ratio.

| Sample | Mean k | Mean ε | Mean νₜ/ν | Max νₜ/ν |
| --- | --- | --- | --- | --- |
| inlet | 1.5e-06 | 1.216e-07 | 9.988 | 10.08 |
| upstream | 5.929e-07 | 4.452e-08 | 4.428 | 10.08 |
| near | 6.459e-12 | 4.068e-12 | 6.717e-06 | 0.003082 |
| far | 3.348e-07 | 1.655e-08 | 2660 | 8.238e+05 |
| outlet | 6.405e-07 | 8.654e-09 | 3483 | 4.325e+04 |
| top_bot | 1.5e-06 | 1.215e-07 | 10 | 10.06 |

### Boundary residuals

RMS values use the recorded boundary targets. The inlet and outer-edge turbulence errors are relative to the prescribed freestream values.

| Sample | u | v | Relative k | Relative ε |
| --- | --- | --- | --- | --- |
| inlet | 2.04e-05 | 2.202e-05 | 0.0002349 | 0.001171 |
| top_bot | 1.712e-05 | 3.291e-05 | 0.0002207 | 0.0006913 |

At the airfoil, the RMS no-slip residuals are 0.0001918 for u and 0.000118 for v. The outlet pressure RMS is 1.517e-06.

### Interpretation

The inlet and top/bottom mean viscosity ratios are close to 10. Downstream, the outlet mean is 3,483 and the far-field mean is 2,660. The far-field ε gradient norm is about 19 times the k gradient norm and about 780 times the largest momentum gradient norm in that region. The gradients show a pronounced imbalance at this step. They do not establish its cause.

### Matched comparison at 100,000 steps

| Diagnostic | M17 · graded | M18 · Voronoi | M19 · Voronoi + annealing |
|---|---|---|---|
| Near continuity RMS | 0.000732 | 0.0004918 | 0.0001113 |
| Near x-momentum RMS | 0.0002661 | 0.0003202 | 0.0001545 |
| Near mean k | 6.459e-12 | 1.240e-12 | 1.198e-12 |
| Far max νₜ/ν | 823,780 | 981,492 | 18.30 |
| Wall u RMS | 0.0001918 | 0.0002580 | 0.002225 |

[M18](../ke_20c_v3_vw/README.md) reduces near-field continuity RMS by 32.8% relative to M17, while x-momentum RMS rises by 20.3%. [M19](../ke_20c_v3_vw_la/README.md) has the smallest near-field continuity residual and far-field viscosity peak, but its streamwise wall error is about 11.6 times that of M17. All three have near-field mean k below 1e-11.

### Evidence and limits

In `network_checkpoint_ke_20c_v3_graded.zip`, each of `diagnostics_history.jsonl`, `gradient_history.jsonl` and `sampling_history.jsonl` has exactly one record with `step == 100000`. The sampler reports epoch 100 and mode `graded`. The tables use the recorded residual RMS, field means and maxima, and per-equation gradient L2 norms.

The optimizer checkpoint records step 142,000. The k, ε and νₜ/ν maxima in the near, far and wall VTP files match the 142,000-step diagnostics and differ from those at 100,000. There is no separate spatial export for step 100,000 in this archive. Pressure, skin friction, lift, drag and net mass flux cannot be inferred from these summary statistics.

## 7. Evaluation and sources

Inspect 10k, 15k, 17k, 20k, 30k and 40k diagnostics: near/far k, ep, nu_t/nu, upstream profile, normalized BC errors, physical PDE residuals, per-equation parameter-gradient magnitudes, Cp/Cf/Cd/Cl and velocity/pressure fields. A low turbulence residual with collapsed k is not enough. Compare gradient norms before and during initialization transition; this is diagnostic, not proof that matching norms ensures correct RANS. If BC errors deteriorate or PDE gradient norms are dominated by epsilon, review reference factors and boundary/interior relative weights rather than adding arbitrary turbulence floors. The high-Re wall inconsistency remains unresolved.

- [PhysicsNeMo Sym constraints](https://docs.nvidia.com/physicsnemo/25.08/physicsnemo-sym/user_guide/features/constraints.html) and [loss source](https://docs.nvidia.com/physicsnemo/26.03/_modules/physicsnemo/sym/loss/loss.html): original pointwise integral and loss interface. Exact installed version requires smoke test.
- Wang, Teng & Perdikaris, [Understanding and mitigating gradient flow pathologies in physics-informed neural networks](https://arxiv.org/abs/2001.04536). Motivates inspecting gradients; does not validate our chosen reference factors.
- [PyTorch autograd.grad](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html).
- Wu et al. (2023), [CMAME 403, 115671](https://doi.org/10.1016/j.cma.2022.115671). RAD inspiration; parent uses HT.
- [v2 methodology and sources](../k_e_noslip_20c_v2/README.md) and [original RAD-HT implementation](../k_e_noslip_20c/README.md).
- [NASA NACA0012 benchmark](https://turbmodels.larc.nasa.gov/naca0012_val.html).

## 8. Local isolated CPU verification

The three new core modules (normalization.py, region_loss.py, gradient_diagnostics.py) were copied into the test runtime and matched their Git blob hashes exactly. On CPU, reference validation, exact region measures, second-order spatial AD followed by parameter gradients, chunk/full-batch equivalence, shared parameter deduplication, combined-region gradient norms, existing .grad preservation, phase factors, nonfinite detection and the 15-row JSONL/CSV export passed on a synthetic torch model with a native-format NPZ reader stand-in. RegionMeanLoss loss/gradient scaling and unchanged area passed against a minimal stand-in for the documented PointwiseLossNorm interface. These tests are isolated, not the full project suite; the real PhysicsNeMo library was unavailable locally. No full PhysicsNeMo/Warp/CUDA training, new convergence, actual RAD refresh or installed-framework gradient integration result is claimed. Run the server preflight/smoke before production.
