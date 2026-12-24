# External aerodynamics PINN — constant λ + graded RAD-HT

**Status:** implementation and local CPU regression tests completed; full NVIDIA PhysicsNeMo-Sym/Warp server integration and convergence validation remain to be performed. This is a new experimental branch of the supplied `k_e_noslip_v2_20c` scripts, not a validated turbulence model or a CFD mesh-convergence result. The same sampling implementation is also wired into `airfoil_ns.py`.

## 1. Purpose and design decisions

- Remove all spatially varying pointwise loss multipliers, setting `lambda_weighting=1.0` explicitly for every boundary, initialization and PDE residual in both entrypoints.
- Keep the original NACA TMR polygon, near/far domains, geometry grading, PDE equations, boundary targets, network architectures, inlet turbulence values, initialization schedule and optimizer/scheduler settings.
- Replace rather than append the PDE collocation batch periodically, using live residuals after the initialization phase. Keep the existing per-region batch sizes unless explicitly overridden. No CFD solution or CFD mesh file is required.
- Keep the physical Jacobian quadrature instead of silently turning the geometric point distribution into an unweighted residual objective. The method is a **RAD-inspired, fixed-size, unequal-probability sampling design with Horvitz–Thompson (HT) correction** (RAD-HT), not a verbatim copy of the Wu et al. algorithm.

## 2. Why the SDF weighting was misleading

The supplied near-field SDF is `min(d_airfoil, y-ymin, ymax-y)`; the y limits are sampling-region boundaries, not physical walls. The old lambda `2*max(sdf,0)` tends to zero both at the airfoil and at those artificial horizontal interfaces. It can therefore rise and fall with y even where the fluid remains continuous. This run sets all pointwise λ to one, including the near-field momentum and turbulence equations. SDF values and gradients remain available for geometric diagnosis only; they are not modified or used as loss multipliers.

For the original quadratic PhysicsNeMo pointwise loss, with target residual zero:

```text
L_j ≈ sum_i area_i * lambda_j(x_i) * R_j(x_i)^2
lambda_j(x_i) = 1
```

The `area` column is a spatial quadrature factor, **not** `lambda_weighting`. It is not set to one. The custom loss aggregator also retains its original time-dependent initialization/physics blend (and any aggregator weights already defined in your actual YAML). In particular `decay_weight = (tanh((20000-step)*0.0005)+1)/2`. Unit pointwise λ does not mean equal contributions from every residual, every point or every training phase. The existing nondimensional residual reference scales are unchanged.

Removing the SDF damping makes the standard high-Re k–ε residuals active close to the no-slip wall. The closure is not a low-Re model and this may expose near-wall stiffness or nonphysical k/ε fields. It is an experiment, not evidence that the high-Re closure is valid at y+ ≈ 0.5. Monitor Cf, Cp, drag, continuity and turbulence fields.

## 3. Literature assessment

Wu, Zhu, Tan, Kartha and Lu (2023), CMAME 403, 115671 [1], propose RAD and RAR-D and report more than 6,000 PINN simulations. Their RAD redistributes a fixed residual-point budget, while RAR-D progressively adds points up to a chosen final budget. The paper's example update periods include 1,000 (diffusion and KdV) and 2,000 (Allen–Cahn) iterations; the wave benchmark also uses L-BFGS after warm-up. Random-R can benefit from much shorter periods in some examples. The optimal period depends on the problem, optimizer and sample count. The paper does not establish a universal 1,000–2,000 optimum for turbulent external aerodynamics.

Celaya, Fuentes and Riviere (2025) [2] study QR-DEIM and QR-DEIM-R, with snapshot periods of 500, 1,000 and 2,000 for 1D wave benchmarks; they also discuss candidate residual evaluation overhead. This supports testing such periods, not asserting that 1,000 is provably optimal for RAD/RANS. The cited OpenReview spectral-bias item [3] could not be independently inspected (browser verification); no claim from it is used as a design premise. The extra IEEE and ACS links in the prompt were not required to establish the method and were not independently validated.

The 229,000 CFD-cell count is the user's reference, not a PINN resolution theorem. CFD cells are a discretization of conservation equations, whereas collocation points evaluate continuous network residuals. There is no numerical equivalence between those counts and no guarantee of CFD-level accuracy from RAD.

## 4. Algorithm and quadrature

At each update, sample a new geometrically graded candidate pool independently in the near and far regions. For default sizes 7,000/6,000, the 229,000 candidates are split into 123,307 near and 105,693 far. These are candidate coordinates in CPU memory, not 229,000 CFD cells or simultaneous GPU graph points. The existing sampler samples stratified virtual cells with physical Jacobian weights `a_i` (already divided by the candidate count). No geometric cell grid is transferred to the GPU.

1. Train on the initial graded collocation cache, with fresh geometric samples every 1,000 steps. Keep BC and initialization caches on the original geometric update rule throughout.
2. Start RAD on the first scheduled update at or beyond `rad_start_step`. For k–ε use 30,000, when the original initialization weight is approximately 4.54e-5. For NS use 10,000 (engineering starting choice). This allows the residuals to become informative before ranking.
3. Evaluate the live PDE graph for each candidate chunk (512 points by default), in the graph's device. Use spatial AD, including second derivatives; no optimizer step or parameter-gradient backward pass is made during scoring. Detach scores and transfer them to CPU. Do not use `torch.no_grad()` or inference mode for PDE scoring.
4. For each region use the RMS of the existing nondimensional PDE residuals: `r_i = sqrt(mean_j R_j(x_i)^2)`. In k–ε these are continuity, momentum x/y, k and ε transport; in NS the first three. No additional loss weighting or dynamic equation balancing is applied. Existing normalization can still cause one residual to dominate; inspect residual histories.
5. Form the Wu-style priority `w_i = r_i^p / mean(r^p) + c`, default `p=1, c=1`; use equal weights if all residuals vanish. The positive floor retains nonzero coverage. Numerical implementation scales by the largest residual before exponentiation, which cancels in the ratio.
6. Unlike independent draws with replacement, use randomized-order systematic probability-proportional-to-size sampling to get exactly N distinct candidate **indices**. Define inclusion probabilities `pi_i = min(1, a*w_i)`, where the scalar `a` is solved so `sum(pi_i)=N`. Randomly permute the pool, form cumulative probabilities, then select positions `U + j`, `j=0,...,N-1`, with `U~Uniform[0,1)`. Because `pi_i <= 1`, each candidate can be selected at most once. Float32 coordinate rounding can still produce geometrically coincident coordinates.
7. Set selected quadrature weight `area_i = original_candidate_area_i / pi_i`. Conditional on the pool, `E[sum_selected area_i f(x_i)] = sum_pool original_candidate_area_i f(x_i)`. The HT correction [4] maintains the original physical-integral objective in expectation; unlike an uncorrected RAD loss, the high-residual regions are not intentionally upweighted in that expectation. The purpose is to allocate evaluations/possibly reduce quadrature variance, not to change λ. The finite realized loss and variance still change. When probabilities are uniform, selected weights are the candidate weights scaled by M/N. No arbitrary normalization, clipping or area overwrite is applied.
8. Prepare both new interior sets, reset all caches to the new epoch, and insert the selected interior batches in the original `CachedGeometry` cache. The existing continuous dataloader requests them on the next batch; neither point budget grows. `num_workers=0` and `cuda_graphs=false` remain mandatory. Keep the current inference scheduling hook; refresh occurs after `record_inferencers(step)`, not before the inference dump. The existing framework's inference schedule and refresh schedule must match.
9. Record statistics and the latest adaptive samples (`sampling_history.jsonl`, `rad_latest/*.vtp`, `rad_latest/*.npz`, `rad_latest/step.json`). `rad_latest` shows selected sample positions, corrected areas and unit lambdas; it does not contain predicted PDE fields. Previous refresh samples are overwritten. Exact adaptive cache state is not checkpointed, so resumed runs are not bitwise reproducible and initially use geometric points until the next eligible refresh. Nonfinite candidate residuals abort with an explicit error; there is no silent fallback to a different experiment.

### Why not plain RAD or RAR-D?

Uncorrected residual-biased sampling changes the expected PDE integral when coupled with this existing graded quadrature. RAD-HT is chosen to keep the objective comparable to the λ=1 graded control while moving evaluations into difficult locations. It is not guaranteed to beat plain RAD, and no new training results are claimed. RAR-D can also respect a final point cap, but a growing batch is not wanted for this run. Compare controls rather than assuming RAD-HT is better.

## 5. Point budget and memory

| Constraint group | k–ε points per step (original defaults) | NS points per step |
|---|---:|---:|
| Inlet | 640 | 640 |
| Outlet | 640 | 640 |
| Top/bottom | 640 | 640 |
| Airfoil | 512 | 512 |
| Near PDE | 7,000 | 7,000 |
| Far PDE | 6,000 | 6,000 |
| Near initialization | 7,000 | — |
| Far initialization | 6,000 | — |
| **PDE total** | **13,000** | **13,000** |
| **All constraints** | **28,432** | **15,432** |

The initialization constraints are still constructed and evaluated separately even when their aggregator weight is almost zero. The 14k default guard limits the **PDE** sum, not the total number of all constraint rows or bytes of VRAM. The actual peak VRAM depends on architecture, AD graph, precision and retained training tensors. Candidate scoring has a maximum chunk of 512, but the original training buffers can still be resident. Inferencer evaluation batch size is limited to 1,024; its total sample count is unchanged. No guarantee of peak memory without testing your exact GPU/environment. The `rad_total_budget` optional guard checks the sum of all configured constraint rows (not a VRAM profiler).

If 14,000 means the absolute total number of all training constraint rows, use 3,100 near and 2,600 far for k–ε (13,832 total with the listed boundary sizes). This is a separate configuration choice and reduces the PDE budget to 5,700. Do not claim 13k PDE samples and <=14k total at the same time with the original constraints. A further possible redesign is phase-exclusive initialization or sequential backward/gradient accumulation, which is not performed here because it changes training/aggregation behavior.

## 6. Change log — all new/modified settings and functions

### Geometry and physical model

| File / setting | Before | After | Reason |
|---|---|---|---|
| `AirfoilInChannel(..., device)` in both entrypoints | Auto CUDA if available | `device="cpu"` | Keep Warp polygon/SDF evaluation and candidate geometry off GPU |
| Near bounds | (-0.32, 1.28, -0.5, 0.5) | Unchanged | Preserve existing near/far partition |
| `farfield_chords`, `airfoil_resolution`, `sampling_growth_ratio`, `sampling_target_y_plus` | Actual YAML | Unchanged | Preserve geometric grading; defaults in tests are 20, 501, 1.15, 0.5 |
| `graded_sampling.py`, `custom_airfoil_geometry.py`, `custom_k_ep_corrected.py` | Supplied version | Byte-identical | No geometric or physical-model rewrite |
| No-slip, turbulence positivity, freestream inputs, PDE normalizations, architectures | Supplied version | Unchanged | Isolate sampling/pointwise weight changes |

### Weights

| File / variable | Before | After | Reason |
|---|---|---|---|
| `interior_near_field.lambda_weighting.continuity` | 2 max(SDF,0) | 1 | No artificial interface damping |
| `interior_near_field.lambda_weighting.momentum_x` | Same | 1 | Same |
| `interior_near_field.lambda_weighting.momentum_y` | Same | 1 | Same |
| `interior_near_field.lambda_weighting.k_equation` (k–ε) | Same | 1 | Same |
| `interior_near_field.lambda_weighting.ep_equation` (k–ε) | Same | 1 | Same |
| All other `lambda_weighting` entries | Implicit framework default 1 | Explicit 1 for every target key | Make unit lambda auditable |
| `Max` import | Imported for SDF lambda | Removed | No longer used |
| `area` in geometric caches | Jacobian / sample count | Unchanged | Physical quadrature |
| `area` in RAD-selected PDE cache | Not applicable | Candidate area / inclusion probability | Preserve integral in expectation |
| `custom_aggregator.py` / `decay_weight` | Original | Byte-identical | Preserve initialization/physics transition |

### Adaptive sampling and config

The user-supplied 20c `conf/config.yaml`, `conf/config_ns.yaml` and `conf/loss/custom-aggregator.yaml` are now included. RAD settings below are explicit in both YAMLs, matching the existing solver defaults. The original optimizer, scheduler, architecture, geometry, seed, batch sizes, training length and loss aggregator are preserved.

| Config key | Before | New default / setting | Reason |
|---|---|---|---|
| `custom.rad_enabled` | Absent | true | Switch RAD-HT on; false gives graded λ=1 control |
| `custom.rad_start_step` | Absent | 30000 (k–ε); 10000 (NS) | Warm-up before residual ranking |
| `custom.rad_candidate_points` | Absent | 229000 | User's reference scale, adjustable; CPU candidate storage |
| `custom.rad_score_batch_size` | Absent | 512 | Limit scoring graph size |
| `custom.rad_exponent` | Absent | 1.0 | Wu-style priority starting value |
| `custom.rad_floor` | Absent | 1.0 | Retain exploration |
| `custom.rad_pde_budget` | Absent | 14000 | Guard active PDE row count |
| `custom.rad_total_budget` | Absent | 0 (guard off) | Optional strict all-constraint row count guard |
| `custom.inference_batch_size` | Absent | 1024 | Chunk inference; keep 20k sample points per region |
| `custom.resample_interval_steps` | 1000 in supplied test expectation | 1000 recommended; read actual YAML | Control sampling frequency |
| `training.rec_inference_freq` | 1000 in supplied test expectation | Must equal resample interval | Preserve existing solver callback schedule |
| `batch_size.*` | Actual YAML | Unchanged by default | No unrequested budget changes |
| `cuda_graphs` | Must be false | Same | Dynamic cache compatibility |
| `num_workers` / `fixed_dataset` | 0 / false | Same | No background prefetch or fixed dataset blocking refresh |
| Learning rate, scheduler, max_steps, optimizer, loss aggregator | 1e-4; 0.95 per 8000; 1,000,000; Adam; custom-aggregator (k–ε) / sum (NS) | Unchanged | No unrelated tuning |
| `network_dir` (k–ε) | `network_checkpoint_ke_noslip_v2_20c` | `network_checkpoint_ke_noslip_20c_lambda1_rad` | Isolate new checkpoints from baseline |
| `network_dir` (NS) | `network_checkpoint_ns_v2_20c` | `network_checkpoint_ns_20c_lambda1_rad` | Isolate new checkpoints from baseline |

### Functions and outputs

| File / function or variable | Change | Reason |
|---|---|---|
| `adaptive_sampling.py` (new), `rad_weights` | Stable normalized residual priority and positive floor | Residual-guided exploration |
| `inclusion_probabilities`, `select_rad` | Capped inclusion probabilities, systematic PPS, HT correction | Fixed distinct-index batch and preserve quadrature |
| `score_graph` | Live graph forward with AD, chunked, detached CPU residual RMS | Avoid dense GPU candidate graph |
| `sampling_solver.py`, `sampling_setup.cached` | Store `cache.name` | Identify PDE regions independently of ordering |
| `InferenceScheduledResamplingSolver.__init__` | Read RAD settings, count/guard budgets, single-process check | Validate configuration before training |
| `_adapt` | Fresh pool, deterministic per-region/epoch seeds, live residuals, selection | Replace only PDE batch |
| `record_inferencers` | Warm-up gate, update all caches, insert RAD batches, avoid repeated step, train-mode guard | Keep original scheduling and avoid mutation during eval |
| `last_refresh`, `active`, `total_points`, `total_budget` | New solver state | Update deduplication and budget checks |
| `rad_latest`, `sampling_history.jsonl` | New latest sample files and update statistics | Inspect actual training selections |
| `preview_sampling.py` | All exported `lambda_*` = 1; manifest clarifies geometric-only preview | Correct local pre-training visualization |
| `export_results.py` | Add manifest notice about geometric-only reconstruction | Avoid claiming historical RAD recovery |
| `test_adaptive_sampling.py` | New CPU mathematical, AD and AST tests | Fixed-budget and constant-lambda verification |
| `test_graded_sampling.py` | Skip original config assertions if absent; remove old hard-coded run-directory suffix assertion | Package uses user's real YAML and distinct run folder |
| `dynamic_sampling.py`, `preflight_geometry.py` | Byte-identical | Keep existing cache and geometry verification |

## 7. How to install and run

Run from the `k_e_noslip_20c/` directory on the new branch. The matching `conf/` files are included; do not overwrite them with older YAMLs. Use your existing server environment for training. The default `network_dir` names isolate the RAD runs from the original checkpoints. For separate experiments override `network_dir` explicitly.

### A. Preview on the personal computer (no GPU/checkpoints)

```bash
pip install numpy pyyaml
python -u preview_sampling.py --model ke --out preview_lambda1
```

Open `preview_lambda1/all_sampling.vtm` in ParaView. Color the near field by `lambda_momentum_y`: its range must be exactly [1,1]. Use `--epoch 1 --out preview_epoch1` for the next **geometric** set only. No residual-adaptive locations can be predicted without evaluating a trained network. The optional `--native` uses Warp CPU and PhysicsNeMo geometry (not tested in the current environment). The default NumPy preview uses the same graded algorithm with a NumPy polygon/SDF and approximate outer boundary RNG; it is not bitwise identical to the native sampler.

### B. Train on the server — default budgets, RAD on

All RAD settings are now included in the YAML. The default launch is simply `python -u airfoil_ke_corrected.py` (or `python -u airfoil_ns.py` for NS). Optional Hydra overrides (the `++` prefix sets or adds keys):

```bash
python -u airfoil_ke_corrected.py \
  custom.resample_interval_steps=1000 training.rec_inference_freq=1000 \
  cuda_graphs=false ++custom.rad_enabled=true \
  ++custom.rad_start_step=30000 ++custom.rad_candidate_points=229000 \
  ++custom.rad_score_batch_size=512 ++custom.inference_batch_size=1024 \
  hydra.run.dir=outputs/ke_lambda1_rad
```

The included YAML defines the existing sampling keys. Ensure each new experiment uses its own `network_dir`. If the true total row cap is 14k, add `batch_size.interior_near_field=3100 batch_size.interior_far_field=2600 ++custom.rad_total_budget=14000` to this command (for the listed boundary budgets). If scoring causes memory pressure, use `++custom.rad_score_batch_size=128` or 256; if it is too slow, compare `++custom.rad_candidate_points=65000` or 130000, and log the tradeoff. Use single-process training. Prefer the original full-precision setting for initial tests; mixed precision derivative scalers were not validated with this callback.

### C. Control run

```bash
python -u airfoil_ke_corrected.py \
  custom.resample_interval_steps=1000 training.rec_inference_freq=1000 \
  cuda_graphs=false ++custom.rad_enabled=false \
  network_dir=network_checkpoint_ke_noslip_20c_lambda1_graded_control \
  hydra.run.dir=outputs/ke_lambda1_graded_control
```

Use the same architecture, initial seeds, budgets and max steps as the RAD run. For NS use `airfoil_ns.py` and its `conf/config_ns.yaml`; the default RAD start is 10k. The settings are already under `custom:` in the included YAML.

### D. Before launching a long run

```bash
python -m unittest -v test_adaptive_sampling test_graded_sampling
python preflight_geometry.py --device cpu
```

Then use a separate short server smoke run which reaches an actual RAD refresh, e.g. `training.max_steps=20 custom.resample_interval_steps=10 training.rec_inference_freq=10 ++custom.rad_start_step=10 ++custom.rad_candidate_points=26000` with the original model and `network_dir=network_checkpoint_ke_20c_smoke` (use a separate directory for each smoke run). This is a plumbing test, not a converged physical solution; if the residual is nonfinite, stop and investigate. Check both adaptive VTPs, history logs, area sums and `nvidia-smi` peak memory. The original constraint-saving schedule may record a different epoch from `rad_latest`, which is explicitly timestamped in `step.json`.

## 8. Validation protocol and limitations

Local tests passed: 15 tests (NumPy sampler regressions, point count and uniqueness, positive corrected weights, constant and zero residual cases, approximate HT integral recovery by Monte Carlo, nonfinite residual rejection, CPU PyTorch second-order AD, and AST verification that all constraint λ entries equal 1). Initially the config-dependent portion was skipped. After the user supplied the actual YAML, all 15 tests passed again with the configuration checks active. Both NumPy CPU previews also ran successfully with the real adapted configurations: k–ε exported 8 constraints with 32 unit-lambda arrays; NS exported 6 constraints with 13 unit-lambda arrays. Each exported 3 inferencer point sets. A separate local k–ε preview using a synthetic literal YAML with Re=6e6, α=0, nominal thickness 0.12, 7000/6000 interior samples exported eight constraints and three inference sets; all 32 lambda arrays were checked exactly equal to 1 and constraint VTP XML parsed successfully. Tests did not execute a real PhysicsNeMo or Warp training graph because neither library is installed in this test environment. No claim is made about training convergence, CUDA memory peak, throughput or the achieved y+.

For scientific validation, compare at least the original SDF-weighted baseline, a λ=1 graded-only run, and the λ=1 RAD-HT run. Only the latter two isolate the change to sampling. Compare 500/1000/2000 steps with matching seeds, training steps and wall-clock costs; use at least 3 seeds if resources allow. Keep a fixed independent nonadaptive validation set for PDE residuals (with physical quadrature), wall no-slip residuals, Cp(x/c), Cf(x/c), pressure/friction drag, Cl, wake profiles, velocity/pressure plots and k/ε positivity. Compare against the NASA TMR case or appropriate experimental data at the same Reynolds number and geometry. Do not judge success using only the adaptive training loss or selected-residual average. The sampling density can become non-monotone after residual adaptation; original grading remains the candidate proposal, not a guaranteed post-RAD density profile. The 229k candidate budget and 1k period are configurable engineering choices, not validated optima. Log candidate-update cost as well as training time.

## 9. Sources

1. Wu, C.; Zhu, M.; Tan, Q.; Kartha, Y.; Lu, L. (2023). *A comprehensive study of non-adaptive and residual-based adaptive sampling for physics-informed neural networks*. Computer Methods in Applied Mechanics and Engineering 403, 115671. [DOI](https://doi.org/10.1016/j.cma.2022.115671), [full text §§2.3, 3.2–3.7](https://arxiv.org/html/2207.10289v1).
2. Celaya, A.; Fuentes, D.; Riviere, B. (2025). *Adaptive Collocation Point Strategies For Physics Informed Neural Networks via the QR Discrete Empirical Interpolation Method*. [Full text, §§3.5–3.6](https://arxiv.org/html/2501.07700v4).
3. User-supplied OpenReview link, *Random Resampling of Collocation Points Can Amplify Spectral Bias*: https://openreview.net/forum?id=ssh6jqye1F — full text not independently verified; not used as evidence for the implementation.
4. Horvitz, D. G.; Thompson, D. J. (1952). *A generalization of sampling without replacement from a finite universe*. Journal of the American Statistical Association 47(260), 663–685. https://doi.org/10.1080/01621459.1952.10483446. The conditional-unbiasedness identity is given explicitly above.
5. NVIDIA PhysicsNeMo-Sym [constraint documentation](https://docs.nvidia.com/physicsnemo/25.08/physicsnemo-sym/api/physicsnemo.sym.domain.constraint.html), [continuous constraint source](https://github.com/NVIDIA/physicsnemo-sym/blob/main/physicsnemo/sym/domain/constraint/continuous.py), [solver source](https://github.com/NVIDIA/physicsnemo-sym/blob/main/physicsnemo/sym/solver/solver.py), [trainer source](https://github.com/NVIDIA/physicsnemo-sym/blob/main/physicsnemo/sym/trainer.py). Public main source reviewed; installed server version not available.
6. NASA Turbulence Modeling Resource, NACA 0012 case: https://turbmodels.larc.nasa.gov/naca0012_val.html — geometry/validation context; no new CFD mesh or solution imported.
