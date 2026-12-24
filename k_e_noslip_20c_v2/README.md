# k-epsilon no-slip 20c v2 — scaled boundary residuals and diagnostic control

Experimental successor to [k_e_noslip_20c](../k_e_noslip_20c/README.md), based on commit `de34b61d14652cea97fb23fb95986528a642d3e9`. The previous directory is intentionally untouched. This is still standard high-Re k–epsilon with physical no-slip and approximately zero k; **not a validated low-Re wall closure**. The first run is graded-only; the second can enable RAD-HT without changing the model or initialization seed.

## Methodology

The parent code used q = floor + scale*softplus(z), with scale tied to the tiny freestream target. The new transformation for q in {k, epsilon} is

```text
q(z) = floor + S_q softplus(z + b_q)
b_q = inverse_softplus((q_inf-floor)/S_q)
inverse_softplus(t) = t + log(-expm1(-t))
```

S_k=0.001 and S_epsilon=0.01 are independent output scales, equal numerically to the existing PDE reference scales but separately configurable. The floor is 1e-12. Zero raw output maps exactly (within floating-point tolerance) to freestream; nonzero random initial network outputs need not equal freestream. A fixed PyTorch network initialization seed is set before building the four networks. No final-layer weight zeroing is attempted (weight normalization would make that risky). The shift preserves positivity and native AD. It improves representable amplitude, but the derivative near z=0 remains approximately q_inf-floor; no claim that gradient imbalance is solved. Compare gradient behavior and actual predictions.

At Re=6e6, k_inf=1.5e-6, ep_inf=1.215e-7. The previous raw outputs needed for k=1e-3 and ep=1e-2 were about 462 and 57050. Now the corresponding raw outputs are approximately 7.04 and 11.86. At inlet and top/bottom use the dimensionless residuals (k-k_inf)/k_inf and (ep-ep_inf)/ep_inf, both with target zero; at the airfoil use k/k_inf with target zero. The wall reference k_inf is chosen so freestream-level k produces order-one error at the wall. It is an engineering choice that can make wall enforcement stiff; the physical target is unchanged. No epsilon wall condition is invented. No-slip velocity and outlet pressure conditions are unchanged. All lambda weights remain 1, but rescaling a residual changes the effective objective and gradients. The initialization blend and k/epsilon PDE residual normalization remain unchanged.

## Independent diagnostics

Fixed near/far diagnostic points are drawn with a distinct seed from the same geometric proposal, never put in the training or RAD cache. Each region has 2048 points with physical Jacobian quadrature, evaluated in batches of 256 with spatial AD. Inlet, outlet and top/bottom use deterministic midpoint sets (512 points each); upstream is a fixed centerline from x=-20 to near xmin=-0.32 (512 samples). Wall diagnostics reuse the existing fixed boundary inferencer. The upstream line has no area integration; it is a profile, not a bulk residual. Full field inferencers also export nu_t/nu = 0.09 k² / ((ep+1e-20)nu).

At each scheduled inference, diagnostic NPZ/VTP files contain predictions. The solver reads its own trusted NPZ output and appends `diagnostics_history.jsonl`, logging per-region integrated squared residuals (sum area*R²), weighted RMS (sqrt(sum area*R²/sum area)), ordinary RMS, min/max/mean and nonfinite counts for k, ep, nu_t/nu. These are **independent diagnostic loss estimates**, not the exact optimizer loss or gradient norms. Normalized boundary losses are directly observable. Actual summed training losses remain in framework logs/TensorBoard. No population-loss normalization is applied to training. Far area remains 1638.4, so the far integral may dominate. Fixed diagnostic RMS permits region comparison without changing that objective.

Diagnostics increase inference cost and output size, not the training collocation budget. The PDE score used by RAD is unchanged and uses the same five normalized PDE residuals as training. Sampling period 1000, warm-up 30000 (k–epsilon), pool 229000, exponent/floor 1 and 7000/6000 batches are retained. The candidate distribution is graded, selected RAD points need not decrease monotonically in density. No proof that RAD or this update period is optimal. See the [parent algorithm](../k_e_noslip_20c/README.md).

## Change log

| Category | File / setting | Before | v2 / reason |
|---|---|---|---|
| Physics | standard high-Re RANS closure, PDEs, inlet I and viscosity ratio | parent | unchanged; low-Re wall limitation remains |
| Geometry | near bounds, 20c far, TMR polygon, grading, SDF | parent | unchanged |
| Output | PositiveTurbulenceFields | inlet-scaled softplus | shifted softplus; independent S_k,S_ep |
| Output | k_output_scale / ep_output_scale | derived from inlet | 1e-3 / 1e-2; represent larger turbulence |
| Output | k_shift / ep_shift | none | inverse softplus offsets for q(0)=q_inf |
| Output | floor | 1e-12 | unchanged |
| BC | inlet/top k and ep | physical absolute target | k_bc_rel, ep_bc_rel, target zero |
| BC | wall k | absolute k=0 | k_wall_scaled=k/k_inf, target zero |
| Weights | pointwise lambdas | 1 | unchanged |
| Weights | area weights / HT correction | physical quadrature | unchanged; no region normalization |
| Weights | PDE references k_ref, ep_ref; initialization blend | 1e-3, 1e-2; original tanh | unchanged |
| Network | torch.manual_seed / network_seed | no explicit per-entrypoint seed | 1701 before instantiating k-e networks; matched runs |
| RAD | rad_enabled (both configs) | true | false; control first, enable by override |
| RAD | start/pool/exponent/floor/interval/score batch | parent | unchanged |
| GPU | solver imports preview_sampling writer | CUDA_VISIBLE_DEVICES set at import | pure cloud_io writer; preview no longer changes environment; native preview geometry explicitly CPU |
| Diagnostics | TurbulenceBoundaryDiagnostics | absent | BC nodes and nu_t_over_nu |
| Diagnostics | diagnostic_sets / diagnostic_outputs | absent | fixed independent PDE, inlet, outlet, top/bottom, upstream sets |
| Diagnostics | diagnostics_enabled | absent | true for k-e; NS comparator has no new diagnostic graphs |
| Diagnostics | diagnostics_seed | absent | 92821, independent of training |
| Diagnostics | diagnostics_points_per_region | absent | 2048 |
| Diagnostics | diagnostics_boundary_points | absent | 512 |
| Diagnostics | diagnostics_batch_size | absent | 256 |
| Diagnostics | stats / summarize / record_diagnostics | absent | residual and turbulence summaries; explicit nonfinite count |
| Config | save_filetypes (k-e) | framework vtk default | vtk,np for diagnostic summary and archive |
| Config | network_dir (k-e) | parent RAD folder | network_checkpoint_ke_20c_v2_graded |
| Config | network_dir (NS) | parent NS RAD folder | network_checkpoint_ns_20c_v2_graded |
| Config | optimizer/LR/scheduler/max steps/batches/architecture | parent | unchanged |
| Preview | BC target fields / diagnostics clouds | absolute targets, 3 inference sets | normalized target keys plus physical target metadata; 6 additional fixed sets |
| Tests | test_v2.py | absent | scaling, derivatives, diagnostics, import and target checks |
| Archive | shared tools/archive_training.py | 50k constraints/inferencers | unchanged; diagnostics NPZ/VTP included as inferencers |

NS entrypoint and PDE remain unchanged; shared writer fix applies to NS too. No checkpoint from the parent k-e model should be reused with the new output transformation.

## Execution

From this directory, CPU preview (numpy and pyyaml only):

```bash
python -u preview_sampling.py --model ke --out preview_v2
```

Open preview_v2/all_sampling.vtm. All lambda fields are one, and true_k_bc_rel, true_ep_bc_rel and true_k_wall_scaled are zero. The preview has no predicted fields, and NumPy geometry is not bitwise identical to Warp.

Server control:

```bash
conda activate pinnsgk
cd ~/giannakos/PINNs-for-turbulent-aerodynamics/k_e_noslip_20c_v2
set -o pipefail
python -u ../tools/archive_training.py --interval 50000 -- airfoil_ke_corrected.py \
  2>&1 | tee training_graded.log
```

Matched RAD run (only after evaluating control, use a fresh checkpoint directory):

```bash
python -u ../tools/archive_training.py --interval 50000 -- airfoil_ke_corrected.py \
  custom.rad_enabled=true network_dir=network_checkpoint_ke_20c_v2_rad \
  2>&1 | tee training_rad.log
```

Tests and actual runtime smoke (before long training):

```bash
python -m unittest -v test_v2 test_adaptive_sampling test_graded_sampling
python preflight_geometry.py --device cpu
python -u ../tools/archive_training.py --interval 10 -- airfoil_ke_corrected.py \
  training.max_steps=20 training.rec_constraint_freq=10 training.rec_inference_freq=10 \
  custom.resample_interval_steps=10 custom.rad_enabled=true custom.rad_start_step=10 \
  custom.rad_candidate_points=26000 network_dir=network_checkpoint_ke_20c_v2_smoke
```

Check diagnostic outputs, archive steps and peak VRAM on the real server. The 14k guard covers PDE rows only; original initialization batches are still evaluated even when the aggregator weight has rounded to zero. Disabling them safely would require a separately verified trainer/constraint lifecycle change; not included. Archive stores field outputs, not optimizer/checkpoint/adaptive state; diagnostics JSONL remains in the run directory, while the pointwise diagnostic files are in the archived inferencers. No complete restart reproducibility is promised. Do not run full training before inspecting the smoke run.

## Local verification

- All 22 unit tests passed using the real adapted YAML files (1.485 s in the CPU test environment).
- The ten modified/new core files and test_v2.py used in the local test directory were verified against the Git blob hashes in this branch.
- Python compileall passed. NumPy CPU previews passed: k–epsilon 8 constraints, 9 inferencer point sets, 32 unit-lambda arrays; NS 6 constraints, 3 inferencer point sets, 13 unit-lambda arrays. VTP/VTM XML parsed; the normalized k/ep BC targets were zero and physical metadata matched the inlet values.
- A separate symbolic test with a lightweight PDE placeholder confirmed unchanged RANS/initialization expressions, normalized freestream/zero residuals and freestream nu_t/nu=10. A synthetic native-format NPZ test exercised the complete seven-group JSONL diagnostic record.
- These are local tests, not actual PhysicsNeMo/Warp/CUDA training. The server smoke test remains mandatory before production.

## Validation and sources

Compare the same corrected model with/without RAD, not against a different physics model as a clean sampling comparison. Inspect upstream k/ep and nu_t/nu, boundary errors, fixed-region residuals, Cp/Cf, pressure/friction drag, Cl, and wake. Nonfinite diagnostics or persistent collapse are reasons to stop and investigate. Homogeneous decay is not automatically numerical collapse. No new convergence or GPU results are claimed.

- Wang, Teng & Perdikaris, Understanding and mitigating gradient flow pathologies in physics-informed neural networks, [arXiv:2001.04536](https://arxiv.org/abs/2001.04536). Motivates checking numerical scaling and gradients, not a proof of these particular scales.
- Wu et al. (2023), [CMAME 403, 115671](https://doi.org/10.1016/j.cma.2022.115671). RAD inspiration; parent uses HT correction.
- NVIDIA [two-equation turbulent channel](https://docs.nvidia.com/physicsnemo/25.11/physicsnemo-sym/user_guide/intermediate/two_equation_turbulent_channel.html) and [PointwiseInferencer API](https://docs.nvidia.com/physicsnemo/25.08/physicsnemo-sym/api/physicsnemo.sym.domain.inferencer.html).
- Spalart & Rumsey, [Effective Inflow Conditions for Turbulence Models in Aerodynamic Calculations](https://ntrs.nasa.gov/api/citations/20070035069/downloads/20070035069.pdf).
- [Launder–Sharma OpenFOAM formulation](https://api.openfoam.com/2506/classFoam_1_1RASModels_1_1LaunderSharmaKE.html) — possible future low-Re model, not implemented.
- NASA [TMR NACA0012 validation](https://turbmodels.larc.nasa.gov/naca0012_val.html).
