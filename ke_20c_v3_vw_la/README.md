# ke_20c_v3_vw_la — Voronoi quadrature with learning-rate annealing

Based on [ke_20c_v3_vw](../ke_20c_v3_vw/README.md), commit `3a26f7afa2954b6a98c346ce945c266707cba67b`. This is a separate, controlled loss-balancing experiment. The entire parent geometry, PDEs, freestream references, shifted-softplus output transformation, pointwise lambda=1, region normalization, Voronoi areas, network seed, architecture, Adam, exponential learning-rate scheduler, diagnostics and sampling settings are retained. The existing Voronoi figure is copied below. RAD remains disabled.

## 1. How learning annealing works

The term learning-rate annealing here means adaptive scalar loss weighting from parameter gradients, not changing the Adam learning-rate scheduler. The parent loss is a sum of the boundary and PDE terms, blended with initialization losses using the existing tanh schedule.

## 2. Mathematical formulation

For each eligible aggregated loss L_j, calculate

$$
g_j=\operatorname{mean}_{\theta\,\mathrm{connected}}\left|\nabla_\theta L_j\right|,
\qquad
\widehat w_j=\operatorname{clip}\left(\frac{g_{\mathrm{ref}}}{g_j+\epsilon},w_{\min},w_{\max}\right).
$$

$$
w_j^{(n+1)}=(1-\alpha)w_j^{(n)}+\alpha\widehat w_j.
$$

### Illustrative example of gradient balancing

<p align="center">
  <img src="figures/learning_annealing_example.svg" alt="Six example losses showing their original gradients, target annealing coefficients and balanced target gradients" width="760">
</p>

*Figure — Hypothetical gradient magnitudes, reproduced from the graphical explanation; not actual training results. The weighted bars represent the ideal target, not the result of a single EMA update.*

| Loss term | Mean absolute gradient $g_j$ | Target weight $\widehat w_j$ | Weighted gradient at target $\widehat w_j g_j$ |
|---|---:|---:|---:|
| Reference | 1 | 1 | 1.0 |
| Continuity | 0.4 | 2.5 | 1.0 |
| Momentum x | 0.2 | 5 | 1.0 |
| Momentum y | 0.1 | 10 | 1.0 |
| k equation | 0.05 | 20 | 1.0 |
| ε equation | 5 | 0.2 | 1.0 |

For clarity, the example uses rounded ratios with $g_{\mathrm{ref}}=1$ and negligible $\epsilon$. With $\alpha=0.1$ and initial weights equal to 1, the first update of the k-equation weight is $0.9\times1+0.1\times20=2.9$, not 20. Its weighted gradient would be approximately 0.145 if the original gradient remained unchanged. The EMA aims for balance progressively; changing gradients, clipping and numerical safeguards mean exact equality is not guaranteed. The six illustrated terms are a subset of the eleven actual eligible losses.

This follows the **mean/mean** gradient-statistics convention of PhysicsNeMo Sym LRAnnealing, not the original Wang et al. maximum/mean formulation verbatim. It is an explicitly bounded custom variant that preserves the initialization schedule. Gradient statistics are computed from the actual unweighted-by-LA training loss graph (after the existing static weights, if configured), including the current Voronoi quadrature and region-normalized interior losses. Connected tensors' elements count in the denominator; unused parameters are excluded, as in the NVIDIA implementation. These are not the independent diagnostic gradient L2 norms, which continue unchanged.

**ref_key: null** is literal YAML null. Following the NVIDIA convention, the first eligible loss in the incoming dictionary is the reference; here initialization keys are deliberately excluded. With the existing inlet-first constraint order, the expected reference is u (combined velocity BC loss), not momentum_x. The actual resolved key is printed and recorded. The selected reference is anchored exactly at weight 1; a change in reference ordering during training/restart is rejected. An optional explicit exact non-init key is supported but not selected by default. Null does not mean reference-free balancing.

The 11 scalar terms are u, v, k_bc_rel, ep_bc_rel, p, k_wall_scaled, continuity, momentum_x, momentum_y, k_equation, ep_equation. Like-named losses are already summed by the Domain: near/far PDE losses share one weight per equation; u/v are shared across corresponding boundaries. There is no separate per-point or per-region LA weight.

The final objective is

$$
L(s)=d(s)\sum_{j\in\mathrm{init}} L_j+
[1-d(s)]\sum_{j\notin\mathrm{init}}w_j(s)L_j,
\qquad
d(s)=\frac{1+\tanh[0.0005(20000-s)]}{2}.
$$

The phase schedule is unchanged. Initialization terms never enter the LA statistics or receive adaptive coefficients. LA starts at step 10,000, updates every 100 optimizer steps and holds weights between updates. This is intentionally before the v2 collapse around 16–17k; it is not a literature-proven optimal schedule. EMA alpha 0.1 means 10% new target, 90% previous weight. All weights start at 1. The reference is anchored at 1; other targets are clipped to [0.001,1000]. These bounds are engineering safeguards, not an optimality guarantee. If a target gradient is disconnected, zero or nonfinite, its old weight is held; if the reference is nonfinite, disconnected or <= eps, the entire update is held. Inspect the logged gradient means, skipped targets and saturation at bounds. LA cannot recover a truly zero gradient or correct an invalid turbulence closure.

The update uses torch.autograd.grad with retain_graph=True on the existing training loss graph and no creation of higher parameter-gradient graphs. The final ordinary backward remains valid. No extra collocation points, parameter .grad changes, optimizer step or learnable weight parameters are introduced by the update itself. Extra reverse-mode computations on the full active graph can increase transient GPU memory and time. Use the real server smoke test; the local CPU test is not a VRAM benchmark. Eager full precision, CUDA graphs=false, jit=false, single process, grad_agg_freq=1 are required.

The adaptive coefficients are **global loss multipliers** in the aggregator. Every spatial lambda array remains 1; the effective weights are not all 1. Physical Voronoi area arrays are untouched. This makes the VW-only vs VW+LA comparison meaningful.

## 3. Configuration and diagnostics

### Hydra / structured LossConf compatibility

The installed PhysicsNeMo version uses a structured `LossConf`. Custom constructor arguments placed directly in the loss YAML caused `ConfigKeyError: Key 'annealing_enabled' not in 'LossConf'`. Keep the loss configuration minimal:

```yaml
# conf/loss/custom-aggregator.yaml
_target_: custom_aggregator.CustomSum
```

The following are the unchanged constructor defaults of `CustomSum`, not additional keys to insert into the structured YAML:

| Constructor argument | Default |
|---|---:|
| annealing_enabled | true |
| start_step | 10000 |
| update_freq | 100 |
| alpha | 0.1 |
| ref_key | null |
| eps | 1e-8 |
| min_weight | 1e-3 |
| max_weight | 1e3 |

Add custom loss options at launch using Hydra's `+loss.<key>=<value>` syntax. In particular, always pass `+loss.annealing_enabled=true` to enable both the annealing and the solver's LA diagnostics, and `+loss.ref_key=null` for the automatic reference. For a disabled control, pass `+loss.annealing_enabled=false` instead. Set `hydra.run.dir` explicitly: the default override-derived directory name can exceed the filesystem's filename limit (Errno 36). The commands below incorporate both fixes and follow the launch pattern confirmed working on the user's server on 2026-12-09.

All buffers (EMA weights, last update step, reference index, last statistics) are registered with PyTorch and included in the aggregator state_dict. The documented PhysicsNeMo Sym trainer stores it in the optimizer checkpoint. Check actual restoration on the server; do not resume a parent VW optimizer checkpoint into this variant. The field archive is not a complete restart checkpoint. The ordinary scheduler remains 1e-4 initial LR with 0.95 decay per 8000 steps.

Every update prints a [LA step ...] line with reference, update status and actual weights. At each inference event (1000 steps by default) the solver records:
- annealing_history.jsonl: scalar weights, last update step, gradient means, clipped targets, resolved reference, phase factor and effective coefficient.
- inferencers/annealing_weights_latest.csv: 11 rows, included in the existing 50k archive at matching events.
- existing diagnostics_history.jsonl, gradient_history.jsonl, sampling_history.jsonl and all field outputs remain unchanged.

Statistics in the LA snapshot refer to the training loss immediately before the optimizer update on last_update_step, while independent diagnostic outputs are evaluated at inference time. The archive CSV is a snapshot of the latest actual LA state, not a reconstruction from VTP. Null targets indicate skipped/unavailable values.

## 4. Changes relative to VW

| Category | File / setting | Parent | VW+LA |
|---|---|---|---|
| Loss | custom_aggregator.CustomSum | tanh-blended sum | same blend + optional bounded LA on 11 active terms |
| Loss | learning_annealing.mean_abs_gradient | absent | mean absolute parameter gradient of connected tensors |
| Loss | learning_annealing.annealing_targets | absent | reference ratio, safeguards and clipping |
| Loss | learning_annealing.phase_weights | inline tanh | identical schedule |
| Loss | annealing_enabled | absent | true; false restores parent objective |
| Loss | ref_key | absent | null; auto first non-init loss |
| Loss | start_step / update_freq | absent | 10000 / 100 |
| Loss | alpha / eps | absent | 0.1 / 1e-8 |
| Loss | min_weight / max_weight | absent | 1e-3 / 1e3 |
| Loss | lmbda_ema / reference_index / last_update_step | absent | checkpointed buffers, stable key slots |
| Loss | last_means / last_targets / last_applied | absent | checkpointed update statistics |
| Diagnostics | annealing_io.record_annealing | absent | JSONL and archive-compatible CSV |
| Solver | record_inferencers | parent | record LA state after existing diagnostics |
| Solver | guards | parent | additionally require eager full precision and grad_agg_freq=1 |
| Geometry / quadrature | Voronoi cells, region measures, sampling | parent | unchanged |
| Weights | spatial lambda / boundary quadrature | parent | unchanged |
| PDE | RANS closure and reference scales | parent | unchanged |
| Training | seed / architecture / batches / LR / scheduler | parent | unchanged |
| Config | network_dir | VW checkpoint | new LA checkpoint; separate NS comparator |
| Tests | test_learning_annealing.py | absent | gradient statistics, update, checkpoint, disabled parity and CSV |
| Archive | tools/archive_training.py | 50k | unchanged |

## 5. Run instructions

```bash
conda activate pinnsgk
cd ~/giannakos/PINNs-for-turbulent-aerodynamics
git fetch origin ke_20c_v3_vw_la
git switch -c ke_20c_v3_vw_la origin/ke_20c_v3_vw_la
cd ke_20c_v3_vw_la
python -m pip install -r requirements-vw.txt
set -o pipefail
```

The CPU preview remains identical in spatial weighting:
```bash
python -u preview_sampling.py --model ke --out preview_vw_la
```

Smoke (force LA to update during the short run):
```bash
python -m unittest -v test_learning_annealing test_voronoi_weighting test_v3 test_v2 test_adaptive_sampling test_graded_sampling
python -u ../tools/archive_training.py --interval 10 -- airfoil_ke_corrected.py \
    training.max_steps=20 training.rec_constraint_freq=10 training.rec_inference_freq=10 \
    custom.resample_interval_steps=10 custom.gradient_diagnostics_interval=10 \
    +loss.annealing_enabled=true \
    +loss.ref_key=null \
    +loss.start_step=0 \
    +loss.update_freq=10 \
    network_dir=network_checkpoint_la_smoke \
    hydra.run.dir=outputs/la_smoke \
    2>&1 | tee smoke.log
```

Inspect the resolved reference, LA weights at 0/10/20, finite losses, gradient norms, archive CSV, checkpoint restore and peak VRAM. The main training command explicitly enables LA and sets ref_key=null. The initial evaluation cap is 200,000 steps for comparison with the completed VW run.

```bash
python -u ../tools/archive_training.py --interval 50000 -- airfoil_ke_corrected.py \
    +loss.annealing_enabled=true \
    +loss.ref_key=null \
    custom.rad_enabled=false \
    training.max_steps=200000 \
    hydra.run.dir=outputs/ke_20c_v3_vw_la \
    2>&1 | tee training_vw_la.log
```

To run an exact no-LA control with this code, replace +loss.annealing_enabled=true with +loss.annealing_enabled=false and use distinct network_dir and hydra.run.dir. Preserve initialization seed and other settings. Evaluate at 10k, 15k, 17k, 20k, 30k and 50k, especially physical turbulence, upstream profiles and aerodynamic metrics; adaptive weighted total loss is not directly comparable between runs. NS comparator does not use LA. No low-Re closure is introduced.

## 6. Voronoi weighting retained

![Schematic illustration of local Voronoi weighting](figures/voronoi_weighting.svg)

The actual active point set determines the clipped cell area, not the distance to the wall. The parent VW methodology, quadrature and tests are described in [its README](../ke_20c_v3_vw/README.md#1-how-it-works). The figure is illustrative, not a computed tessellation.

## 7. Sources and limitations

- [PhysicsNeMo Sym LRAnnealing source (25.08)](https://docs.nvidia.com/physicsnemo/25.08/_modules/physicsnemo/sym/loss/aggregator.html#LRAnnealing): first-key null semantics and mean gradient ratio.
- [Wang, Teng and Perdikaris (2021), SIAM J. Sci. Comput.](https://doi.org/10.1137/20M1318043): gradient pathologies and learning-rate annealing.
- [PhysicsNeMo Sym trainer (25.11)](https://docs.nvidia.com/physicsnemo/25.11/_modules/physicsnemo/sym/trainer.html): aggregator checkpoint state.
- [Parent VW methodology and sources](../ke_20c_v3_vw/README.md).

The new unit tests are supplied in test_learning_annealing.py. On 2026-12-09 the user confirmed the corrected Hydra launch works on their server. No independent server log inspection, completed 200k LA training, memory benchmark or convergence result is claimed. The high-Re no-slip physical limitation and initialization computational cost remain. LA is a new numerical experiment, not evidence that turbulence collapse is solved.

### Isolated CPU verification

The exact Git blob contents of learning_annealing.py, custom_aggregator.py and annealing_io.py were matched against the local test copies. With PyTorch 2.10.0+cpu and a minimal stand-in for the documented PhysicsNeMo Aggregator base, synthetic assertions passed for connected gradient means, preserving existing .grad, clipping and invalid gradient handling, null first-eligible reference (including reordered keys), warm-up/update cadence, EMA, duplicate-step prevention, ordinary backward after LA and after second-order spatial AD, state_dict round trip, disabled parity with the original tanh sum, absence of trainable aggregator parameters, and JSONL/11-row CSV exports. These are isolated CPU checks, not execution of the full project suite or the installed PhysicsNeMo framework. The five new unittest cases are provided for server testing.

### Hydra launch fix (2026-12-09)

| Issue | Correction |
|---|---|
| Structured LossConf rejects extra YAML keys | Keep only `_target_` in `conf/loss/custom-aggregator.yaml`; add custom options with `+loss.*` |
| Errno 36: override-derived folder name too long | Explicit short `hydra.run.dir` for smoke and production |
| Matched VW/LA evaluation | Main README command uses 200,000 steps and the existing 50,000-step archive interval |

The user reported the corrected launch working on their server. No Python implementation or numerical setting was changed. Do not restart a currently running training solely to apply this documentation/configuration fix.
