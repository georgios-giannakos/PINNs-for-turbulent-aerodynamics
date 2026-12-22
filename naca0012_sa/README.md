# NACA 0012 · incompressible RANS–SA with TSONN

Independent reconstruction of the **mesh-transformed** cases in Cao et al.,
*Physics of Fluids* 37, 015151 (2025), [doi:10.1063/5.0245918](https://doi.org/10.1063/5.0245918).
This directory contains a fresh PyTorch solver. It needs no CFD labels or external mesh.
Use a fresh output directory for each experiment. Earlier compressible checkpoints are incompatible.

## Equation (3) needs an explicit choice

- `--sa-form printed` (default) expands the minus sign before the braces in
  the supplied PDF. The RHS contains production **minus** destruction **minus**
  diffusion. This is the literal transcription and can behave as anti-diffusion.
- `--sa-form standard` uses production **minus** destruction **plus** diffusion,
  following [standard SA](https://tmbwg.github.io/turbmodels/spalart.html).
  This is the physically conventional comparison. The article does not establish
  which sign the authors used in their executable. Keep the two experiments separate.

## Run

From this directory, with Python 3.10+ and a suitable PyTorch build for your GPU:

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python -u train.py --outer 1 --inner 2 --points 256 --out runs/smoke
```

Choose one training command at a time. CUDA is selected when available. All calculations use float64.

```bash
# Sec. III A, fixed angle of attack
python -u train.py --sa-form printed --re 100000 --alpha 5 --out runs/Re100k
python -u train.py --sa-form printed --re 1000000 --alpha 5 --out runs/Re1M

# Sec. III B, one parametric model for angles from -5 to +5 degrees
python -u train.py --parametric --re 100000 --out runs/param

# Controlled sign comparison with the first case
python -u train.py --sa-form standard --re 100000 --alpha 5 --out runs/Re100k_standard
```

Use the same arguments with `--resume --outer 2000` to continue to outer step 2000.
Each checkpoint ends a full subproblem. The step determines the next random sample.
Default saves are every 20 outer steps and at the final step. Decrease `--chunk`
to reduce peak memory. A single L-BFGS closure accumulates the gradient over
all 20,000 interior samples before updating parameters.

## What is implemented

- Eqs. (1)–(4) in physical coordinates, pressure paired with negative divergence,
  conservative momentum, molecular-viscosity units for the SA variable and eddy
  viscosity, full ft2 and regularized rotation magnitude. Only fw is frozen within
  each subproblem. The unweighted SA residual is reported separately.
- Six 128-unit tanh hidden layers, inputs (xi, eta) or (xi, eta, alpha/5°).
  A fresh uniform angle per point is drawn once per outer step for the parametric
  case. Overlapping wake points share their angle.
- Eqs. (5)–(7), Algorithm 1. Reset L-BFGS, resample without replacement and
  freeze the previous state and fw once per outer iteration. PDE vector
  `100 * diag(1,1,1,0.1) * RHS - (q - q_old)/0.3` in (p,u,v,nu_hat) order.
  BC residual weight is 1 times sqrt(Ng/Nh), counting scalar entries.
  Supervised residuals point toward their target and replace q_old with that target.
  The loss is the sum of squared entries divided by Ng + Nh.
- Wall u=v=nu_hat=0, inflow (cos alpha, sin alpha, 3), outlet p=0.
  Two copies of the wake are matched in all four states.
- Eqs. (8)–(12) on a 400 × 100 C-grid. Second-order finite differences
  supply inverse metrics and their computational derivatives. A detached
  coordinate correction restores those derivatives during the second AD pass.
  Eq. (13) belongs to the physical-space comparison and is excluded here.

## Reconstruction choices and limits

The paper supplies figures and grid dimensions, without exact mesh nodes or
the authors' training code. This reconstruction uses a closed NACA 0012 section,
240 wall nodes, 80 nodes on each wake branch, radius 15c and outlet x=20c.
Near-normal extrusion blends into the far-field contour. First off-wall distances
are about 4.7e-6 c. Verify y+ after convergence. The geometry alone cannot guarantee y+ < 1.
The artificial boundary is treated as a jump relaxing toward zero, with its own
previous jump. No gradient matching is assumed.

Other choices include xi in [-1,1], eta in [0,1], PyTorch linear initialization
with SA output bias -5 and softplus positivity, seed 7, strong Wolfe search,
1,000 outer steps and up to 20 inner iterations. N and K are configurable
budgets, not reported convergence thresholds. For the r ratio in Eq. (4), zero
denominator selects r=10 and large negative r is limited at -1e4 in the asymptotic
range of fw. These details may differ from the authors' solver.

## Inspect before drawing conclusions

```bash
python evaluate.py runs/Re100k
python evaluate.py runs/param --alpha -2.5
```

Each run records config.json, latest.pt, history.csv and surface CSVs at the
latest save. Parametric saves cover all eleven integer angles. The CSVs include
Cp = 2p, signed Cf from Eq. (14) with tangent toward the trailing edge on each
side, wall values and first-cell y+. The evaluator writes a full NPZ field
(index order xi, eta) and JSON diagnostics including pressure and friction drag,
lift, maximum wall speed and Cp range. Forces use contour quadrature and assume
the wall BC has converged.

Check individual PDE and boundary RMS values alongside the pseudo-time loss.
The sampled residuals use the current subproblem's frozen fw. Small loss or
small y+ with a flat Cp and vanishing friction does not establish convergence.
Compare with Figs. 6, 11, 13 and 14 before using the results. The authors'
FVM fields and relative errors have not been reproduced.
