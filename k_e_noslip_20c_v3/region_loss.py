# SPDX-License-Identifier: Apache-2.0
"""PhysicsNeMo's original pointwise L2 integral divided by a fixed measure."""
import math
from physicsnemo.sym.loss.loss import PointwiseLossNorm


class RegionMeanLoss(PointwiseLossNorm):
    def __init__(self, measure):
        super().__init__(ord=2)
        self.measure = float(measure)
        if not math.isfinite(self.measure) or self.measure <= 0:
            raise ValueError("Region measure must be positive and finite")

    def forward(self, invar, pred_outvar, true_outvar, lambda_weighting, step):
        if "area" not in invar:
            raise ValueError("RegionMeanLoss requires physical quadrature weights")
        integrals = super().forward(invar, pred_outvar, true_outvar, lambda_weighting, step)
        return {key: value/self.measure for key, value in integrals.items()}
