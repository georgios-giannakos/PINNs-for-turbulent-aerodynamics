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

"""PhysicsNeMo mean-gradient LRA with the original initialization schedule."""
import math
import torch
from physicsnemo.sym.loss.aggregator import Aggregator
from learning_annealing import ACTIVE_KEYS, mean_abs_gradient, annealing_targets, phase_weights


class CustomSum(Aggregator):
    def __init__(self, params, num_losses, weights=None, annealing_enabled=True,
                 start_step=10000, update_freq=100, alpha=0.1, ref_key=None,
                 eps=1e-8, min_weight=1e-3, max_weight=1e3):
        super().__init__(params, num_losses, weights)
        self.annealing_enabled = bool(annealing_enabled)
        self.start_step, self.update_freq = int(start_step), int(update_freq)
        self.alpha, self.eps = float(alpha), float(eps)
        self.min_weight, self.max_weight = float(min_weight), float(max_weight)
        self.ref_key = ref_key
        if (self.start_step < 0 or self.update_freq < 1 or
                not all(math.isfinite(v) for v in (self.alpha,self.eps,self.min_weight,self.max_weight)) or
                not 0 < self.alpha <= 1 or self.eps <= 0 or
                not 0 < self.min_weight <= 1 <= self.max_weight):
            raise ValueError("Invalid learning annealing settings")
        if ref_key is not None and ref_key not in ACTIVE_KEYS:
            raise ValueError("ref_key must be null or an exact non-initialization loss key")
        # Fixed key slots avoid dependence on dictionary order for checkpoint weights.
        self.register_buffer("lmbda_ema", torch.ones(len(ACTIVE_KEYS), device=self.device))
        self.register_buffer("last_update_step", torch.tensor(-1,device=self.device,dtype=torch.long))
        self.register_buffer("reference_index", torch.tensor(-1,device=self.device,dtype=torch.long))
        self.register_buffer("last_means", torch.full((len(ACTIVE_KEYS),),float("nan"),device=self.device,dtype=torch.float64))
        self.register_buffer("last_targets", torch.full((len(ACTIVE_KEYS),),float("nan"),device=self.device,dtype=torch.float64))
        self.register_buffer("last_applied",torch.tensor(False,device=self.device))
        # Base Aggregator owns a plain list of model parameters, not a ParameterList.
        self._active_params = list({id(p):p for p in self.params if p.requires_grad}.values())

    def _update(self, losses, step, reference):
        means = {key:mean_abs_gradient(losses[key],self._active_params) for key in ACTIVE_KEYS}
        targets = annealing_targets(means,reference,self.eps,self.min_weight,self.max_weight)
        with torch.no_grad():
            self.last_means.copy_(torch.tensor([float("nan") if means[k] is None else means[k]
                                               for k in ACTIVE_KEYS],device=self.device,dtype=torch.float64))
            self.last_targets.fill_(float("nan"))
            self.last_update_step.fill_(step)
            self.last_applied.fill_(targets is not None)
            if targets is not None:
                for i,key in enumerate(ACTIVE_KEYS):
                    target=targets[key]
                    if target is not None:
                        self.last_targets[i]=target
                        self.lmbda_ema[i].mul_(1-self.alpha).add_(self.alpha*target)
                self.lmbda_ema.clamp_(self.min_weight,self.max_weight)
                self.lmbda_ema[ACTIVE_KEYS.index(reference)]=1.0
        print(f"[LA step {step}] reference={reference}; applied={targets is not None}; "
              f"weights={dict(zip(ACTIVE_KEYS,self.lmbda_ema.detach().cpu().tolist()))}",flush=True)

    def forward(self, losses, step):
        losses=self.weigh_losses(losses,self.weights)
        init,physics=phase_weights(step,self.device)
        total=torch.zeros_like(self.init_loss)
        if not self.annealing_enabled:
            for key,value in losses.items():
                total=total+(init if "init" in key else physics)*value
            return total
        active=[key for key in losses if "init" not in key]
        if set(active)!=set(ACTIVE_KEYS):
            raise RuntimeError(f"Unexpected active loss keys: {active}; expected {ACTIVE_KEYS}")
        # Null matches the native convention (first eligible loss, here non-init).
        reference=active[0] if self.ref_key is None else self.ref_key
        idx=ACTIVE_KEYS.index(reference)
        current=int(self.reference_index.item())
        if current == -1:
            self.reference_index.fill_(idx)
        elif current != idx:
            raise RuntimeError("Reference loss changed during training or checkpoint restore")
        step_int=int(step)
        if (step_int>=self.start_step and (step_int-self.start_step)%self.update_freq==0
                and step_int!=int(self.last_update_step.item())):
            self._update(losses,step_int,reference)
        # Detached scalar weights are not optimized and never change pointwise lambda.
        for key,value in losses.items():
            if "init" in key:
                total=total+init*value
            else:
                total=total+physics*self.lmbda_ema[ACTIVE_KEYS.index(key)].detach().clone()*value
        return total

    def snapshot(self, step):
        def clean(v):
            return float(v) if math.isfinite(v) else None
        idx=int(self.reference_index.item())
        init,physics=phase_weights(step,self.device)
        return {
            "step":int(step), "last_update_step":int(self.last_update_step.item()),
            "ref_key":self.ref_key, "resolved_reference":ACTIVE_KEYS[idx] if idx>=0 else None,
            "last_update_applied":bool(self.last_applied.item()),
            "initialization_phase_weight":float(init.item()), "physics_phase_weight":float(physics.item()),
            "terms":{key:{"weight":float(w), "mean_abs_gradient":clean(g), "target":clean(t),
                           "effective_weight":float(physics.item())*float(w)}
                     for key,w,g,t in zip(ACTIVE_KEYS,self.lmbda_ema.detach().cpu().tolist(),
                                          self.last_means.cpu().tolist(),self.last_targets.cpu().tolist())}
        }
