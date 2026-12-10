# SPDX-License-Identifier: Apache-2.0
"""Read-only, per-PDE parameter-gradient diagnostics on fixed independent points."""
import csv
import json
import math
from pathlib import Path
import numpy as np
import torch

from diagnostics import PDE_KEYS, read_native_npz
from normalization import region_measure

INPUT_KEYS = ("x", "y", "alpha", "camber", "thickness", "area")


def parameter_union(models):
    result = []
    seen = set()
    for model in models:
        for p in model.parameters():
            if p.requires_grad and id(p) not in seen:
                result.append(p)
                seen.add(id(p))
    if not result:
        raise RuntimeError("No trainable parameters in diagnostic PDE graphs")
    return result


def accumulate_equation_gradients(model, data, params, chunk_size, divisor, equations=PDE_KEYS):
    """Sum gradient vectors over chunks BEFORE taking norms (not mean chunk norms).
    Use the same squared residual, unit lambda and fixed measure as training.
    CPU accumulation in float64; no .backward(), optimizer step or .grad mutation.
    """
    if chunk_size < 1 or not math.isfinite(divisor) or divisor <= 0:
        raise ValueError("Invalid gradient diagnostic chunk size or divisor")
    n = len(data["x"])
    if n < 1 or any(len(data[key]) != n for key in INPUT_KEYS):
        raise ValueError("Inconsistent diagnostic input length")
    area = np.asarray(data["area"])
    if not np.isfinite(area).all() or np.any(area <= 0):
        raise ValueError("Invalid diagnostic area")
    device, dtype = params[0].device, params[0].dtype
    # Allocate only for parameter/equation pairs that actually receive gradients.
    accum = {key: [None]*len(params) for key in equations}
    losses = dict.fromkeys(equations, 0.0)
    with torch.enable_grad(), torch.autocast(device_type=device.type, enabled=False):
        for i in range(0,n,chunk_size):
            batch = {key: torch.as_tensor(data[key][i:i+chunk_size],device=device,dtype=dtype)
                     .detach().requires_grad_(key != "area") for key in INPUT_KEYS}
            pred = model(dict(batch))
            for j,key in enumerate(equations):
                value = pred[key]
                if value.shape != batch["area"].shape:
                    raise RuntimeError(f"Unexpected residual shape: {key}: {value.shape}")
                term = (batch["area"]*value.square()).sum()/divisor
                losses[key] += float(term.detach().cpu())
                if not term.requires_grad:
                    continue
                deriv = torch.autograd.grad(term,params,allow_unused=True,
                                            retain_graph=j < len(equations)-1)
                for k,g in enumerate(deriv):
                    if g is None:
                        continue
                    v = g.detach().to(device="cpu",dtype=torch.float64)
                    if accum[key][k] is None:
                        accum[key][k] = v.clone()
                    else:
                        accum[key][k].add_(v)
                del deriv
            del pred,batch,value,term
    return losses,accum


def vector_norm(parts, parameter_count):
    connected = sum(v.numel() for v in parts if v is not None)
    if not all(torch.isfinite(v).all().item() for v in parts if v is not None):
        return {"l2":None,"rms":None,"connected_parameters":connected,"nonfinite":True}
    squared = sum(float(v.square().sum()) for v in parts if v is not None)
    l2 = math.sqrt(squared)
    return {"l2":l2,"rms":l2/math.sqrt(parameter_count),"connected_parameters":connected,"nonfinite":False}


def phase_weight(step):
    # Same float32 expression as v2/v3 CustomSum.
    return float(1-(torch.tanh((20000-torch.tensor(float(step),dtype=torch.float32))*.0005)+1)*.5)


def record_gradient_norms(domain,caches,cfg,network_dir,step):
    root=Path(network_dir)
    region_names=("interior_near_field","interior_far_field")
    full = 'interior_full_field' in domain.constraints
    models=([domain.constraints['interior_full_field'].model]*2 if full else
            [domain.constraints[name].model for name in region_names])
    params=parameter_union(models)
    pcount=sum(p.numel() for p in params)
    lookup={c.name:c for c in caches}
    chunk=int(cfg.custom.gradient_batch_size)
    # Fixed independent inference sets, not training caches and not RAD selections.
    source_names=("diag_near","diag_far")
    phase=phase_weight(step)
    record={"step":int(step),"physics_phase_weight":phase,"parameter_count":pcount,
            "sampling":"fixed independent diag_near/diag_far points","regions":{},
            "objective":"full_field_mean" if full else "regional_means"}
    combined={key:[None]*len(params) for key in PDE_KEYS}
    combined_losses=dict.fromkeys(PDE_KEYS,0.0)
    def metric(loss,parts):
        m=vector_norm(parts,pcount)
        m["loss"]=float(loss) if math.isfinite(loss) else None
        m["phase_weighted_l2"]=None if m["l2"] is None else phase*m["l2"]
        return m
    for name,model,source in zip(region_names,models,source_names):
        raw=read_native_npz(root/"inferencers"/(source+".npz"))
        data={key:raw[key] for key in INPUT_KEYS}
        divisor=(lookup['interior_full_field'].source.area if full else
                 region_measure(lookup[name].source,bool(cfg.custom.normalize_interior_by_area)))
        losses,vec=accumulate_equation_gradients(model,data,params,chunk,divisor)
        record["regions"][name]={"points":len(data["x"]),"divisor":divisor,
                                "equations":{key:metric(losses[key],vec[key]) for key in PDE_KEYS}}
        for key in PDE_KEYS:
            combined_losses[key]+=losses[key]
            for i,v in enumerate(vec[key]):
                if v is None:
                    continue
                if combined[key][i] is None:
                    combined[key][i]=v
                else:
                    combined[key][i].add_(v)
        del vec
    record["combined"]={key:metric(combined_losses[key],combined[key]) for key in PDE_KEYS}
    with (root/"gradient_history.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(record,allow_nan=False)+"\n")
    # A CSV in inferencers is also picked up by the existing 50k archive hook.
    with (root/"inferencers"/"gradient_norms_latest.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["step","region","equation","loss","gradient_l2","gradient_rms","phase_weighted_l2","connected_parameters","nonfinite"])
        groups={name:g["equations"] for name,g in record["regions"].items()}
        groups["combined"]=record["combined"]
        for name,group in groups.items():
            for key,m in group.items():
                w.writerow([step,name,key,m["loss"],m["l2"],m["rms"],m["phase_weighted_l2"],m["connected_parameters"],m["nonfinite"]])
    print(f"[gradient step {step}] combined PDE gradient L2: "+str({k:v["l2"] for k,v in record["combined"].items()}),flush=True)
    return record
