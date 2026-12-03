# SPDX-License-Identifier: Apache-2.0
"""Fixed diagnostic sampling and loss summaries; not part of the objective."""
import json
from pathlib import Path
import numpy as np
from graded_sampling import fixed_parameters

PDE_KEYS = ("continuity", "momentum_x", "momentum_y", "k_equation", "ep_equation")
FIELDS = ("u", "v", "p", "k", "ep", "nu_t_over_nu")
DIAGNOSTIC_NAMES = ("diag_near", "diag_far", "diag_inlet", "diag_outlet", "diag_top_bot", "diag_upstream")


def diagnostic_sets(near, far, params, outer, upstream_end, seed, n, nb):
    if n < 1 or nb < 2 or nb % 2:
        raise ValueError("Diagnostic region count must be positive; boundary count positive/even")
    x0,x1,y0,y1 = outer
    values = fixed_parameters(params)
    def line(x,y,measure=None):
        x,y=np.broadcast_arrays(x,y)
        d={k:np.asarray(v,dtype=np.float32).reshape(-1,1) for k,v in (("x",x),("y",y))}
        for key,val in values.items():
            d[key]=np.full_like(d["x"],val)
        if measure is not None:
            d["area"]=np.full_like(d["x"],measure/len(d["x"]))
        return d
    def midpoints(a,b,count):
        return a+(b-a)*(np.arange(count)+0.5)/count
    sets={}
    seeds=np.random.SeedSequence(seed).generate_state(2)
    for name,geo,sd in (("diag_near",near,seeds[0]),("diag_far",far,seeds[1])):
        raw=geo.sample_interior(n,rand_seed=int(sd)%2147483647,parameterization=params)
        sets[name]={k:raw[k] for k in ("x","y","area","alpha","camber","thickness")}
    sets["diag_inlet"]=line(x0,midpoints(y0,y1,nb),y1-y0)
    sets["diag_outlet"]=line(x1,midpoints(y0,y1,nb),y1-y0)
    xx=midpoints(x0,x1,nb//2)
    sets["diag_top_bot"]=line(np.tile(xx,2),np.repeat([y0,y1],nb//2),2*(x1-x0))
    sets["diag_upstream"]=line(np.linspace(x0,upstream_end,nb),0.0)
    return sets


def diagnostic_outputs(name):
    if name in ("diag_near","diag_far"):
        return list(FIELDS+PDE_KEYS), True
    if name in ("diag_inlet","diag_top_bot"):
        return list(FIELDS+("k_bc_rel","ep_bc_rel")), False
    if name in ("diag_upstream","diag_outlet"):
        return list(FIELDS), False
    raise ValueError(name)


def stats(values, area=None):
    v=np.asarray(values,dtype=np.float64).reshape(-1)
    if not len(v): raise ValueError("Empty diagnostic field")
    good=np.isfinite(v)
    out={"n":len(v),"nonfinite":int((~good).sum())}
    if not good.all():
        return dict(out,min=None,max=None,mean=None,rms=None,integral_square=None,area_rms=None)
    out.update(min=float(v.min()),max=float(v.max()),mean=float(v.mean()),
               rms=float(np.sqrt(np.mean(v*v))),integral_square=None,area_rms=None)
    if area is not None:
        a=np.asarray(area,dtype=np.float64).reshape(-1)
        if len(a)!=len(v) or not np.isfinite(a).all() or np.any(a<=0):
            raise ValueError("Invalid diagnostic quadrature")
        integral=float(np.sum(a*v*v))
        out.update(integral_square=integral,area_rms=float(np.sqrt(integral/a.sum())))
    return out


def read_native_npz(path):
    # Native PhysicsNeMo NPZ contains a pickled dict. Only load trusted,
    # locally generated training outputs, never third-party NPZ files.
    with np.load(path,allow_pickle=True) as f:
        return f["arr_0"].item() if "arr_0" in f.files else {k:f[k] for k in f.files}


def summarize(data,name):
    a=data.get("area")
    fields={k:stats(data[k],a) for k in ("k","ep","nu_t_over_nu")}
    if name in ("diag_near","diag_far"):
        residuals={k:data[k] for k in PDE_KEYS}
    elif name in ("diag_inlet","diag_top_bot"):
        residuals={"u":data["u"]-1,"v":data["v"],"k_bc_rel":data["k_bc_rel"],"ep_bc_rel":data["ep_bc_rel"]}
    elif name=="diag_outlet":
        residuals={"p":data["p"]}
    elif name=="boundary_1":
        residuals={"u":data["u"],"v":data["v"],"k_wall_scaled":data["k_wall_scaled"]}
    else:
        residuals={}
    return {"fields":fields,"residuals":{k:stats(v,a) for k,v in residuals.items()},
            "area_sum":None if a is None else float(np.sum(a,dtype=np.float64))}


def record_diagnostics(network_dir,step):
    root=Path(network_dir)
    groups={name:summarize(read_native_npz(root/"inferencers"/(name+".npz")),name)
            for name in (*DIAGNOSTIC_NAMES,"boundary_1")}
    record={"step":int(step),"groups":groups}
    with (root/"diagnostics_history.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(record,allow_nan=False)+"\n")
    for name,g in groups.items():
        metrics={k:v["area_rms"] if v["area_rms"] is not None else v["rms"]
                 for k,v in g["residuals"].items()}
        nonfinite=sum(v["nonfinite"] for v in (*g["fields"].values(),*g["residuals"].values()))
        print(f"[diagnostics step {step}] {name}: residual RMS={metrics}; nu_t/nu min,max="
              f"{g['fields']['nu_t_over_nu']['min']},{g['fields']['nu_t_over_nu']['max']}; nonfinite={nonfinite}",flush=True)
    return record
