"""Train fixed-angle or parametric NACA 0012 TSONN from the paper."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from mesh import grid
from solver import Model, Subproblem, inputs
from physics import gradient

HISTORY = "step,loss,mass_rms,mx_rms,my_rms,sa_rms,inlet_rms,outlet_rms,wall_rms,jump_rms".split(
    ","
)
FORMAT = "cao-tsonn-1"


def surface(model, g, args, alpha):
    Z, M, H, d, xy, w = g
    wall = Z[w:-w, 0]
    z = inputs(wall, args.parametric, alpha)[0].detach().requires_grad_()
    p, u, v, n = model(z).unbind(1)
    D = gradient(z, M[w:-w, 0], H[w:-w, 0])
    normal = torch.nn.functional.normalize(M[w:-w, 0, 1, :], dim=1)
    tangent = torch.stack([normal[:, 1], -normal[:, 0]], 1) * wall[:, 0:1].sign()
    dn = torch.stack([(torch.stack(D(b), 1) * normal).sum(1) for b in (u, v)], 1)
    cf = 2 * (dn * tangent).sum(1) / args.re
    yplus = args.re * d[w:-w, 1] * (cf.abs() / 2).sqrt()
    table = torch.cat([xy[w:-w, 0], torch.stack([2 * p, cf, u, v, n, yplus], 1)], 1)
    if not torch.isfinite(table).all():
        raise FloatingPointError("Nonfinite surface")
    return table.detach().cpu().numpy()


def save(out, step, args, model, g, rows):
    for alpha in (range(-5, 6) if args.parametric else [args.alpha]):
        table = surface(model, g, args, alpha)
        np.savetxt(
            out / f"surface_{alpha:g}.csv",
            table,
            delimiter=",",
            header="x,y,Cp,Cf,u,v,nu_hat,yplus_first",
            comments="",
        )
    tmp = out / "tmp.pt"
    torch.save(
        dict(
            format=FORMAT,
            step=step,
            args=vars(args),
            model=model.state_dict(),
            history=rows,
        ),
        tmp,
    )
    tmp.replace(out / "latest.pt")


def train(a):
    torch.manual_seed(a.seed)
    torch.set_default_dtype(torch.float64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model(a.parametric).to(device)
    out = Path(a.out)
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    if a.resume:
        ck = torch.load(out / "latest.pt", map_location=device, weights_only=True)
        if ck.get("format") != FORMAT:
            raise ValueError("Incompatible checkpoint")
        for key in ("parametric", "re", "alpha", "seed", "inner", "points", "sa_form"):
            if ck["args"][key] != vars(a)[key]:
                raise ValueError(f"Checkpoint mismatch: {key}")
        model.load_state_dict(ck["model"])
        rows = ck["history"]
        if a.outer <= len(rows):
            raise ValueError("--outer must exceed the checkpoint step")
    elif any(out.iterdir()):
        raise FileExistsError("Use --resume or an empty --out")
    *fields, w = grid()
    g = tuple(torch.as_tensor(x, device=device) for x in fields) + (w,)
    config = {
        **vars(a),
        "device": str(device),
        "torch": str(torch.__version__),
        "format": FORMAT,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(config, flush=True)
    if a.sa_form == "printed":
        print(
            "Eq. (3) as printed: diffusion enters negatively. Use --sa-form standard for conventional SA.",
            flush=True,
        )
    # Restore history with the checkpoint, discarding uncheckpointed rows after interruptions.
    with (out / "history.csv").open("w", newline="", buffering=1) as file:
        log = csv.writer(file)
        log.writerow(HISTORY)
        log.writerows(rows)
        print(*HISTORY, flush=True)
        for step in range(len(rows) + 1, a.outer + 1):
            torch.manual_seed(a.seed + step)
            problem = Subproblem(model, g, a)
            loss, rms = problem.step(a.inner)
            row = [step, loss, *rms]
            rows.append(row)
            log.writerow(row)
            print(step, *("%.5g" % v for v in row[1:]), flush=True)
            if step % a.save_every == 0 or step == a.outer:
                save(out, step, a, model, g, rows)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    for name, value in dict(
        outer=1000,
        inner=20,
        points=20000,
        chunk=1024,
        re=100000.0,
        alpha=5.0,
        seed=7,
        save_every=20,
        out="runs/cao",
    ).items():
        p.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    p.add_argument("--sa-form", choices=["printed", "standard"], default="printed")
    for name in ("parametric", "resume"):
        p.add_argument("--" + name, action="store_true")
    a = p.parse_args()
    if (
        min(a.chunk, a.inner, a.outer, a.points, a.re, a.save_every) <= 0
        or a.points > 398 * 98
        or not np.isfinite([a.alpha, a.re]).all()
    ):
        p.error("Invalid training parameters")
    return a


if __name__ == "__main__":
    train(arguments())
