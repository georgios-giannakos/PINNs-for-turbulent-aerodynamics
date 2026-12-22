"""Full-grid L-BFGS. Each trial step evaluates every distinct fluid node."""

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from grid import LEVELS, load
from mesh import Mesh
from physics import residuals

NAMES = ("mass", "momentum_x", "momentum_y", "energy", "sa")


def network(device):
    layers = []
    for i in range(6):
        layers.extend([nn.Linear(128 if i else 2, 128, dtype=torch.float64), nn.Tanh()])
    return nn.Sequential(*layers, nn.Linear(128, 5, dtype=torch.float64)).to(device)


def evaluate(model, mesh, chunk):
    def forward(x):
        if torch.is_grad_enabled():
            return checkpoint(model, x, use_reentrant=False)
        return model(x)

    raw = torch.cat([forward(x) for x in mesh.nodes.reshape(-1, 2).split(chunk)])
    q, coeff, cp, cf = mesh.project(raw.view(*mesh.nodes.shape[:2], 5))
    R = residuals(mesh, q)
    mse = R.square().mean(0)
    if not torch.isfinite(mse).all():
        raise FloatingPointError("Nonfinite PDE residuals")
    return mse, coeff, q, cp, cf


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("--level", choices=LEVELS, type=int, default=3)
    parser.add_argument("--steps", type=positive, required=True, help="Total L-BFGS iterations")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--chunk", type=positive, default=8192, help="MLP memory partition only")
    parser.add_argument("--save-every", type=positive, default=10)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    xy, sha = load(args.grid, args.level)
    mesh = Mesh(xy, args.device)
    model = network(args.device)
    opt = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=1,
        max_eval=26,  # initial closure plus up to 25 strong-Wolfe trials
        history_size=100,
        line_search_fn="strong_wolfe",
        tolerance_change=0.0,
        tolerance_grad=0.0,
    )
    out = args.output
    state = out / "latest.pt"
    config = {
        "level": args.level,
        "grid_sha256": sha,
        "seed": args.seed,
        "chunk": args.chunk,
        "nodes": mesh.d.numel(),
        "torch": str(torch.__version__),
        "device": args.device,
    }
    print(json.dumps(config), flush=True)
    start = 0
    if args.resume:
        saved = torch.load(state, weights_only=True, map_location=args.device)
        if saved["config"] != config:
            raise ValueError("Checkpoint grid, seed, chunk or runtime mismatch")
        start = saved["step"]
        if args.steps <= start:
            parser.error("--steps must exceed saved iteration")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        with (out / "history.csv").open() as f:
            rows = list(csv.reader(f))
        if len(rows) < start + 2 or int(rows[start + 1][0]) != start:
            raise ValueError("Missing checkpoint entry in history")
        if len(rows) > start + 2:
            # Preserve the log from an interrupted interval before replaying it.
            with tempfile.NamedTemporaryFile(
                dir=out, prefix="previous-", suffix=".csv", delete=False
            ) as archive:
                with (out / "history.csv").open("rb") as src:
                    shutil.copyfileobj(src, archive)
                print("Archived prior history", archive.name)
            with (out / "pending.csv").open("w", newline="") as log:
                csv.writer(log).writerows(rows[: start + 2])
            (out / "pending.csv").replace(out / "history.csv")
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    def closure():
        opt.zero_grad(set_to_none=True)
        loss = evaluate(model, mesh, args.chunk)[0].sum()
        loss.backward()
        if not all(torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError("Nonfinite network gradient")
        return loss

    @torch.no_grad()
    def report(step, writer):
        mse, coeff, q, cp, cf = evaluate(model, mesh, args.chunk)
        data = {
            "step": step,
            "loss": mse.sum().item(),
            **dict(zip(NAMES, mse.sqrt().tolist())),
            **{name: val.item() for name, val in coeff.items()},
        }
        if step == 0:
            writer.writerow(data.keys())
        writer.writerow(data.values())
        print(json.dumps(data), flush=True)
        if step % args.save_every == 0 or step == args.steps:
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "config": config,
                    "step": step,
                },
                out / "pending.pt",
            )
            (out / "pending.pt").replace(state)
            surface = torch.column_stack((mesh.w, cp, cf)).cpu().numpy()
            np.savetxt(
                out / "surface.csv", surface, delimiter=",", header="x,y,Cp,Cf_x", comments=""
            )
            if step == args.steps:
                np.savez(out / "fields.npz", xy=xy, rho_u_v_T_a=q.cpu().numpy(), step=step)

    with (out / "history.csv").open("a", newline="", buffering=1) as log:
        writer = csv.writer(log)
        if start == 0:
            report(0, writer)
        for step in range(start + 1, args.steps + 1):
            opt.step(closure)
            report(step, writer)


if __name__ == "__main__":
    main()
