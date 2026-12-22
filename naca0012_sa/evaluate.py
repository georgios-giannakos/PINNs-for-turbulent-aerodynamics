"""Export a complete field and integrated loads from a saved TSONN state."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from mesh import grid
from solver import Model, inputs
from train import FORMAT, surface


def loads(table, alpha):
    # Clockwise contour from lower TE to upper TE. The outward airfoil normal
    # times ds is (-dy, dx). Cf uses a downstream tangent on each side.
    xy = table[:, :2]
    dl = np.diff(xy, axis=0)
    cp, cf = (0.5 * (table[1:, 2:4] + table[:-1, 2:4])).T
    pressure = cp @ np.stack([dl[:, 1], -dl[:, 0]], 1)
    viscous = (np.sign(dl[:, 0]) * cf) @ dl
    c, s = np.cos(np.deg2rad(alpha)), np.sin(np.deg2rad(alpha))
    axes = np.array([[c, -s], [s, c]])
    cdp, clp = pressure @ axes
    cdv, clv = viscous @ axes
    return dict(
        CL=float(clp + clv), CD=float(cdp + cdv), CDp=float(cdp), CDv=float(cdv)
    )


def evaluate(folder, alpha):
    ck = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
    if ck.get("format") != FORMAT:
        raise ValueError("Incompatible checkpoint")
    a = argparse.Namespace(**ck["args"])
    if alpha is None:
        alpha = 0.0 if a.parametric else a.alpha
    if (a.parametric and not -5 <= alpha <= 5) or (
        not a.parametric and alpha != a.alpha
    ):
        raise ValueError("Angle outside the trained case")
    torch.set_default_dtype(torch.float64)
    model = Model(a.parametric)
    model.load_state_dict(ck["model"])
    model.eval()
    *fields, w = grid()
    g = tuple(map(torch.as_tensor, fields)) + (w,)
    wall = surface(model, g, a, alpha)
    z, _, _, d, xy, _ = g
    with torch.no_grad():
        zz = inputs(z.reshape(-1, 2), a.parametric, alpha)[0]
        q = torch.cat([model(piece) for piece in zz.split(2048)]).view(*d.shape, 4)
        p, u, v, n = q.numpy().transpose(2, 0, 1)
        nt = n**4 / (n**3 + 7.1**3)
    prefix = folder / f"step_{ck['step']}_alpha_{alpha:g}"
    np.savez_compressed(
        str(prefix) + ".npz",
        x=xy[:, :, 0].numpy(),
        y=xy[:, :, 1].numpy(),
        d=d.numpy(),
        p=p,
        u=u,
        v=v,
        nu_hat=n,
        nu_t_over_nu=nt,
    )
    summary = dict(
        step=ck["step"],
        alpha=alpha,
        Re=a.re,
        sa_form=a.sa_form,
        max_yplus=float(wall[:, -1].max()),
        wall_speed_max=float(np.hypot(wall[:, 4], wall[:, 5]).max()),
        cp_range=float(np.ptp(wall[:, 2])),
        **loads(wall, alpha),
    )
    data = json.dumps(summary, indent=2, allow_nan=False)
    Path(str(prefix) + ".json").write_text(data)
    print(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--alpha", type=float)
    options = parser.parse_args()
    evaluate(options.folder, options.alpha)
