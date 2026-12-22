"""One fixed TSONN subproblem per newly initialized L-BFGS optimizer."""

import torch
from torch import nn
from physics import gradient, frozen_fw, rhs, WT

DT, PDE, BC = 0.3, 100.0, 1.0


class Model(nn.Module):
    def __init__(self, param):
        super().__init__()
        layers = []
        for i in range(6):
            layers.extend(
                [nn.Linear(2 + int(param) if i == 0 else 128, 128), nn.Tanh()]
            )
        self.net = nn.Sequential(*layers, nn.Linear(128, 4))
        with torch.no_grad():
            self.net[-1].bias[
                3
            ] = -5.0  # Limit initial SA destruction at the first interior row.

    def forward(self, z):
        a = self.net(z)
        return torch.cat([a[:, :3], nn.functional.softplus(a[:, 3:])], 1)


def inputs(z, param, alpha=None):
    if alpha is None:
        if not param:
            raise ValueError("A fixed angle is required")
        angle = 10 * torch.rand_like(z[:, 0]) - 5
    else:
        angle = torch.full_like(z[:, 0], alpha)
    if param:
        z = torch.cat([z, angle[:, None] / 5], 1)
    return z, torch.deg2rad(angle)


class Subproblem:
    def __init__(self, model, grid, args):
        self.model = model
        self.re = args.re
        self.form = args.sa_form
        Z, M, H, d, _, w = grid

        def sample(z):
            return inputs(z, args.parametric, None if args.parametric else args.alpha)

        ny = Z.size(1) - 2
        ids = torch.randperm((Z.size(0) - 2) * ny, device=Z.device)[: args.points]
        idx = (ids // ny + 1, ids % ny + 1)
        z = sample(Z[idx])[0]
        self.ng = 4 * len(z)
        self.chunks = []
        for zz, m, h, dist in zip(
            *(x.split(args.chunk) for x in (z, M[idx], H[idx], d[idx]))
        ):
            zz = zz.detach().requires_grad_()
            old = model(zz)
            fw = frozen_fw(old, gradient(zz, m, h), dist, self.re)
            self.chunks.append((zz, m, h, dist, old.detach(), fw))
        inlet, ang = sample(Z[:, -1])
        self.target = torch.stack([ang.cos(), ang.sin(), torch.full_like(ang, 3)], 1)
        outlet = sample(torch.cat([Z[0, :-1], Z[-1, :-1]]))[0]
        wall = sample(Z[w:-w, 0])[0]
        cut = sample(Z[:w, 0])[0]
        paired = cut.clone()
        paired[:, 0] *= -1  # identical angle on both copies of each wake point
        parts = (inlet, outlet, wall, cut, paired)
        self.sizes = list(map(len, parts))
        self.bc = torch.cat(parts)
        with torch.no_grad():
            self.old_jump = self.boundaries()[-1]

    def boundaries(self):
        qi, qo, qw, ql, qr = self.model(self.bc).split(self.sizes)
        return qi[:, 1:] - self.target, qo[:, 0], qw[:, 1:], ql - qr

    def objective(self, backward=False):
        # Eqs. 5–7. Supervised q_n is the target. For the artificial interface
        # relax the jump as one unsupervised state, with zero steady jump.
        inlet, outlet, wall, jump = self.boundaries()
        known = torch.cat([inlet.flatten(), outlet, wall.flatten()])
        nb = known.numel() + jump.numel()
        weight = BC * (self.ng / nb) ** 0.5
        denom = self.ng + nb
        b = ((weight + 1 / DT) * known).square().sum()
        b = b + (weight * jump + (jump - self.old_jump) / DT).square().sum()
        b = b / denom
        if backward:
            b.backward()
        loss = b.detach()
        rms = [x.detach().square().mean().sqrt() for x in (inlet, outlet, wall, jump)]
        stats = loss.new_zeros(4)
        weights = loss.new_tensor([1, 1, 1, WT])
        for z, m, h, d, prev, fw in self.chunks:
            z.grad = None
            q = self.model(z)
            f = rhs(q, gradient(z, m, h), d, self.re, fw, self.form)
            part = (PDE * weights * f - (q - prev) / DT).square().sum() / denom
            if backward:
                part.backward()
            loss = loss + part.detach()
            stats += f.detach().square().sum(0)
            del q, f, part
        return loss, torch.cat([(stats / (self.ng // 4)).sqrt(), torch.stack(rms)])

    def step(self, inner):
        opt = torch.optim.LBFGS(
            self.model.parameters(), max_iter=inner, line_search_fn="strong_wolfe"
        )

        def closure():
            opt.zero_grad(set_to_none=True)
            loss = self.objective(True)[0]
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite L-BFGS trial")
            return loss

        opt.step(closure)
        loss, rms = self.objective()
        if not torch.isfinite(loss) or not torch.isfinite(rms).all():
            raise FloatingPointError("Nonfinite final state")
        return loss.item(), rms.tolist()
