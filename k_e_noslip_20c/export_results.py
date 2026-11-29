#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export only PhysicsNeMo-Sym airfoil constraints/inferencers, without training.

Place next to airfoil_ke_corrected.py / airfoil_ns.py and conf/.
Requires the same PhysicsNeMo-Sym, PyTorch, Warp and VTK environment as training.
Run in a separate, single-process Python invocation; CPU is the default.
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

MODEL_MODULES = {"ke": "airfoil_ke_corrected", "ns": "airfoil_ns"}
EXPECTED_MODELS = {
    "ke": {"flow_network", "p_network", "k_network", "ep_network"},
    "ns": {"flow_network"},
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODEL_MODULES, default="ke")
    p.add_argument("--checkpoint", required=True, type=Path,
                   help="Directory containing all network .pth files from one run")
    p.add_argument("--out", type=Path, help="New output directory (default: CHECKPOINT/export_cpu or export_gpu)")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--batch-size", type=int, default=512,
                   help="Evaluation chunk size; does NOT change sampling point counts")
    p.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--epoch", type=int, default=0,
                   help="Collocation cache epoch (0 = original seeds; NOT optimizer step)")
    p.add_argument("--only", choices=("both", "constraints", "inferencers"), default="both")
    p.add_argument("--config-path", type=Path, help="Optional alternative Hydra configuration directory")
    p.add_argument("--config-name", help="Optional alternative Hydra config name (without .yaml)")
    p.add_argument("overrides", nargs="*", help="Original Hydra overrides, e.g. custom.reynolds_number=6000000")
    a = p.parse_args()
    if a.batch_size < 1 or a.threads < 1 or a.epoch < 0:
        p.error("batch-size/threads must be positive; epoch must be nonnegative")
    a.checkpoint = a.checkpoint.resolve()
    if not a.checkpoint.is_dir():
        p.error(f"Checkpoint directory not found: {a.checkpoint}")
    a.out = (a.out or a.checkpoint / ("export_cpu" if a.device == "cpu" else "export_gpu")).resolve()
    if a.out == a.checkpoint or a.out.exists():
        p.error(f"Output must be a NEW directory: {a.out}")
    if a.config_path is not None:
        a.config_path = a.config_path.resolve()
        if not a.config_path.is_dir():
            p.error(f"Config path not found: {a.config_path}")
    return a


def as_numpy(data):
    return {key: value.detach().cpu().numpy() for key, value in data.items()}


def evaluate(model, inputs, batch_size, device, requires_grad):
    """Use the original graph and AD; chunk only the evaluation, not sampling."""
    import numpy as np
    import torch

    n = len(inputs["x"])
    if n == 0 or any(len(v) != n for v in inputs.values()):
        raise ValueError("Invalid or inconsistent input lengths")
    result = {}
    for i in range(0, n, batch_size):
        with torch.set_grad_enabled(requires_grad):
            batch = {}
            for key, value in inputs.items():
                t = torch.as_tensor(value[i:i + batch_size], device=device).detach()
                if requires_grad and t.is_floating_point():
                    t.requires_grad_(True)
                batch[key] = t
            # Graph.forward can modify the input dictionary in-place.
            pred = model(dict(batch))
            for key, value in as_numpy(pred).items():
                result.setdefault(key, []).append(value)
        del batch, pred
    return {key: np.concatenate(parts, axis=0) for key, parts in result.items()}


def save_data(data, base, native_np=False):
    import numpy as np
    from physicsnemo.sym.utils.io.vtk import var_to_polyvtk

    # Keep native VTP fields, including true_, pred_, lambda_, area and normals.
    for key, value in data.items():
        if not np.isfinite(value).all():
            print(f"WARNING: {base.name}: non-finite values in {key}", flush=True)
    var_to_polyvtk(data, str(base))
    # Native inferencer NPZ contains a single dictionary in arr_0.
    if native_np:
        np.savez(str(base), data)
    else:
        np.savez(str(base), **data)


def export_domain(args, cfg, domain, caches):
    import torch
    from omegaconf import OmegaConf
    from physicsnemo.sym.distributed import DistributedManager

    manager = DistributedManager()
    device = torch.device(manager.device)
    if manager.distributed or device.type != args.device:
        raise RuntimeError(f"Expected single-process {args.device}; got {device}")
    torch.set_num_threads(args.threads)
    models = domain.get_saveable_models()
    names = {m.name for m in models}
    if names != EXPECTED_MODELS[args.model]:
        raise RuntimeError(f"Unexpected network names: {names}; expected {EXPECTED_MODELS[args.model]}")
    # Validate ALL checkpoints before writing anything. Never silently export random weights.
    files = [args.checkpoint / m.checkpoint_filename for m in models]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise FileNotFoundError("Missing checkpoint(s): " + ", ".join(missing))
    for m, f in zip(models, files):
        print(f"Loading {f} -> {device}", flush=True)
        m.load(str(args.checkpoint), map_location=device)
        m.eval()
        # Freeze parameters, not x/y: spatial derivatives still need autograd.
        for param in m.parameters():
            param.requires_grad_(False)

    for cache in caches:
        cache.reset(args.epoch)
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "model": args.model, "device": str(device), "checkpoint": str(args.checkpoint),
        "checkpoint_files": [f.name for f in files], "sampling_epoch": args.epoch,
        "resample_interval_steps": int(cfg.custom.resample_interval_steps),
        "evaluation_batch_size": args.batch_size, "training_performed": False,
        "constraints": {}, "inferencers": {},
        "sampling_note": "Geometric resampling only; historical RAD batches are not reconstructed. See rad_latest from training.",
    }
    OmegaConf.save(cfg, args.out / "export_config.yaml", resolve=True)

    if args.only in ("both", "constraints"):
        folder = args.out / "constraints"
        folder.mkdir()
        for name, constraint in domain.constraints.items():
            print(f"Constraint: {name}", flush=True)
            invar, target, weights = next(constraint.dataloader)
            model = constraint.model.eval()
            pred = evaluate(model, invar, args.batch_size, device, True)
            data = {**as_numpy(invar),
                    **{"true_" + k: v for k, v in as_numpy(target).items()},
                    **{"pred_" + k: v for k, v in pred.items()},
                    **{"lambda_" + k: v for k, v in as_numpy(weights).items()}}
            save_data(data, folder / name)
            manifest["constraints"][name] = len(data["x"])

    if args.only in ("both", "inferencers"):
        import numpy as np
        folder = args.out / "inferencers"
        folder.mkdir()
        for name, inferencer in domain.inferencers.items():
            print(f"Inferencer: {name}", flush=True)
            model = inferencer.model.eval()
            # Iterate native dataloader: retain exact inference points and input fields.
            collected = {}
            for (invar,) in inferencer.dataloader:
                pred = evaluate(model, invar, args.batch_size, device, inferencer.requires_grad)
                for key, value in {**as_numpy(invar), **pred}.items():
                    collected.setdefault(key, []).append(value)
            data = {key: np.concatenate(parts, axis=0) for key, parts in collected.items()}
            if not data:
                raise RuntimeError(f"Empty inference dataset: {name}")
            save_data(data, folder / name, native_np=True)
            manifest["inferencers"][name] = len(data["x"])

    (args.out / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nExport complete: {args.out}", flush=True)


def main():
    args = parse_args()
    # Must be set before importing torch / PhysicsNeMo / Warp.
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("HYDRA_FULL_ERROR", "1")
    for var in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "OMPI_COMM_WORLD_RANK", "SLURM_PROCID", "MODEL_PARALLEL_SIZE"):
        os.environ.pop(var, None)
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if args.device == "cpu":
        # Some PhysicsNeMo-Sym Graph.forward versions call NVTX even on CPU.
        # Disable only profiling markers in this isolated export process.
        torch.cuda.nvtx.range_push = lambda *a, **k: None
        torch.cuda.nvtx.range_pop = lambda *a, **k: None

    module = importlib.import_module(MODEL_MODULES[args.model])
    original_geometry = module.AirfoilInChannel

    def geometry(*a, **kw):
        kw["device"] = "cpu" if args.device == "cpu" else "cuda:0"
        return original_geometry(*a, **kw)

    class ExportOnlySolver:
        """Adapter for both original entrypoints; never instantiate a training solver."""
        def __init__(self, cfg, domain, caches, interval):
            self.cfg, self.domain, self.caches = cfg, domain, caches
            self.exported = False

        def solve(self):
            export_domain(args, self.cfg, self.domain, self.caches)
            self.exported = True

        def eval(self):
            # airfoil_ns.py also calls eval() after solve(); avoid duplicate exports.
            if not self.exported:
                self.solve()

    # Reuse the original @physicsnemo.sym.main decorator and its configuration
    # callbacks. Keep its temporary Hydra bookkeeping separate from training files.
    with tempfile.TemporaryDirectory(prefix="airfoil_export_") as tmp:
        hydra_args = [str(Path(module.__file__).resolve())]
        if args.config_path:
            hydra_args.extend(["--config-path", str(args.config_path)])
        if args.config_name:
            hydra_args.extend(["--config-name", args.config_name])
        hydra_args += args.overrides + [
            f"device={args.device}", "cuda_graphs=false", "jit=false",
            "amp.enabled=false", "graph.func_arch=false", "hydra.job.chdir=false",
            f"hydra.run.dir={tmp}",
        ]
        with patch.object(sys, "argv", hydra_args), \
             patch.object(module, "AirfoilInChannel", geometry), \
             patch.object(module, "InferenceScheduledResamplingSolver", ExportOnlySolver):
            module.run()
    if not (args.out / "export_manifest.json").is_file():
        raise RuntimeError("Export did not complete; inspect the preceding error/output")


if __name__ == "__main__":
    main()
