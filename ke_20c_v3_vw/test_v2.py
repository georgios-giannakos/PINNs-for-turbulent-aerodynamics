# SPDX-License-Identifier: Apache-2.0
import ast
import importlib
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from turbulence_scaling import PositiveTurbulenceFields, inverse_softplus
from diagnostics import stats, diagnostic_sets, diagnostic_outputs, summarize, read_native_npz


class V2Tests(unittest.TestCase):
    def test_shift_and_representative_values(self):
        k,ep=1.5e-6,1.215e-7
        model=PositiveTurbulenceFields(k,ep)
        zeros=torch.zeros(1,dtype=torch.float64,requires_grad=True)
        out=model({"k_star":zeros,"ep_star":zeros})
        self.assertAlmostEqual(out["k"].item()/k,1.,places=12)
        self.assertAlmostEqual(out["ep"].item()/ep,1.,places=12)
        z1=inverse_softplus((1e-3-model.floor)/model.k_scale)-model.k_shift
        z2=inverse_softplus((1e-2-model.floor)/model.ep_scale)-model.ep_shift
        self.assertLess(z1,10)
        self.assertLess(z2,15)
        out=model({"k_star":torch.tensor([z1],dtype=torch.float64),"ep_star":torch.tensor([z2],dtype=torch.float64)})
        self.assertAlmostEqual(out["k"].item(),1e-3,places=12)
        self.assertAlmostEqual(out["ep"].item(),1e-2,places=12)

    def test_positive_and_second_derivative(self):
        m=PositiveTurbulenceFields(1.5e-6,1.215e-7)
        x=torch.tensor([-100.,0.,12.,100.],dtype=torch.float64,requires_grad=True)
        for v in m({"k_star":x,"ep_star":x}).values():
            self.assertTrue(torch.all(v>0))
            g=torch.autograd.grad(v.sum(),x,create_graph=True)[0]
            h=torch.autograd.grad(g.sum(),x)[0]
            self.assertTrue(torch.isfinite(g).all() and torch.isfinite(h).all())
            self.assertGreater(g[1].item(),0)

    def test_diagnostic_stats(self):
        result=stats([1,2],[2,3])
        self.assertEqual(result["integral_square"],14.)
        self.assertAlmostEqual(result["area_rms"],np.sqrt(14/5))
        self.assertEqual(stats([np.nan,1])["nonfinite"],1)
        self.assertIsNone(stats([np.nan,1])["rms"])

    def test_fixed_diagnostics(self):
        class Geo:
            def sample_interior(self,n,rand_seed,parameterization):
                rng=np.random.default_rng(rand_seed)
                out={k:rng.random((n,1)).astype(np.float32) for k in ("x","y")}
                out.update({k:np.full((n,1),v,np.float32) for k,v in {"area":1/n,"alpha":0,"camber":0,"thickness":.12}.items()})
                return out
        g=Geo()
        p=SimpleNamespace(param_ranges={"alpha":(0,0),"camber":(0,0),"thickness":(.12,.12)})
        a=diagnostic_sets(g,g,p,(-20,21,-20,20),-.32,92821,20,10)
        b=diagnostic_sets(g,g,p,(-20,21,-20,20),-.32,92821,20,10)
        for name in a:
            for k in a[name]: np.testing.assert_array_equal(a[name][k],b[name][k])
        self.assertFalse(np.array_equal(a["diag_near"]["x"],a["diag_far"]["x"]))
        self.assertAlmostEqual(a["diag_top_bot"]["area"].sum(),82.,places=4)
        self.assertAlmostEqual(a["diag_outlet"]["area"].sum(),40.,places=4)
        self.assertEqual(diagnostic_outputs("diag_near")[1],True)
        self.assertEqual(diagnostic_outputs("diag_inlet")[1],False)

    def test_native_npz_and_boundary_summary(self):
        data={k:np.ones((2,1)) for k in ("u","k","ep","nu_t_over_nu","area")}
        data.update(v=np.zeros((2,1)),k_bc_rel=np.ones((2,1)),ep_bc_rel=-np.ones((2,1)))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"diag_inlet.npz"
            np.savez(path,data)
            result=summarize(read_native_npz(path),"diag_inlet")
        self.assertEqual(result["residuals"]["u"]["rms"],0.)
        self.assertEqual(result["residuals"]["k_bc_rel"]["rms"],1.)
        self.assertEqual(result["residuals"]["ep_bc_rel"]["integral_square"],2.)

    def test_import_has_no_cuda_side_effect(self):
        original=os.environ.get("CUDA_VISIBLE_DEVICES")
        import cloud_io
        import preview_sampling
        importlib.reload(cloud_io)
        importlib.reload(preview_sampling)
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"),original)

    def test_normalized_boundary_targets(self):
        tree=ast.parse((Path(__file__).parent/"airfoil_ke_corrected.py").read_text())
        sets=[]
        for node in ast.walk(tree):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=="PointwiseBoundaryConstraint":
                kw={k.arg:k.value for k in node.keywords}
                sets.append({k.value for k in kw["outvar"].keys})
        self.assertEqual(sets.count({"u","v","k_bc_rel","ep_bc_rel"}),2)
        self.assertIn({"u","v","k_wall_scaled"},sets)


if __name__=="__main__": unittest.main(verbosity=2)
