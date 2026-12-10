# SPDX-License-Identifier: Apache-2.0
"""CPU regressions; real PhysicsNeMo smoke is a separate required test."""
import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from normalization import reference_scales, region_measure
from gradient_diagnostics import accumulate_equation_gradients, parameter_union, vector_norm, phase_weight


class V3Tests(unittest.TestCase):
    def test_reference_scales(self):
        k, ep = 1.5e-6, 1.215e-7
        self.assertEqual(reference_scales(k,ep),(k,ep))
        self.assertEqual(reference_scales(k,ep,"v2"),(1e-3,1e-2))
        self.assertEqual(reference_scales(k,ep,"freestream",2,3),(2*k,3*ep))
        with self.assertRaises(ValueError): reference_scales(k,ep,"freestream",0,1)
        with self.assertRaises(ValueError): reference_scales(k,ep,"unknown")

    def test_exact_area_not_sample_area(self):
        mesh=SimpleNamespace(near=SimpleNamespace(area=1.5),far=SimpleNamespace(area=1638.4))
        for name,value in (("near",1.5),("far",1638.4)):
            geo=SimpleNamespace(mesh=mesh,region=name)
            self.assertEqual(region_measure(geo),value)
            self.assertEqual(region_measure(geo,False),1.)

    def test_gradient_chunks_and_existing_grad(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w=torch.nn.Parameter(torch.tensor(2.,dtype=torch.float64))
                self.b=torch.nn.Parameter(torch.tensor(-.5,dtype=torch.float64))
                self.unused=torch.nn.Parameter(torch.tensor(3.,dtype=torch.float64))
            def forward(self,d):
                x=d["x"]
                u=self.w*x**3+self.b*x
                ux=torch.autograd.grad(u.sum(),x,create_graph=True)[0]
                uxx=torch.autograd.grad(ux.sum(),x,create_graph=True)[0]
                return {"a":uxx,"b":u}
        m=Model()
        x=np.linspace(-1,1,13)[:,None]
        area=np.linspace(.1,.3,13)[:,None]
        d={k:np.zeros_like(x) for k in ("y","alpha","camber","thickness")}
        d.update(x=x,area=area)
        m.w.grad=torch.tensor(123.,dtype=torch.float64)
        params=parameter_union([m,m])
        self.assertEqual(len(params),3)
        la,ga=accumulate_equation_gradients(m,d,params,4,3.,("a","b"))
        lb,gb=accumulate_equation_gradients(m,d,params,13,3.,("a","b"))
        for key in ("a","b"):
            self.assertAlmostEqual(la[key],lb[key],places=10)
            for a,b in zip(ga[key],gb[key]):
                if a is None:
                    self.assertIsNone(b)
                else:
                    torch.testing.assert_close(a,b)
        expected=2*2.*np.sum(area*(6*x)**2)/3.
        self.assertAlmostEqual(ga["a"][0].item(),expected,places=10)
        self.assertAlmostEqual(vector_norm(ga["a"],3)["l2"],expected,places=10)
        self.assertEqual(m.w.grad.item(),123.)
        self.assertIsNone(m.b.grad)
        self.assertIsNone(m.unused.grad)

    def test_phase_and_nonfinite(self):
        self.assertAlmostEqual(phase_weight(20000),.5)
        self.assertLess(phase_weight(10000),.001)
        self.assertGreater(phase_weight(30000),.999)
        self.assertTrue(vector_norm([torch.tensor([float("nan")])],1)["nonfinite"])

    def test_loss_wiring(self):
        source=Path(__file__).with_name("airfoil_ke_corrected.py").read_text()
        tree=ast.parse(source)
        interior=[]; boundary=[]
        for node in ast.walk(tree):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name):
                if node.func.id in ("PointwiseInteriorConstraint","PointwiseBoundaryConstraint"):
                    kw={k.arg:k.value for k in node.keywords}
                    if node.func.id=="PointwiseInteriorConstraint":
                        interior.append(kw["loss"].args[0].id)
                        self.assertEqual(kw["loss"].func.id,"RegionMeanLoss")
                        self.assertEqual(kw["geometry"].args[1].id,"volume_full_field")
                    else:
                        boundary.append("loss" in kw)
        self.assertEqual(interior,["full_measure","full_measure"])
        self.assertEqual(boundary,[False]*4)


if __name__=="__main__": unittest.main(verbosity=2)
