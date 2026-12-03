# SPDX-License-Identifier: Apache-2.0
"""Unit tests for pure LA logic and the installed PhysicsNeMo aggregator."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
import torch
from learning_annealing import ACTIVE_KEYS, annealing_targets, mean_abs_gradient, phase_weights
from custom_aggregator import CustomSum
from annealing_io import record_annealing


class AnnealingTests(unittest.TestCase):
    def test_connected_mean_and_grad_preservation(self):
        a=torch.nn.Parameter(torch.tensor([2.,3.]))
        b=torch.nn.Parameter(torch.tensor([4.]))
        a.grad=torch.tensor([7.,8.])
        loss=a.square().sum()
        self.assertEqual(mean_abs_gradient(loss,[a,b]),5.)
        torch.testing.assert_close(a.grad,torch.tensor([7.,8.]))
        self.assertIsNone(b.grad)
        loss.backward()
        torch.testing.assert_close(a.grad,torch.tensor([11.,14.]))

    def test_targets_and_safeguards(self):
        out=annealing_targets({"ref":2.,"a":.5,"b":1e-20,"c":1e20,"d":0.,"e":None,"f":float("nan")},
                              "ref",1e-8,1e-3,1e3)
        self.assertEqual(out["ref"],1.)
        self.assertAlmostEqual(out["a"],4.,places=6)
        self.assertEqual(out["b"],1e3)
        self.assertEqual(out["c"],1e-3)
        self.assertIsNone(out["d"])
        self.assertIsNone(out["e"])
        self.assertIsNone(out["f"])
        self.assertIsNone(annealing_targets({"ref":0.,"a":1.},"ref",1e-8,1e-3,1e3))

    def make_losses(self,p):
        # Distinct gradients, one model; insertion order establishes null reference.
        terms={k:(i+1)*p.square().sum() for i,k in enumerate(ACTIVE_KEYS)}
        terms["k_init"]=2*p.square().sum()
        return terms

    def test_null_reference_ema_cadence_backward_and_state(self):
        p=torch.nn.Parameter(torch.tensor([2.]))
        agg=CustomSum([p],len(ACTIVE_KEYS)+1,start_step=10,update_freq=5,alpha=.1,ref_key=None)
        before=agg(self.make_losses(p),9)
        self.assertEqual(int(agg.last_update_step),-1)
        self.assertTrue(torch.all(agg.lmbda_ema==1))
        value=agg(self.make_losses(p),10)
        value.backward()
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertEqual(agg.snapshot(10)["resolved_reference"],"u")
        self.assertEqual(float(agg.lmbda_ema[0]),1.)
        self.assertAlmostEqual(float(agg.lmbda_ema[1]),.95,places=6)
        saved=agg.lmbda_ema.clone()
        agg(self.make_losses(p),10)
        agg(self.make_losses(p),14)
        torch.testing.assert_close(agg.lmbda_ema,saved)
        agg(self.make_losses(p),15)
        self.assertAlmostEqual(float(agg.lmbda_ema[1]),.905,places=6)
        restored=CustomSum([p],len(ACTIVE_KEYS)+1,start_step=10,update_freq=5,alpha=.1,ref_key=None)
        restored.load_state_dict(agg.state_dict())
        restored(self.make_losses(p),15)
        torch.testing.assert_close(restored.lmbda_ema,agg.lmbda_ema)
        self.assertEqual(restored.snapshot(15),agg.snapshot(15))
        self.assertEqual(len(list(agg.parameters())),0)

    def test_disabled_matches_original_and_explicit_reference(self):
        p=torch.nn.Parameter(torch.tensor([2.]))
        terms=self.make_losses(p)
        agg=CustomSum([p],len(terms),annealing_enabled=False)
        for step in (0,16000,20000,30000):
            init,physics=phase_weights(step,p.device)
            expected=sum((init if "init" in k else physics)*v for k,v in terms.items())
            torch.testing.assert_close(agg(terms,step),expected)
        active=CustomSum([p],len(terms),start_step=0,ref_key="momentum_x")
        active(terms,0)
        self.assertEqual(active.snapshot(0)["resolved_reference"],"momentum_x")

    def test_null_respects_order_and_record(self):
        p=torch.nn.Parameter(torch.tensor([2.]))
        terms=self.make_losses(p)
        terms={"k_init":terms.pop("k_init"),"ep_equation":terms.pop("ep_equation"),**terms}
        agg=CustomSum([p],len(terms),start_step=0,ref_key=None)
        agg(terms,0)
        self.assertEqual(agg.snapshot(0)["resolved_reference"],"ep_equation")
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"inferencers").mkdir()
            state=record_annealing(agg,root,0)
            self.assertIsNone(state["ref_key"])
            self.assertEqual(json.loads((root/"annealing_history.jsonl").read_text()),state)
            with (root/"inferencers"/"annealing_weights_latest.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),len(ACTIVE_KEYS))


if __name__=="__main__": unittest.main(verbosity=2)
