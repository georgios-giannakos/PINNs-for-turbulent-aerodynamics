import ast
import unittest
from pathlib import Path
import numpy as np
from adaptive_sampling import rad_weights, inclusion_probabilities, select_rad, score_graph

class RADTests(unittest.TestCase):
    def test_constant_and_zero(self):
        np.testing.assert_array_equal(rad_weights(np.zeros(50)),np.ones(50))
        np.testing.assert_allclose(inclusion_probabilities(np.ones(50),10),.2)
    def test_exact_budget_and_certainty(self):
        w=np.r_[1e8,np.ones(999)]
        pi=inclusion_probabilities(w,100)
        self.assertEqual(pi[0],1)
        self.assertAlmostEqual(pi.sum(),100)
        d={'x':np.arange(1000)[:,None], 'area':np.ones((1000,1))/1000}
        r=np.arange(1000,dtype=float)
        a,stats=select_rad(d,r,100,123)
        b,_=select_rad(d,r,100,123)
        self.assertEqual(len(np.unique(a['x'])),100)
        np.testing.assert_array_equal(a['x'],b['x'])
        self.assertTrue(np.all(a['area']>0))
        self.assertGreater(stats['selected_residual_mean'],stats['residual_mean'])
    def test_ht_unbiased(self):
        r=np.linspace(0,5,500); x=np.linspace(0,1,500)
        area=(1+x)/500
        d={'x':x[:,None], 'area':area[:,None]}
        sums=[]
        for seed in range(500):
            a,_=select_rad(d,r,30,seed)
            sums.append(np.sum(a['area']*a['x']**2))
        self.assertAlmostEqual(np.mean(sums),np.sum(area*x*x),delta=.008)
    def test_nan_fails(self):
        with self.assertRaises(ValueError): rad_weights([0,np.nan])
    def test_cpu_second_derivatives(self):
        import torch
        class Graph(torch.nn.Module):
            def forward(self,d):
                x=d['x']; y=x**3
                dy=torch.autograd.grad(y.sum(),x,create_graph=True)[0]
                ddy=torch.autograd.grad(dy.sum(),x,create_graph=True)[0]
                return {'a':ddy,'b':ddy*2}
        x=np.linspace(-1,1,103,dtype=np.float32)[:,None]
        got=score_graph(Graph(),{'x':x},'cpu',13,['a','b'])
        np.testing.assert_allclose(got,np.abs(x[:,0])*6*np.sqrt(2.5),rtol=1e-6)
    def test_lambda_all_constraints(self):
        for name in ['airfoil_ke_corrected.py','airfoil_ns.py']:
            tree=ast.parse((Path(__file__).parent/name).read_text())
            for node in ast.walk(tree):
                if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in ('PointwiseInteriorConstraint','PointwiseBoundaryConstraint'):
                    kw={k.arg:k.value for k in node.keywords}
                    out=ast.literal_eval(ast.Dict(keys=kw['outvar'].keys,values=[ast.Constant(0)]*len(kw['outvar'].keys)))
                    self.assertEqual(ast.literal_eval(kw['lambda_weighting']),dict.fromkeys(out,1.))

if __name__=='__main__': unittest.main(verbosity=2)
