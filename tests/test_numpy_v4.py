import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from config import ModelConfig
from prepare_dataset import sha256
from tokenizer_v4 import HybridTokenizerV4
from educational_numpy.checkpoint_v2 import load_model
from educational_numpy.complexity import complexity_metrics
from educational_numpy.gaussian_mixture import kl_sample
from educational_numpy.mdl_loss import DEFAULTS, MDLObjective, logistic_rate, grid_penalty
from educational_numpy.model import NumpyLLM
from educational_numpy.parity_benchmark import examples, parity_batch, parity_eval
from educational_numpy.quantization import quantize_matrix, dequantize, quantized_clone, weight_payload
from educational_numpy.training_v3 import accumulate_gradients


class V4Tests(unittest.TestCase):
    def test_rate_and_grid_gradients(self):
        x=np.array([-.12,-.034,.001,.027,.09],dtype=np.float64)
        for func,args in ((logistic_rate,(.05,.01)),(grid_penalty,(.01,))):
            value,grad=func(x,*args)
            self.assertTrue(np.isfinite(value))
            for i in range(len(x)):
                plus=x.copy(); minus=x.copy()
                plus[i]+=1e-6; minus[i]-=1e-6
                numeric=(func(plus,*args)[0]-func(minus,*args)[0])/2e-6
                self.assertAlmostEqual(float(grad[i]),numeric,places=4)
        self.assertAlmostEqual(grid_penalty(np.array([-.02,.03]),.01)[0],0.)
        self.assertGreater(logistic_rate(np.array([3.]),.05,.01)[0],0.)

    def test_variational_gradient_all_parameters(self):
        args=[np.array([-.03,.08,.1]),np.array(-3.),np.array([.2,-.3,1.]),
              np.array([.1,-.3]),np.array([-.1,.1]),np.array([-2.,-1.5])]
        value,g=kl_sample(*args)
        self.assertTrue(np.isfinite(value))
        for index,key in ((0,"mu"),(1,"log_std"),(3,"logits"),(4,"means"),(5,"log_scales")):
            for idx in np.ndindex(args[index].shape):
                plus=[a.copy() for a in args]
                minus=[a.copy() for a in args]
                plus[index][idx]+=1e-6
                minus[index][idx]-=1e-6
                numeric=(kl_sample(*plus)[0]-kl_sample(*minus)[0])/2e-6
                self.assertAlmostEqual(numeric,float(np.asarray(g[key])[idx]),places=6)

    def test_variational_accumulation_matches_combined_batch(self):
        cfg=ModelConfig(262,dim=8,layers=1,heads=2,hidden_dim=16,context=8)
        a,b=NumpyLLM(cfg),NumpyLLM(cfg)
        s={**DEFAULTS,"mdl_mode":"variational","mdl_warmup_steps":0}
        aa,bb=MDLObjective(a,s,1000),MDLObjective(b,s,1000)
        full=parity_batch([([257,48,61],48),([257,49,49,61],48)])
        sub=[parity_batch([([257,48,61],48)]),parity_batch([([257,49,49,61],48)])]
        loss1,_=accumulate_gradients(aa.prepare(np.random.default_rng(7)),[full],"all",1.)
        loss2,_=accumulate_gradients(bb.prepare(np.random.default_rng(7)),sub,"all",1.)
        r1,r2=aa.add_penalty(1),bb.add_penalty(1)
        self.assertAlmostEqual(loss1,loss2,places=5)
        self.assertEqual(r1,r2)
        for k,p in {**a.params,**aa.params}.items():
            q={**b.params,**bb.params}[k]
            np.testing.assert_allclose(p.grad,q.grad,atol=2e-6,rtol=2e-5,err_msg=k)

    def test_quantized_bytes_and_exact_roundtrip(self):
        model=NumpyLLM(ModelConfig(262,dim=8,layers=1,heads=2,hidden_dim=16,context=8))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            tok=HybridTokenizerV4()
            tok.save(path/"tokenizer_v4.json")
            digest=sha256(path/"tokenizer_v4.json")
            q=weight_payload(model,digest,.01)
            report=complexity_metrics(model,digest,.01,q)
            self.assertEqual(len(q),report["weight_quantized_npz_bytes"])
            self.assertGreater(report["weight_raw_bytes"],0)
            quant=path/"quantized.npz"
            quant.write_bytes(q)
            loaded,_,meta,_=load_model(quant)
            clone=quantized_clone(model,.01)
            self.assertEqual(meta["version"],"numpy-lattice-v1")
            for k in loaded.params:
                np.testing.assert_array_equal(loaded.params[k].data,clone.params[k].data)
            np.testing.assert_array_equal(loaded.forward([[257,97]]).data,clone.forward([[257,97]]).data)
            self.assertEqual(quantize_matrix(np.array([0.,.1]),.01).dtype,np.int8)
            self.assertEqual(quantize_matrix(np.array([0.,2.]),.01).dtype,np.int16)
            np.testing.assert_allclose(dequantize(quantize_matrix(np.array([.011,.019]),.01),.01),[.01,.02])

    def test_parity_length_split_and_reference(self):
        train=examples(100,1,4,42)
        ood=examples(30,5,8,43)
        self.assertTrue(all(1<=len(x)-2<=4 for x,_ in train))
        self.assertTrue(all(5<=len(x)-2<=8 for x,_ in ood))
        model=NumpyLLM(ModelConfig(262,dim=8,layers=1,heads=2,hidden_dim=16,context=10))
        self.assertEqual(parity_eval(model,ood,4)["xor_reference_accuracy"],1.)
        self.assertEqual(sum(y==ord("1") for _,y in ood),15)


if __name__=="__main__":
    unittest.main()
