import unittest
import numpy as np
from config import ModelConfig
from educational_numpy.model import NumpyLLM
from educational_numpy.optimizer import AdamW

class NumpyTests(unittest.TestCase):
    def model(self):
        return NumpyLLM(ModelConfig(270,dim=8,layers=1,heads=2,hidden_dim=12,context=8),dtype=np.float64)

    def test_finite_differences(self):
        m=self.model()
        x=np.array([[257,10,20,10],[257,20,10,30]])
        y=np.array([[10,20,10,258],[20,10,30,258]])
        loss=m.loss(x,y)
        loss.backward()
        for name,index in [("embedding",(10,2)),("layer0.qkv",(2,4)),
                           ("layer0.gate",(1,2)),("layer0.up",(3,4)),
                           ("layer0.down",(4,3)),("layer0.out",(2,1)),
                           ("layer0.norm1",(2,)),("norm",(3,))]:
            param=m.params[name]
            analytical=param.grad[index]
            old=param.data[index]
            eps=1e-5
            param.data[index]=old+eps
            plus=m.loss(x,y).data.item()
            param.data[index]=old-eps
            minus=m.loss(x,y).data.item()
            param.data[index]=old
            numerical=(plus-minus)/(2*eps)
            np.testing.assert_allclose(analytical,numerical,atol=1e-7,rtol=1e-3,err_msg=name)

    def test_causality_and_learning(self):
        m=self.model()
        x=np.array([[257,10,20,30]])
        y=np.array([[10,20,30,258]])
        changed=x.copy()
        changed[0,-1]=40
        np.testing.assert_allclose(m.forward(x).data[:,:-1],m.forward(changed).data[:,:-1])
        opt=AdamW(m.parameters(),lr=.03)
        initial=m.loss(x,y).data.item()
        for _ in range(45):
            m.zero_grad()
            z=m.loss(x,y)
            z.backward()
            opt.step()
        self.assertLess(m.loss(x,y).data.item(),initial*.35)
        self.assertEqual(sum(p.data.size for p in m.parameters()),m.cfg.parameter_count())

if __name__=="__main__":
    unittest.main()
