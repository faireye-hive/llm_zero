"""Compara a implementação de derivadas própria com PyTorch, mesmos pesos."""
import unittest
import numpy as np
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("Requer o backend opcional PyTorch") from exc
from config import ModelConfig
from model import ModularLLM
from educational_numpy.model import NumpyLLM

class ParityTest(unittest.TestCase):
    def test_logits_loss_gradients(self):
        torch.set_num_threads(1)
        cfg=ModelConfig(270,dim=16,layers=2,heads=2,hidden_dim=24,context=8)
        n=NumpyLLM(cfg,seed=12)
        t=ModularLLM(cfg)
        mapping={"embedding":(t.embedding.weight,False),"norm":(t.norm.weight,False)}
        for i,b in enumerate(t.blocks):
            for name,parameter,transpose in [
                ("norm1",b.attn_norm.weight,False),("qkv",b.attention.qkv.weight,True),
                ("out",b.attention.out.weight,True),("norm2",b.ffn_norm.weight,False),
                ("gate",b.ffn.gate.weight,True),("up",b.ffn.up.weight,True),
                ("down",b.ffn.down.weight,True)]:
                mapping[f"layer{i}.{name}"]=(parameter,transpose)
        with torch.no_grad():
            for key,(param,tr) in mapping.items():
                v=n.params[key].data
                param.copy_(torch.from_numpy(v.T.copy() if tr else v))
        x=np.array([[257,20,30,20],[257,40,50,60]],dtype=np.int64)
        y=np.array([[20,30,20,258],[40,50,60,258]],dtype=np.int64)
        out,loss=t(torch.from_numpy(x),torch.from_numpy(y))
        np.testing.assert_allclose(n.forward(x).data,out.detach().numpy(),atol=1e-6,rtol=1e-5)
        nloss=n.loss(x,y)
        np.testing.assert_allclose(nloss.data,loss.item(),atol=1e-6)
        nloss.backward()
        loss.backward()
        for key,(param,tr) in mapping.items():
            grad=param.grad.detach().numpy()
            np.testing.assert_allclose(n.params[key].grad,grad.T if tr else grad,atol=2e-6,rtol=2e-4,err_msg=key)

if __name__=="__main__":
    unittest.main()
