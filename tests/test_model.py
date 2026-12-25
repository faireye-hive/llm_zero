import unittest
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("Requer o backend opcional PyTorch") from exc
from config import ModelConfig
from model import ModularLLM
from model.rope import RotaryEmbedding
from model.normalization import RMSNorm

class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(8)

    def tiny(self):
        return ModularLLM(ModelConfig(300,dim=32,layers=2,heads=4,hidden_dim=64,context=16))

    def test_default_parameter_count(self):
        cfg=ModelConfig(8192)
        m=ModularLLM(cfg)
        self.assertEqual(m.count_parameters(),8_917_248)
        self.assertEqual(m.count_parameters(),cfg.parameter_count())

    def test_causality(self):
        m=self.tiny().eval()
        a=torch.randint(0,300,(2,12))
        b=a.clone()
        b[:,6:]=(b[:,6:]+1)%300
        with torch.no_grad():
            x,_=m(a)
            y,_=m(b)
        torch.testing.assert_close(x[:,:6],y[:,:6],atol=1e-6,rtol=1e-5)

    def test_rope_and_norm(self):
        rope=RotaryEmbedding(8,16)
        x=torch.randn(2,4,12,8)
        torch.testing.assert_close(rope(x).norm(dim=-1),x.norm(dim=-1))
        norm=RMSNorm(8)
        torch.testing.assert_close(norm(torch.ones(1,8)),torch.ones(1,8),atol=1e-5,rtol=1e-5)

    def test_learning_and_shared_head(self):
        m=self.tiny()
        x=torch.tensor([[257,20,30,40,50,60]]*4)
        y=torch.tensor([[20,30,40,50,60,258]]*4)
        opt=torch.optim.AdamW(m.parameters(),lr=.01)
        _,initial=m(x,y)
        self.assertEqual(len(list(m.lm_head.parameters())),0)
        for _ in range(30):
            opt.zero_grad()
            _,loss=m(x,y)
            loss.backward()
            self.assertTrue(torch.isfinite(m.embedding.weight.grad).all())
            opt.step()
        _,final=m(x,y)
        self.assertLess(final.item(),initial.item()*.35)
        z=m.generate(x[:1],max_new_tokens=3,temperature=0)
        self.assertLessEqual(z.shape[1],x.shape[1]+3)

if __name__=="__main__":
    unittest.main()
