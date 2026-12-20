import unittest
import numpy as np
from config import ModelConfig
from educational_numpy.autograd import Tensor,cross_entropy
from educational_numpy.data_v2 import assistant_targets,pad_conversations,loss_weights,DataV2
from educational_numpy.loss_v2 import weighted_cross_entropy,evaluate
from educational_numpy.model import NumpyLLM
from educational_numpy.sampling import generate_utf8,UTF8Sampler
from tokenizer_v4 import HybridTokenizerV4
from prepare_chat_dataset import prepare
from educational_numpy.checkpoint_v2 import save,load_v2,restore_optimizer
from educational_numpy.optimizer import AdamW
from pathlib import Path
import tempfile,json,shutil

class V2Tests(unittest.TestCase):
    def test_masks_multiple_turns_and_padding(self):
        seq=[257,261,11,259,12,260,13,14,259,15,260,16,258]
        np.testing.assert_array_equal(assistant_targets(seq),
            [False,False,False,False,False,True,True,False,False,False,True,True])
        x,y,v,a=pad_conversations([seq,[257,259,17,260,18,258]])
        self.assertEqual(x.shape,(2,12))
        self.assertEqual(int(v[1].sum()),5)
        self.assertEqual(int(a[1].sum()),2)
        self.assertTrue(np.all(loss_weights(v,a,"assistant",.3)[1,5:]==0))
        np.testing.assert_allclose(loss_weights(v,a,"weighted",.3)[1,:5],[.3,.3,.3,1,1])
        with self.assertRaises(ValueError):
            assistant_targets([257,260,4,258])

    def test_weighted_gradient(self):
        rng=np.random.default_rng(5)
        raw=rng.normal(size=(2,3,7))
        targets=np.array([[0,2,3],[4,5,6]])
        w=np.array([[0.,1.,.3],[1.,0.,.3]])
        x=Tensor(raw.copy(),True)
        loss=weighted_cross_entropy(x,targets,w)
        loss.backward()
        self.assertTrue(np.all(x.grad[w==0]==0))
        eps=1e-6
        for i in [(0,0,0),(0,1,2),(0,2,0),(1,2,6)]:
            a=raw.copy(); a[i]+=eps
            b=raw.copy(); b[i]-=eps
            diff=(weighted_cross_entropy(Tensor(a),targets,w).data-
                  weighted_cross_entropy(Tensor(b),targets,w).data)/(2*eps)
            self.assertAlmostEqual(float(diff),float(x.grad[i]),places=7)
        old=Tensor(raw.copy(),True); new=Tensor(raw.copy(),True)
        c=cross_entropy(old,targets); c.backward()
        z=weighted_cross_entropy(new,targets,np.ones_like(w)); z.backward()
        np.testing.assert_allclose(c.data,z.data,rtol=1e-12)
        np.testing.assert_allclose(old.grad,new.grad,rtol=1e-12)

    def test_prompt_gradient_and_padding_causality(self):
        model=NumpyLLM(ModelConfig(300,dim=16,layers=1,heads=2,hidden_dim=32,context=16))
        seq=[257,259,17,260,18,258]
        x,y,v,a=pad_conversations([seq,[257,259,19,20,21,260,22,258]])
        model.zero_grad()
        logits=model.forward(x)
        isolated=model.forward([seq[:-1]]).data
        np.testing.assert_allclose(logits.data[0,:len(seq)-1],isolated[0],atol=1e-6)
        w=loss_weights(v,a,"assistant",.3)
        loss=weighted_cross_entropy(logits,y,w)
        loss.backward()
        # Only the assistant targets are supervised; prompt representation
        # still influences attention. Tied embedding also receives output grads.
        self.assertGreater(np.linalg.norm(model.params["layer0.qkv"].grad),0)
        self.assertTrue(np.isfinite(model.params["embedding"].grad).all())

    def test_utf8(self):
        tok=HybridTokenizerV4()
        trans=UTF8Sampler(tok)
        self.assertNotIn(0x80,trans.transitions(b""))
        self.assertNotIn(0x00,trans.transitions(b""))
        self.assertEqual(trans.transitions(b"")[0xC3],b"\xc3")
        self.assertNotIn(258,trans.transitions(b"\xc3"))
        self.assertEqual(trans.transitions(b"\xc3")[0xA1],b"")
        self.assertNotIn(0xA1,trans.transitions(b""))
        class Fake:
            cfg=ModelConfig(262,dim=8,layers=1,heads=2,hidden_dim=16,context=16)
            def forward(self,ids):
                next_id={1:0xc3,2:0xa1,3:258}.get(len(ids[0]),258)
                z=np.zeros((1,len(ids[0]),262))
                z[0,-1,next_id]=10
                return Tensor(z)
        self.assertEqual(tok.decode(generate_utf8(Fake(),tok,[257],3)),"á")
        self.assertEqual(generate_utf8(Fake(),tok,[257],1),[])

    def test_probability_reporting(self):
        from chat import probability_reporter
        import io
        tok=HybridTokenizerV4()
        class Fake:
            cfg=ModelConfig(262,dim=8,layers=1,heads=2,hidden_dim=16,context=16)
            def forward(self,ids):
                z=np.zeros((1,len(ids[0]),262))
                z[0,-1,ord("a")]=3
                z[0,-1,ord("b")]=2
                z[0,-1,0x80]=100  # invalid leading byte
                return Tensor(z)
        events=[]
        def callback(*event):
            events.append(event)
        self.assertEqual(generate_utf8(Fake(),tok,[257],2,on_step=callback),[97,97])
        self.assertEqual(len(events),2)
        step,ids,base,sample,chosen=events[0]
        self.assertEqual(step,1)
        self.assertEqual(chosen,97)
        self.assertIsNone(sample)
        self.assertNotIn(0x80,ids)
        self.assertAlmostEqual(float(base.sum()),1.)
        self.assertAlmostEqual(float(base[ids==97][0]/base[ids==98][0]),np.e)
        events.clear()
        a=generate_utf8(Fake(),tok,[257],4,.7,2,52,on_step=callback)
        b=generate_utf8(Fake(),tok,[257],4,.7,2,52)
        self.assertEqual(a,b)
        step,ids,base,sample,chosen=events[0]
        self.assertAlmostEqual(float(sample.sum()),1.)
        self.assertEqual(int(np.count_nonzero(sample)),2)
        self.assertAlmostEqual(float(sample[ids==97][0]/sample[ids==98][0]),np.exp(1/.7))
        stream=io.StringIO()
        probability_reporter(tok,1,stream)(step,ids,base,sample,98)
        out=stream.getvalue()
        self.assertIn("P amostra",out)
        self.assertIn("escolhido: 'b'",out)
        self.assertIn("demais",out)
        self.assertIn("Categoria",out)

    def test_dataset_checkpoint_and_restore(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            raw=root/"in.jsonl"
            with raw.open("w") as f:
                for i in range(30):
                    f.write(json.dumps({"messages":[{"role":"user","content":f"Pergunta {i}?"},
                        {"role":"assistant","content":f"Resposta {i}."}]})+"\n")
            prepare(raw,root/"prepared",vocab_size=300,val_fraction=.3)
            d=DataV2(root/"prepared",64)
            self.assertEqual(d.sampling,"conversation")
            x,y,v,a=d.sample("train",3,np.random.default_rng(42))
            model=NumpyLLM(ModelConfig(d.tok.vocab_size,dim=16,layers=1,heads=2,hidden_dim=32,context=64))
            opt=AdamW(model.parameters())
            model.zero_grad()
            weighted_cross_entropy(model.forward(x),y,loss_weights(v,a,"weighted",.3)).backward()
            opt.step()
            shutil.copyfile(d.token_path,root/"tokenizer_v4.json")
            meta={"version":2,"step":1,"config":model.cfg.to_dict(),"data":d.identity}
            save(root/"last.npz",model,opt,meta)
            m,t,actual,path=load_v2(root)
            other=AdamW(m.parameters()); restore_optimizer(path,m,other,actual)
            self.assertEqual(other.t,opt.t)
            for k in model.params:
                np.testing.assert_array_equal(m.params[k].data,model.params[k].data)
            for x,y in zip(opt.m,other.m):
                np.testing.assert_array_equal(x,y)
            for x,y in zip(opt.v,other.v):
                np.testing.assert_array_equal(x,y)
            ev=evaluate(m,d,4,0,42)
            self.assertGreater(ev["assistant_tokens"],0)
            self.assertTrue(np.isfinite(ev["assistant_loss"]))

if __name__=="__main__":
    unittest.main()
