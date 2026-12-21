import math
import unittest

import numpy as np

from config import ModelConfig
from educational_numpy.autograd import Tensor
from educational_numpy.data_v2 import pad_conversations
from educational_numpy.loss_v2 import evaluate, weighted_cross_entropy
from educational_numpy.model import NumpyLLM
from educational_numpy.scheduler import LRSchedule
from educational_numpy.training_v3 import (accumulate_gradients, evaluate_v3,
                                           regularize_batch, token_byte_lengths)
from tokenizer_v4 import HybridTokenizerV4
from tokenizer_v5 import SegmentationRegularizer


class V3Tests(unittest.TestCase):
    def test_scheduler_and_restore(self):
        s = LRSchedule(.003, .0003, 2, 6)
        self.assertAlmostEqual(s.lr_at(1), .0015)
        self.assertAlmostEqual(s.lr_at(2), .003)
        self.assertAlmostEqual(s.lr_at(4), .00165)
        self.assertAlmostEqual(s.lr_at(6), .0003)
        self.assertEqual(s.lr_at(99), s.lr_at(6))
        state = s.state_dict(3)
        self.assertEqual(LRSchedule.from_state(state), s)
        with self.assertRaises(ValueError):
            LRSchedule.from_state({**state, "last_lr": .01})
        self.assertAlmostEqual(LRSchedule(.1, .01, 0, 3).lr_at(1), .1)
        self.assertAlmostEqual(LRSchedule(.1, .01, 0, 3).lr_at(3), .01)
        self.assertEqual(LRSchedule(.1, .01, 0, 3, "constant").lr_at(10), .1)

    def test_accumulation_unequal_target_mass(self):
        sequences = [[257,259,97,260,98,258],
                     [257,259,99,100,260,101,102,103,258]]
        cfg = ModelConfig(262, dim=8, layers=1, heads=2, hidden_dim=16, context=16)
        for mode in ("all", "assistant", "weighted"):
            a, b = NumpyLLM(cfg), NumpyLLM(cfg)
            batch = pad_conversations(sequences)
            from educational_numpy.data_v2 import loss_weights
            x,y,v,m = batch
            loss = weighted_cross_entropy(a.forward(x), y, loss_weights(v,m,mode,.3))
            loss.backward()
            result, mass = accumulate_gradients(
                b, [pad_conversations([s]) for s in sequences], mode, .3)
            self.assertAlmostEqual(result, float(loss.data), places=5)
            for key in a.params:
                np.testing.assert_allclose(a.params[key].grad, b.params[key].grad,
                                           atol=2e-6, rtol=2e-5, err_msg=key)

    def test_dropout_determinism_eval_and_gradients(self):
        model = NumpyLLM(ModelConfig(262, dim=8, layers=1, heads=2, hidden_dim=16, context=8))
        ids = [[257,97,98,99]]
        plain = model.forward(ids).data.copy()
        a = model.forward(ids, dropout=.4, rng=np.random.default_rng(17))
        b = model.forward(ids, dropout=.4, rng=np.random.default_rng(17))
        np.testing.assert_array_equal(a.data,b.data)
        self.assertFalse(np.array_equal(plain,a.data))
        np.testing.assert_array_equal(plain,model.forward(ids).data)
        model.zero_grad()
        weighted_cross_entropy(a, np.array([[97,98,99,258]]), np.ones((1,4))).backward()
        for p in model.parameters():
            self.assertTrue(np.isfinite(p.grad).all())
        with self.assertRaises(ValueError):
            model.forward(ids,dropout=.1)

    def test_tokenizer_regularization_roundtrip_and_roles(self):
        tok = HybridTokenizerV4()
        tok._add(" bonito".encode(),"word",4)
        tok._add("á".encode(),"character",4)
        tok._add(b"dia","word",4)
        seq = [257,259]+tok.encode("dia")+[260]+tok.encode(" bonito á")+[258]
        reg = SegmentationRegularizer(tok,1.)
        a = reg.split(seq,np.random.default_rng(5))
        b = reg.split(seq,np.random.default_rng(5))
        self.assertEqual(a,b)
        self.assertGreater(len(a),len(seq))
        self.assertEqual(tok.decode(a,skip_special=False),tok.decode(seq,skip_special=False))
        self.assertEqual(reg.split(seq,np.random.default_rng(5),max_length=len(seq)),seq)
        class Data:
            sampling="conversation"
            context=len(seq)+2
        x,y,v,m = regularize_batch(Data(),pad_conversations([seq]),reg,np.random.default_rng(5))
        new=[int(x[0,0])]+y[0,v[0]].tolist()
        self.assertLessEqual(len(new),Data.context+1)
        self.assertEqual(tok.decode(new,skip_special=False),tok.decode(seq,skip_special=False))
        self.assertTrue(m[0,v[0]][-1])
        class Packed:
            sampling="packed"
            context=len(seq)-1
        source=(np.array([seq[:-1]]),np.array([seq[1:]]),
                np.ones((1,len(seq)-1),bool),np.zeros((1,len(seq)-1),bool))
        x,y,v,m = regularize_batch(Packed(),source,reg,np.random.default_rng(5))
        self.assertEqual(x.shape,source[0].shape)
        self.assertTrue(v.all())

    def test_validation_metrics_known_distribution(self):
        tok = HybridTokenizerV4()
        tok._add("á".encode(),"character",4)
        y = np.array([[ord("a"),tok._reverse["á".encode()],258,256]])
        x = np.array([[257,ord("a"),tok._reverse["á".encode()],258]])
        valid = np.array([[True,True,True,False]])
        assistant = np.array([[False,True,True,False]])
        class Data:
            def validation_batches(self,*args):
                yield x,y,valid,assistant
        data=Data()
        data.tok=tok
        class Uniform:
            def forward(self,ids):
                return Tensor(np.zeros((*ids.shape,tok.vocab_size)))
        result = evaluate_v3(Uniform(),data,1,1,0)
        old = evaluate(Uniform(),data,1,1,0)
        for key,val in old.items():
            self.assertAlmostEqual(result[key],val)
        nll=math.log(tok.vocab_size)
        self.assertAlmostEqual(result["all_perplexity"],tok.vocab_size)
        self.assertEqual(result["all_bytes"],3)
        self.assertAlmostEqual(result["all_bits_per_byte"],3*nll/(3*math.log(2)))
        self.assertAlmostEqual(result["all_text_bits_per_byte"],2*nll/(3*math.log(2)))
        self.assertEqual(result["assistant_bytes"],2)
        self.assertAlmostEqual(result["assistant_bits_per_byte"],2*nll/(2*math.log(2)))


if __name__ == "__main__":
    unittest.main()
