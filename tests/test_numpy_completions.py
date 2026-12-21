import contextlib
import io
import unittest
from types import SimpleNamespace

import numpy as np

from chat import completion_diagnostic
from educational_numpy.completion_probes import heldout_completions
from educational_numpy.sampling import generate_utf8
from tokenizer_v4 import HybridTokenizerV4


class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.tok = HybridTokenizerV4()
        self.bos = self.tok.SPECIAL['<BOS>']
        self.eos = self.tok.SPECIAL['<EOS>']

    def probes(self, texts, context=16, limit=6, ref=32):
        ids = np.array([i for text in texts for i in self.tok.encode(text, bos=True, eos=True)])
        return list(heldout_completions(self.tok, ids, context, limit, ref))

    def test_probes_use_only_one_doc_and_preserve_unicode_and_whitespace(self):
        lines = ['A', '  ação 😊 e café\n', '  ação 😊 e café\n', 'Outra ocasião!\n']
        probes = self.probes(lines,64)
        self.assertEqual(len(probes),2)
        for (prefix,ref),original in zip(probes,[lines[1],lines[-1]]):
            self.assertEqual(prefix[0],self.bos)
            self.assertNotIn(self.eos,prefix+ref)
            self.assertEqual(self.tok.decode(prefix)+self.tok.decode(ref),original)
            self.assertTrue(self.tok.decode(prefix).strip())
            self.assertTrue(self.tok.decode(ref).strip())

    def test_short_context_or_reference_budget_never_returns_partial_char(self):
        texts=['😊😊😊','éáóú teste comprido  ']
        self.assertEqual(self.probes(texts,context=1),[])
        self.assertEqual(self.probes(texts,limit=0),[])
        for prefix,ref in self.probes(texts,context=6,limit=1,ref=5):
            self.assertLessEqual(len(prefix),6)
            self.assertLessEqual(len(ref),5)
            self.assertTrue(any(t.startswith(self.tok.decode(prefix)+self.tok.decode(ref)) for t in texts))

    def test_diagnostics_detect_eos_budget_and_incomplete_utf8_without_changing_output(self):
        for chosen,max_new,reason,discard in [(self.eos,4,'eos',0),(ord('a'),5,'token_budget',0),
                                               (0xc3,1,'token_budget',1),(ord('a'),0,'token_budget',0)]:
            def forward(ids):
                z=np.full((1,len(ids[0]),self.tok.vocab_size),-1000.)
                z[0,-1,chosen]=10
                return SimpleNamespace(data=z)
            model=SimpleNamespace(cfg=SimpleNamespace(context=8),forward=forward)
            emitted=[]
            result=generate_utf8(model,self.tok,[self.bos],max_new,on_finish=lambda r,n:emitted.append((r,n)))
            self.assertEqual(emitted,[(reason,discard)])
            self.assertEqual(result,generate_utf8(model,self.tok,[self.bos],max_new))
        stderr=io.StringIO()
        with contextlib.redirect_stderr(stderr):
            completion_diagnostic([97]*5,'token_budget')
        self.assertIn('2/3',stderr.getvalue())
