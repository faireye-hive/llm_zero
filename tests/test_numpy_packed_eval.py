import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from educational_numpy.data_v2 import DataV2


class PackedValidationTests(unittest.TestCase):
    @staticmethod
    def fixture(n, context, protocol):
        data=DataV2.__new__(DataV2)
        data.sampling="packed"
        data.packed_eval=protocol
        data.context=context
        data.arrays={"val":np.arange(n,dtype=np.uint32), "train":np.arange(12,dtype=np.uint32)}
        return data

    def test_full_coverage_and_causal_context_at_every_boundary(self):
        for n in range(2,31):
            for context in (1,2,3,4,7,16,32):
                with self.subTest(n=n,context=context):
                    data=self.fixture(n,context,"once")
                    seen=[]
                    for x,y,valid,assistant in data.validation_batches(3,0,42):
                        self.assertFalse(assistant.any())
                        self.assertTrue(valid.any(axis=1).all())
                        np.testing.assert_array_equal(y,x+1)
                        self.assertEqual(x.shape[1],min(context,n-1))
                        for row,mask in zip(y,valid):
                            if row[0]>1:
                                # Second and later windows carry real left context.
                                self.assertGreaterEqual(np.argmax(mask),context-context//2 if context>1 else 0)
                            seen.extend(row[mask].tolist())
                    self.assertEqual(seen,list(range(1,n)))

    def test_capped_evaluation_and_legacy_training_are_reproducible(self):
        once=self.fixture(513,16,"once")
        old=self.fixture(513,16,"windows")
        def targets(data,seed):
            return np.concatenate([y[m] for _,y,m,_ in data.validation_batches(2,3,seed)])
        a=targets(once,42)
        np.testing.assert_array_equal(a,targets(once,42))
        self.assertEqual(len(a),len(set(a)))
        self.assertFalse(np.array_equal(a,targets(once,43)))
        for a,b in zip(once.sample("train",3,np.random.default_rng(12)),
                       old.sample("train",3,np.random.default_rng(12))):
            np.testing.assert_array_equal(a,b)
        legacy=self.fixture(9,4,"windows")
        ids=[y[m] for _,y,m,_ in legacy.validation_batches(2,0,42)]
        self.assertEqual(np.bincount(np.concatenate(ids)).tolist(),[0,1,2,3,4,4,3,2,1])

    def test_cli_new_run_and_legacy_checkpoint_resume(self):
        root=Path(__file__).resolve().parents[1]
        def run(*args,ok=True):
            r=subprocess.run([sys.executable,*map(str,args)],cwd=root,capture_output=True,text=True,
                             env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"},timeout=30)
            if ok:self.assertEqual(r.returncode,0,r.stderr)
            else:self.assertNotEqual(r.returncode,0)
            return r
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            train,val=p/"train.txt",p/"val.txt"
            train.write_text("O café está quente.\nBom dia!\n"*4,encoding="utf-8")
            val.write_text("O café esfriou.\n",encoding="utf-8")
            run("tokenizer_v4.py","train",train,"--output",p/"tok.json","--vocab-size","280")
            run("prepare_dataset.py","--train",train,"--val",val,"--tokenizer",p/"tok.json","--output",p/"data")
            base=["-m","educational_numpy.train_v4","--data",p/"data"]
            options=["--steps","1","--context","4","--dim","8","--heads","2","--layers","1","--hidden-dim","16",
                     "--eval-batches","0","--batch-size","2","--generate-every","0","--mdl-mode","none"]
            def latest(folder):
                return [json.loads(line) for line in (folder/"metrics.jsonl").read_text().splitlines()
                        if json.loads(line)["event"]=="validation"][-1]
            run(*base,"--output",p/"new",*options)
            m=latest(p/"new")
            self.assertEqual(m["eval_protocol"],"once")
            self.assertEqual(m["all_tokens"],(p/"data"/"val.bin").stat().st_size//4-1)
            folder=p/"old"
            run(*base,"--output",folder,*options,"--packed-eval","windows")
            self.assertGreater(latest(folder)["all_tokens"],m["all_tokens"])
            # Older V3/V4 settings did not contain a scoring protocol.
            path=folder/"last.npz"
            with np.load(path,allow_pickle=False) as z:
                arrays=dict(z)
            meta=json.loads(arrays["__metadata__"].tobytes())
            meta["settings"].pop("packed_eval")
            arrays["__metadata__"]=np.frombuffer(json.dumps(meta).encode(),dtype=np.uint8)
            np.savez(path,**arrays)
            resume=[*base,"--output",folder,"--steps","2","--resume"]
            self.assertIn("Resume incompatível",run(*resume,"--packed-eval","once",ok=False).stderr)
            original_count=latest(folder)["all_tokens"]
            run(*resume)
            self.assertEqual(latest(folder)["eval_protocol"],"windows")
            self.assertEqual(latest(folder)["all_tokens"],original_count)
