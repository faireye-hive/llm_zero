"""End-to-end V4 smoke, including exact restart of variational optimization."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
ENV={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}


def run(*args,capture=False):
    return subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,env=ENV,check=True,
                          text=True,capture_output=capture)


def compare(a,b,all_keys=True):
    with np.load(a,allow_pickle=False) as x,np.load(b,allow_pickle=False) as y:
        if all_keys:
            assert set(x.files)==set(y.files)
        for key in x.files:
            if all_keys or key!="__metadata__":
                np.testing.assert_array_equal(x[key],y[key],err_msg=key)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        train=root/"train.txt"; val=root/"val.txt"; tok=root/"tok.json"; data=root/"data"
        train.write_text("O dia está bonito.\nO café está quente.\nEu gosto de café.\n"*8,encoding="utf-8")
        val.write_text("O dia está claro.\nEu bebo café.\n"*3,encoding="utf-8")
        run("tokenizer_v4.py","train",train,"--vocab-size","300","--min-freq","2","--output",tok)
        run("prepare_dataset.py","--train",train,"--val",val,"--tokenizer",tok,"--output",data)
        arch=["--dim","16","--layers","1","--heads","2","--hidden-dim","32","--context","24"]
        common=["--data",data,"--batch-size","2","--grad-accum-steps","2","--dropout",".1",
                "--schedule-steps","4","--warmup-steps","1","--eval-every","2",
                "--eval-batches","2","--save-every","2","--generate-every","0"]
        v3=root/"v3"
        run("-m","educational_numpy.train_v3",*common,*arch,"--steps","4","--output",v3)
        none=root/"none"
        run("-m","educational_numpy.train_v4",*common,"--arch-from",v3,"--steps","4",
            "--mdl-mode","none","--output",none)
        compare(v3/"last.npz",none/"last.npz",False)
        for mode in ("rate","quant"):
            run("-m","educational_numpy.train_v4",*common,*arch,"--steps","2",
                "--mdl-mode",mode,"--mdl-warmup-steps","1","--output",root/mode)
        args=["-m","educational_numpy.train_v4",*common,*arch,"--mdl-mode","variational",
              "--mdl-warmup-steps","1","--eval-quantized"]
        resumed=root/"resumed"; continuous=root/"continuous"
        run(*args,"--steps","2","--output",resumed)
        run("-m","educational_numpy.train_v4","--data",data,"--output",resumed,"--steps","4","--resume")
        run(*args,"--steps","4","--output",continuous)
        compare(resumed/"last.npz",continuous/"last.npz")
        with np.load(resumed/"last.npz",allow_pickle=False) as z:
            meta=json.loads(z["__metadata__"].tobytes())
            assert meta["version"]==4 and meta["step"]==4
            assert any(k.startswith("auxm::") for k in z.files)
        logs=[json.loads(x) for x in (resumed/"metrics.jsonl").read_text().splitlines()]
        assert any(x["event"]=="validation" and "quantized_all_loss" in x for x in logs)
        export=root/"export"/"quantized.npz"
        output=run("-m","educational_numpy.complexity","--model",resumed,
                   "--eval-data",data,"--eval-batches","2","--export",export,capture=True)
        metrics=json.loads(output.stdout)
        assert metrics["export_bytes"]==export.stat().st_size==metrics["weight_quantized_npz_bytes"]
        run("chat.py","--model",export,"--prompt","O dia está","--max-new-tokens","3")
        run("-m","educational_numpy.parity_benchmark","--modes","none","rate","quant","variational",
            "--steps","2","--train-examples","20","--eval-examples","10",
            "--max-train-length","4","--max-test-length","7","--dim","8","--layers","1",
            "--heads","2","--hidden-dim","16","--batch-size","2")
    print("SMOKE NumPy V4 OK: V3 equivalente sem MDL, quatro modos, resume GMM exato, export e paridade.")


if __name__=="__main__":
    main()
