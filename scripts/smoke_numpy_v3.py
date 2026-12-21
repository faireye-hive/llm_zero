"""End-to-end V3 smoke: V2 import, exact resume, text and chat, inference."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}


def run(*args):
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True, env=ENV)


def main():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        train = root/"train.txt"
        val = root/"val.txt"
        train.write_text("O dia está bonito.\nO café está quente.\nEu gosto de café.\n"*12, encoding="utf-8")
        val.write_text("O dia está claro.\nEu bebo café.\n"*3, encoding="utf-8")
        tokenizer = root/"tokenizer.json"
        data = root/"data"
        run("tokenizer_v4.py","train",train,"--vocab-size","300","--min-freq","2","--output",tokenizer)
        run("prepare_dataset.py","--train",train,"--val",val,"--tokenizer",tokenizer,"--output",data)
        v2 = root/"v2"
        run("-m","educational_numpy.train_v2","--data",data,"--output",v2,"--steps","2",
            "--dim","16","--layers","1","--heads","2","--hidden-dim","32","--context","24",
            "--batch-size","2","--eval-every","2","--eval-batches","2")
        args = ["-m","educational_numpy.train_v3","--data",data,"--init-from",v2,
                "--lr",".001","--min-lr",".0001","--warmup-steps","1","--schedule-steps","4",
                "--grad-accum-steps","2","--batch-size","2","--dropout",".2","--subword-dropout",".3",
                "--eval-batches","2","--eval-every","2","--save-every","2",
                "--generate-every","2","--sample-max-new-tokens","3","--sample-prompt","O dia está"]
        resume, continuous = root/"resume", root/"continuous"
        run(*args,"--output",resume,"--steps","2")
        run("-m","educational_numpy.train_v3","--data",data,"--output",resume,"--steps","4","--resume")
        run(*args,"--output",continuous,"--steps","4")
        with np.load(resume/"last.npz",allow_pickle=False) as a, np.load(continuous/"last.npz",allow_pickle=False) as b:
            assert set(a.files)==set(b.files)
            for key in a.files:
                np.testing.assert_array_equal(a[key],b[key],err_msg=key)
            m=json.loads(a["__metadata__"].tobytes())
            assert m["version"]==3 and m["step"]==4
            assert m["scheduler"]["last_lr"]==.0001
            assert m["counters"]["targets"]==4*2*2*24
            assert m["counters"]["microbatches"]==8
        logs=[json.loads(line) for line in (resume/"metrics.jsonl").read_text().splitlines()]
        assert any(r["event"]=="generation" and r["step"]==4 for r in logs)
        assert any(r["event"]=="validation" and "all_bits_per_byte" in r for r in logs)
        run("chat.py","--model",resume,"--prompt","O dia está","--max-new-tokens","4","--show-probs","2")
        run("chat.py","--model",resume,"--eval-data",data,"--eval-batches","2")
        raw = root/"chat.jsonl"
        with raw.open("w",encoding="utf-8") as f:
            for i in range(20):
                f.write(json.dumps({"messages":[{"role":"user","content":f"Pergunta {i}?"},
                        {"role":"assistant","content":"Tudo bem." if i%2 else "Sim."}]},ensure_ascii=False)+"\n")
        chat = root/"chat"
        run("prepare_chat_dataset.py",raw,"--output",chat,"--vocab-size","300","--val-fraction",".2")
        run("-m","educational_numpy.train_v3","--data",chat,"--output",root/"sft","--steps","2",
            "--dim","16","--layers","1","--heads","2","--hidden-dim","32","--context","32",
            "--batch-size","2","--grad-accum","2","--loss-mode","weighted",
            "--subword-dropout",".5","--dropout",".1","--eval-every","1",
            "--eval-batches","2","--generate-every","1","--sample-max-new-tokens","3",
            "--sample-prompt","Tudo bem?")
        run("chat.py","--model",root/"sft","--chat","Tudo bem?","--max-new-tokens","3")
        print("SMOKE NumPy V3 OK: importação V2, resume idêntico, geração, métricas e conversas.")


if __name__ == "__main__":
    main()
