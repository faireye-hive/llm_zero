"""Teste de ponta a ponta NumPy V2 em corpus sintético, sem PyTorch."""
import json,os,sys,subprocess,tempfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def run(*args):
    subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=True,
                   env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"})

def main():
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        raw=root/"chat.jsonl"
        with raw.open("w",encoding="utf-8") as f:
            for i in range(60):
                f.write(json.dumps({"messages":[{"role":"user","content":f"Questão {i}?"},
                    {"role":"assistant","content":f"Resposta {i}."}]},ensure_ascii=False)+"\n")
        data=root/"data"
        run("prepare_chat_dataset.py",raw,"--output",data,"--vocab-size","300","--val-fraction",".2")
        args=["-m","educational_numpy.train_v2","--data",data,"--dim","16","--layers","1",
              "--heads","2","--hidden-dim","32","--context","32","--batch-size","2",
              "--loss-mode","assistant","--eval-every","2","--save-every","2"]
        run(*args,"--output",root/"resume","--steps","2")
        run("-m","educational_numpy.train_v2","--data",data,"--output",root/"resume",
            "--steps","4","--resume")
        run(*args,"--output",root/"continuous","--steps","4")
        with np.load(root/"resume/last.npz",allow_pickle=False) as a, \
             np.load(root/"continuous/last.npz",allow_pickle=False) as b:
            assert set(a.files)==set(b.files)
            for key in a.files:
                np.testing.assert_array_equal(a[key],b[key],err_msg=key)
        run("chat.py","--model",root/"resume","--chat","Questão 2?","--max-new-tokens","4")
        run("chat.py","--model",root/"resume","--eval-data",data,"--examples","1","--max-new-tokens","4")
        for mode in ("all","weighted"):
            run("-m","educational_numpy.train_v2","--data",data,"--output",root/mode,
                "--steps","2","--dim","16","--layers","1","--heads","2","--hidden-dim","32",
                "--context","32","--loss-mode",mode)
        print("SMOKE NumPy V2 OK: três modos, checkpoint, retomada idêntica e chat.")

if __name__=="__main__":
    main()
