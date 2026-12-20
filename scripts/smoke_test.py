"""Pipeline de ponta a ponta em pasta temporária. Com --ddp testa 2 processos CPU."""
from pathlib import Path
import argparse
import os
import subprocess
import socket
import sys
import tempfile
import torch

ROOT=Path(__file__).resolve().parents[1]

def run(*args):
    print("+",sys.executable,*map(str,args),flush=True)
    subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=True,
                   env={**os.environ,"OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1"})

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--ddp",action="store_true")
    a=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        r=Path(tmp)
        data=r/"tokens"
        out=r/"run"
        run("scripts/make_demo.py","--output",r/"demo.txt")
        run("split_dataset.py",r/"demo.txt","--output",r/"split","--val-fraction",".2")
        run("tokenizer_v4.py","train",r/"split/train.txt","--vocab-size","384","--output",r/"tok.json")
        run("prepare_dataset.py","--train",r/"split/train.txt","--val",r/"split/val.txt",
            "--tokenizer",r/"tok.json","--output",data)
        # Force loopback to avoid inaccessible hostname advertisements in containers.
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0))
            port=sock.getsockname()[1]
        prefix=["-m","torch.distributed.run","--nnodes=1","--nproc_per_node=2",
                "--master_addr=127.0.0.1",f"--master_port={port}","train.py"] if a.ddp else ["train.py"]
        common=["--data",data,"--out",out,"--dim","32","--heads","4","--layers","2","--hidden-dim","64",
                "--context","16","--batch-size","2","--grad-accum","2","--device","cpu",
                "--threads","1","--precision","fp32","--warmup","1","--eval-every","2","--eval-batches","2",
                "--save-every","2","--log-every","1"]
        run(*prefix,*common,"--steps","2")
        run(*prefix,*common,"--steps","4","--resume")
        c=torch.load(out/"last.pt",map_location="cpu",weights_only=True)
        assert c["step"]==4 and (out/"best.pt").is_file()
        if not a.ddp:
            # Recomeço limpo por 4 passos deve reproduzir os pesos da retomada.
            uninterrupted=list(common)
            uninterrupted[uninterrupted.index("--out")+1]=r/"uninterrupted"
            run(*prefix,*uninterrupted,"--steps","4")
            baseline=torch.load(r/"uninterrupted/last.pt",map_location="cpu",weights_only=True)
            for k,v in c["model"].items():
                torch.testing.assert_close(v,baseline["model"][k],rtol=0,atol=0)
            print("Resume idêntico bit a bit no teste CPU.",flush=True)
        run("benchmark.py","--data",data,"--checkpoint",out/"last.pt","--batches","2","--batch-size","2","--device","cpu")
        run("inference.py","--checkpoint",out/"last.pt","--prompt","Bom dia!","--max-new-tokens","8","--temperature","0","--device","cpu")
    print("SMOKE TEST OK",flush=True)

if __name__=="__main__":
    main()
