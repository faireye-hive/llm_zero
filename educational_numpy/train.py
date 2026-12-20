"""Experimento completo NumPy (CPU): tokenizer, forward, CE, backprop, AdamW."""
import argparse
import json
from pathlib import Path
import numpy as np
from config import ModelConfig
from tokenizer_v4 import HybridTokenizerV4,DEMO
from .model import NumpyLLM
from .optimizer import AdamW

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps",type=int,default=150)
    p.add_argument("--dim",type=int,default=32)
    p.add_argument("--layers",type=int,default=2)
    p.add_argument("--heads",type=int,default=4)
    p.add_argument("--hidden-dim",type=int,default=64)
    p.add_argument("--context",type=int,default=32)
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--lr",type=float,default=.003)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--prompt",default="Bom dia,")
    p.add_argument("--data",help="Pasta preparada por prepare_dataset.py; sem isso usa corpus demo")
    p.add_argument("--output",help="Pasta nova opcional para pesos .npz e vocabulário")
    a=p.parse_args()
    if min(a.steps,a.context,a.batch_size)<=0 or a.lr<=0:
        p.error("Argumentos positivos")
    tok=HybridTokenizerV4()
    if a.data:
        from prepare_dataset import sha256
        root=Path(a.data)
        meta=json.loads((root/"manifest.json").read_text())
        if sha256(root/"tokenizer_v4.json")!=meta["tokenizer_sha256"] or sha256(root/"train.bin")!=meta["train"]["sha256"]:
            raise ValueError("Dataset alterado")
        tok.load(root/"tokenizer_v4.json")
        stream=np.memmap(root/"train.bin",dtype="<u4",mode="r")
    else:
        tok.train(DEMO,vocab_size=512,min_freq=2,verbose=False)
        stream=np.array([i for line in DEMO for i in tok.encode(line,bos=True,eos=True)],dtype=np.int64)
    if len(stream)<=a.context:
        raise ValueError("Dados insuficientes para o contexto")
    cfg=ModelConfig(tok.vocab_size,a.dim,a.layers,a.heads,a.hidden_dim,a.context)
    model=NumpyLLM(cfg,seed=a.seed)
    opt=AdamW(model.parameters(),lr=a.lr)
    rng=np.random.default_rng(a.seed)
    print(f"NumPy: {cfg.parameter_count():,} parâmetros | vocabulário {tok.vocab_size}")
    for i in range(1,a.steps+1):
        starts=rng.integers(0,len(stream)-a.context,size=a.batch_size)
        data=stream[starts[:,None]+np.arange(a.context+1)[None,:]]
        model.zero_grad()
        loss=model.loss(data[:,:-1],data[:,1:])
        loss.backward()
        norm=opt.step()
        if i==1 or i%10==0 or i==a.steps:
            print(f"step {i:5d} | loss {loss.data:.4f} | grad {norm:.4f}")
    result=model.generate(tok.encode(a.prompt,bos=True),max_new=40)
    print(a.prompt+tok.decode(result,errors="replace"))
    if a.output:
        out=Path(a.output)
        out.mkdir(parents=True,exist_ok=False)
        np.savez_compressed(out/"weights.npz",**{k:p.data for k,p in model.params.items()})
        (out/"config.json").write_text(json.dumps(cfg.to_dict(),indent=2))
        tok.save(out/"tokenizer_v4.json")
        from prepare_dataset import sha256
        (out/"metadata.json").write_text(json.dumps({
            "version":1,"tokenizer_sha256":sha256(out/"tokenizer_v4.json")
        },indent=2))
        print("Pesos didáticos exportados. Não é checkpoint de retomada.")
if __name__=="__main__":
    main()
