"""Inferência com pesos .npz didáticos, sem importar PyTorch."""
import argparse
import json
from pathlib import Path
import numpy as np
from config import ModelConfig
from tokenizer_v4 import HybridTokenizerV4
from prepare_dataset import sha256
from .model import NumpyLLM

def load(directory):
    root=Path(directory)
    meta=json.loads((root/"metadata.json").read_text())
    if meta.get("version")!=1 or sha256(root/"tokenizer_v4.json")!=meta["tokenizer_sha256"]:
        raise ValueError("Modelo/tokenizador incompatível")
    tok=HybridTokenizerV4().load(root/"tokenizer_v4.json")
    cfg=ModelConfig(**json.loads((root/"config.json").read_text()))
    if cfg.vocab_size!=tok.vocab_size:
        raise ValueError("Vocabulário incorreto")
    model=NumpyLLM(cfg)
    with np.load(root/"weights.npz",allow_pickle=False) as data:
        if set(data.files)!=set(model.params):
            raise ValueError("Nomes de pesos inválidos")
        for k,p in model.params.items():
            w=data[k]
            if w.shape!=p.data.shape or not np.isfinite(w).all():
                raise ValueError(f"Peso inválido: {k}")
            p.data[:]=w
    return model,tok

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True)
    p.add_argument("--prompt",required=True)
    p.add_argument("--max-new-tokens",type=int,default=40)
    p.add_argument("--temperature",type=float,default=.8)
    p.add_argument("--top-k",type=int,default=40)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if min(a.max_new_tokens,a.temperature,a.top_k)<0:
        p.error("Parâmetros não negativos")
    model,tok=load(a.model)
    tokens=model.generate(tok.encode(a.prompt,bos=True),a.max_new_tokens,a.temperature,a.top_k,a.seed)
    print(a.prompt+tok.decode(tokens,errors="replace"))
