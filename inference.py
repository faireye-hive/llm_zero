"""Gera continuação de texto com o checkpoint local (modelo base, não chat)."""
import argparse
from pathlib import Path
import torch
from checkpoint import model_from_checkpoint
from prepare_dataset import sha256
from tokenizer_v4 import HybridTokenizerV4

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--tokenizer",default=None,help="Padrão: ao lado do checkpoint")
    p.add_argument("--prompt",required=True)
    p.add_argument("--max-new-tokens",type=int,default=100)
    p.add_argument("--temperature",type=float,default=.8)
    p.add_argument("--top-k",type=int,default=50)
    p.add_argument("--device",choices=["auto","cuda","cpu"],default="auto")
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    device=("cuda" if torch.cuda.is_available() else "cpu") if a.device=="auto" else a.device
    torch.manual_seed(a.seed)
    model,c=model_from_checkpoint(a.checkpoint,device)
    token_path=Path(a.tokenizer) if a.tokenizer else Path(a.checkpoint).parent/"tokenizer_v4.json"
    if sha256(token_path)!=c["data"]["tokenizer_sha256"]:
        raise ValueError("Tokenizador incompatível com o checkpoint")
    tok=HybridTokenizerV4().load(token_path)
    if tok.vocab_size!=model.cfg.vocab_size:
        raise ValueError("Tamanho de vocabulário incorreto")
    ids=tok.encode(a.prompt,bos=True)
    x=torch.tensor([ids],dtype=torch.long,device=device)
    y=model.generate(x,a.max_new_tokens,a.temperature,a.top_k)
    # Preserva o prompt original; saídas inválidas em UTF-8 mostram U+FFFD.
    print(a.prompt+tok.decode(y[0,len(ids):].tolist(),errors="replace"))
if __name__=="__main__":
    main()
