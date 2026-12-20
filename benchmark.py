"""Avalia loss/perplexidade em janelas de validação, sem alterar pesos."""
import argparse
import json
import math
import torch
from checkpoint import model_from_checkpoint
from data import TokenDataset
from train import evaluate
from runtime import precision_mode

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--data",required=True)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--batches",type=int,default=32)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    a=p.parse_args()
    if min(a.batches,a.batch_size)<1:
        p.error("batch-size e batches positivos")
    device=torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device=="auto" else a.device)
    model,c=model_from_checkpoint(a.checkpoint,device)
    d=TokenDataset(a.data)
    if d.manifest["tokenizer_sha256"]!=c["data"]["tokenizer_sha256"] or d.vocab_size!=model.cfg.vocab_size:
        raise ValueError("Dataset com vocabulário incompatível")
    loss=evaluate(model,d,model.cfg.context,a.batch_size,a.batches,device,precision_mode("auto",device),a.seed)
    print(json.dumps({"checkpoint_step":c["step"],"parameters":model.count_parameters(),
                      "validation_loss":loss,"perplexity":math.exp(min(loss,80)),
                      "sampled_tokens":a.batch_size*a.batches*model.cfg.context,
                      "val_sha256":d.manifest["val"]["sha256"]},indent=2))
