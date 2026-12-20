"""Persistência atômica; só carregue checkpoints confiáveis."""
from pathlib import Path
import os
import torch
from config import ModelConfig
from model import ModularLLM

def save_atomic(state,path):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    try:
        torch.save(state,temp)
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)

def load_checkpoint(path,device="cpu"):
    # Apenas tipos simples e tensores; não desserializar objetos arbitrários.
    c=torch.load(path,map_location=device,weights_only=True)
    if c.get("version")!=1:
        raise ValueError("Checkpoint incompatível")
    return c

def model_from_checkpoint(path,device="cpu"):
    c=load_checkpoint(path,device)
    model=ModularLLM(ModelConfig(**c["config"])).to(device)
    model.load_state_dict(c["model"],strict=True)
    model.eval()
    return model,c
