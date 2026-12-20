"""Seleção de dispositivo, precisão e DDP."""
import os
from contextlib import nullcontext
import torch
import torch.distributed as dist

def setup(device_name="auto"):
    world=int(os.environ.get("WORLD_SIZE","1"))
    rank=int(os.environ.get("RANK","0"))
    local=int(os.environ.get("LOCAL_RANK","0"))
    if device_name=="auto":
        device_name="cuda" if torch.cuda.is_available() else "cpu"
    if device_name=="cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA não disponível; instale PyTorch compatível")
        torch.cuda.set_device(local)
        device=torch.device("cuda",local)
    elif device_name=="cpu":
        device=torch.device("cpu")
    else:
        raise ValueError("device deve ser auto, cpu ou cuda")
    if world>1:
        dist.init_process_group(backend="nccl" if device.type=="cuda" else "gloo")
    return device,rank,world

def precision_mode(requested,device):
    if requested=="auto":
        return "bf16" if device.type=="cuda" and torch.cuda.is_bf16_supported() else "fp32"
    if requested=="fp16" and device.type!="cuda":
        raise ValueError("fp16 exige CUDA")
    if requested=="bf16" and device.type=="cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("GPU sem BF16 nativo")
    return requested

def autocast(device,mode):
    if mode=="fp32":
        return nullcontext()
    return torch.autocast(device_type=device.type,dtype=torch.bfloat16 if mode=="bf16" else torch.float16)
