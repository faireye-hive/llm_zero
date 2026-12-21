"""Pré-treinamento causal do zero, com CPU/CUDA, DDP e retomada."""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import shutil
import time
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from config import ModelConfig
from model import ModularLLM
from data import TokenDataset
from checkpoint import save_atomic,load_checkpoint
from prepare_dataset import sha256
from runtime import setup,precision_mode,autocast

def lr_for_step(step, lr, warmup, decay, min_lr_ratio):
    if warmup and step<=warmup:
        return lr*step/warmup
    if decay:
        f=min(1,max(0,(step-warmup)/max(1,decay-warmup)))
        return lr*(min_lr_ratio+(1-min_lr_ratio)*0.5*(1+math.cos(math.pi*f)))
    return lr

@torch.inference_mode()
def evaluate(model,data,context,batch_size,batches,device,precision,seed=12345):
    was_training=model.training
    model.eval()
    g=torch.Generator().manual_seed(seed)
    losses=[]
    try:
        for _ in range(batches):
            x,y=data.batch("val",batch_size,context,g,device)
            with autocast(device,precision):
                _,loss=model(x,y)
            losses.append(loss.item())
    finally:
        model.train(was_training)
    return sum(losses)/len(losses)

def finish_optimizer_step(optimizer, scaler, parameters, clip_grad, mean, world, step):
    """Return the gradient norm and, on recoverable AMP overflow, the new scale."""
    scaler.unscale_(optimizer)
    grad = torch.nn.utils.clip_grad_norm_(parameters, clip_grad)
    flags = torch.stack((torch.isfinite(mean), torch.isfinite(grad))).to(torch.int32)
    if world > 1:
        dist.all_reduce(flags, op=dist.ReduceOp.MIN)
    finite_loss, finite_grad = flags.tolist()
    if not finite_loss or (not finite_grad and not scaler.is_enabled()):
        raise FloatingPointError(f"Loss/grad não finito no passo {step}. Último checkpoint preservado; tente FP32/LR menor.")
    if not finite_grad:
        # Do not let an unaffected rank update its parameters. An explicit scale
        # update also clears the scaler's per-optimizer state on every rank.
        state = scaler.state_dict()
        new_scale = state["scale"] * state["backoff_factor"]
        if not math.isfinite(new_scale) or new_scale < torch.finfo(torch.float32).tiny:
            raise FloatingPointError(f"Escala FP16 esgotada no passo {step}. Use FP32 ou reduza o LR.")
        scaler.update(new_scale=new_scale)
        state["scale"] = new_scale
        # Explicit GradScaler.update(new_scale=...) does not reset this counter.
        state["_growth_tracker"] = 0
        scaler.load_state_dict(state)
        return grad, new_scale
    scaler.step(optimizer)
    scaler.update()
    return grad, None


def log_record(path,record):
    with open(path,"a",encoding="utf-8") as f:
        f.write(json.dumps(record,allow_nan=False)+"\n")
    print(json.dumps(record,ensure_ascii=False,allow_nan=False),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--steps",type=int,default=10000,help="Total acumulado de passos")
    p.add_argument("--dim",type=int,default=256)
    p.add_argument("--layers",type=int,default=8)
    p.add_argument("--heads",type=int,default=8)
    p.add_argument("--hidden-dim",type=int,default=768)
    p.add_argument("--context",type=int,default=512)
    p.add_argument("--batch-size",type=int,default=8,help="Por GPU/processo")
    p.add_argument("--grad-accum",type=int,default=4)
    p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--min-lr-ratio",type=float,default=.1)
    p.add_argument("--warmup",type=int,default=100)
    p.add_argument("--decay-steps",type=int,default=0,help="0: LR constante após warmup")
    p.add_argument("--weight-decay",type=float,default=.1)
    p.add_argument("--clip-grad",type=float,default=1.)
    p.add_argument("--eval-every",type=int,default=200)
    p.add_argument("--eval-batches",type=int,default=8)
    p.add_argument("--save-every",type=int,default=200)
    p.add_argument("--log-every",type=int,default=10)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device",choices=["cpu","cuda","auto"],default="auto")
    p.add_argument("--precision",choices=["auto","fp32","bf16","fp16"],default="auto")
    p.add_argument("--threads",type=int,default=0,help="0: padrão PyTorch")
    p.add_argument("--resume",action="store_true",help="Retoma OUT/last.pt sem recomeçar")
    a=p.parse_args()
    if min(a.steps,a.batch_size,a.grad_accum,a.eval_every,a.eval_batches,a.save_every,a.log_every)<=0:
        p.error("steps, batches, acumulação e intervalos devem ser > 0")
    if (a.lr<=0 or a.weight_decay<0 or a.clip_grad<=0 or a.warmup<0 or
        a.decay_steps<0 or a.threads<0 or not 0<=a.min_lr_ratio<=1 or
        (a.decay_steps and a.decay_steps<=a.warmup)):
        p.error("Hiperparâmetros inválidos")
    if a.threads:
        torch.set_num_threads(a.threads)
    device,rank,world=setup(a.device)
    chief=rank==0
    try:
        data=TokenDataset(a.data)
        cfg=ModelConfig(data.vocab_size,a.dim,a.layers,a.heads,a.hidden_dim,a.context)
        for name in ("train","val"):
            if len(data.arrays[name])<=cfg.context:
                raise ValueError(f"{name} não comporta context={cfg.context}; mais dados ou contexto menor")
        precision=precision_mode(a.precision,device)
        out=Path(a.out)
        out.mkdir(parents=True,exist_ok=True)
        # Toda configuração que afeta a continuação fica congelada.
        settings={k:getattr(a,k) for k in ("batch_size","grad_accum","lr","min_lr_ratio",
                   "warmup","decay_steps","weight_decay","clip_grad","seed","eval_batches")}
        settings.update({"precision":precision,"world_size":world})
        identity={k:data.manifest[k] for k in ("vocab_size","tokenizer_sha256")}
        identity.update({k:data.manifest[k]["sha256"] for k in ("train","val")})
        torch.manual_seed(a.seed)
        raw=ModularLLM(cfg).to(device)
        decay=[q for q in raw.parameters() if q.ndim>=2]
        no_decay=[q for q in raw.parameters() if q.ndim<2]
        optimizer=torch.optim.AdamW(
            [{"params":decay,"weight_decay":a.weight_decay},
             {"params":no_decay,"weight_decay":0.0}],
            lr=a.lr, betas=(.9,.95),eps=1e-8)
        scaler=torch.amp.GradScaler("cuda",enabled=precision=="fp16")
        start,best=0,float("inf")
        if a.resume:
            c=load_checkpoint(out/"last.pt","cpu")
            if c["config"]!=cfg.to_dict() or c["settings"]!=settings or c["data"]!=identity:
                raise ValueError("Resume incompatível: configuração, precisão, world_size ou dataset mudou")
            if sha256(out/"tokenizer_v4.json")!=identity["tokenizer_sha256"]:
                raise ValueError("Tokenizador do checkpoint alterado")
            raw.load_state_dict(c["model"])
            optimizer.load_state_dict(c["optimizer"])
            scaler.load_state_dict(c["scaler"])
            start,best=c["step"],c["best_val"]
            if start>=a.steps:
                raise ValueError(f"Já chegou a {start}; --steps precisa ser maior")
        else:
            if any((out/n).exists() for n in ("last.pt","best.pt","metrics.jsonl","tokenizer_v4.json","run.json")):
                raise FileExistsError("Saída já contém um treino. Use --resume ou outra pasta.")
        if world>1:
            dist.barrier()
        if chief:
            if not a.resume:
                shutil.copyfile(data.directory/"tokenizer_v4.json",out/"tokenizer_v4.json")
                (out/"run.json").write_text(json.dumps(
                    {"config":cfg.to_dict(),"settings":settings,"data":identity},indent=2))
            log_record(out/"metrics.jsonl",{"event":"resume" if a.resume else "start",
                "step":start,"target_steps":a.steps,"parameters":raw.count_parameters(),
                "device":str(device),"precision":precision,"world_size":world,
                "tokens_per_step":a.batch_size*a.grad_accum*a.context*world})
        if world>1:
            dist.barrier()
        model=DDP(raw,device_ids=[device.index] if device.type=="cuda" else None) if world>1 else raw
        if device.type=="cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        t0=time.perf_counter()
        for step in range(start+1,a.steps+1):
            lr=lr_for_step(step,a.lr,a.warmup,a.decay_steps,a.min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"]=lr
            optimizer.zero_grad(set_to_none=True)
            mean=torch.zeros((),device=device)
            # Seed indexada pelo passo, rank e acumulação; retomada reproduz a
            # sequência de minibatches mantendo as mesmas configurações.
            g=torch.Generator().manual_seed(a.seed+1000003*step+rank)
            for micro in range(a.grad_accum):
                x,y=data.batch("train",a.batch_size,a.context,g,device)
                sync=model.no_sync() if world>1 and micro<a.grad_accum-1 else nullcontext()
                with sync:
                    with autocast(device,precision):
                        _,loss=model(x,y)
                        scaled=loss/a.grad_accum
                    mean+=loss.detach().float()/a.grad_accum
                    scaler.scale(scaled).backward()
            grad, new_scale = finish_optimizer_step(optimizer, scaler, raw.parameters(),
                                                    a.clip_grad, mean, world, step)
            if chief and new_scale is not None:
                log_record(out/"metrics.jsonl", {"event": "amp_overflow", "step": step,
                                                "optimizer_step_skipped": True, "new_scale": new_scale})
            should_log=step%a.log_every==0 or step==start+1 or step==a.steps
            if should_log:
                if world>1:
                    dist.all_reduce(mean)
                    mean/=world
                if chief:
                    msg={"event":"train","step":step,"loss":mean.item(),"lr":lr,
                         "grad_norm":grad.item() if new_scale is None else None,
                         "optimizer_step_skipped":new_scale is not None,
                         "tokens_seen":step*a.batch_size*a.grad_accum*cfg.context*world,
                         "tokens_per_second":(step-start)*a.batch_size*a.grad_accum*cfg.context*world/max(1e-9,time.perf_counter()-t0)}
                    if device.type=="cuda":
                        msg["peak_vram_gib"]=torch.cuda.max_memory_allocated(device)/2**30
                    log_record(out/"metrics.jsonl",msg)
            do_eval=step%a.eval_every==0 or step==a.steps
            do_save=step%a.save_every==0 or step==a.steps
            if do_eval or do_save:
                if chief:
                    improved=False
                    if do_eval:
                        val=evaluate(raw,data,cfg.context,a.batch_size,a.eval_batches,device,precision,a.seed+777)
                        if not math.isfinite(val):
                            raise FloatingPointError("Validação não finita")
                        improved=val<best
                        best=min(best,val)
                        log_record(out/"metrics.jsonl",{"event":"validation","step":step,"loss":val,
                            "perplexity":math.exp(min(val,80)),"best_val":best})
                    state={"version":1,"config":cfg.to_dict(),"settings":settings,"data":identity,
                           "step":step,"best_val":best,"model":raw.state_dict(),
                           "optimizer":optimizer.state_dict(),"scaler":scaler.state_dict()}
                    if improved:
                        save_atomic(state,out/"best.pt")
                    if do_save or improved:
                        save_atomic(state,out/"last.pt")
                if world>1:
                    dist.barrier()
        if chief:
            print("Treinamento concluído:",out/"last.pt",flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()

if __name__=="__main__":
    main()
