"""Trainer NumPy V2: conversas isoladas, loss ponderada, validação e resume."""
import argparse
import json
import math
from pathlib import Path
import shutil
import time
import numpy as np
from config import ModelConfig
from .model import NumpyLLM
from .optimizer import AdamW
from .data_v2 import DataV2,loss_weights
from .loss_v2 import weighted_cross_entropy,evaluate
from .checkpoint_v2 import save,load_v2,restore_optimizer,load_model

ARCH={"dim":32,"layers":2,"heads":4,"hidden_dim":64,"context":64}
DEFAULTS={"batch_size":4,"lr":.003,"weight_decay":.01,"clip_grad":1.,
          "seed":42,"loss_mode":"all","user_weight":.3,"sampling":"auto",
          "long_conversations":"error","eval_batches":32,"eval_every":100,
          "patience":0}

def log(path,record):
    line=json.dumps(record,ensure_ascii=False,allow_nan=False)
    with path.open("a",encoding="utf-8") as f:
        f.write(line+"\n")
    print(line,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--steps",type=int,default=1000,help="Total de passos, inclusive retomada")
    for key in ARCH:
        p.add_argument("--"+key.replace("_","-"),type=int,default=None)
    for key in ("batch_size","seed","eval_batches","eval_every","patience"):
        p.add_argument("--"+key.replace("_","-"),type=int,default=None)
    for key in ("lr","weight_decay","clip_grad","user_weight"):
        p.add_argument("--"+key.replace("_","-"),type=float,default=None)
    p.add_argument("--loss-mode",choices=["all","assistant","weighted"])
    p.add_argument("--sampling",choices=["auto","conversation","packed"])
    p.add_argument("--long-conversations",choices=["error","skip"])
    p.add_argument("--save-every",type=int,default=100)
    p.add_argument("--keep-every",type=int,default=0,help="Arquiva step-N.npz; 0 desativa")
    p.add_argument("--log-every",type=int,default=10)
    g=p.add_mutually_exclusive_group()
    g.add_argument("--resume",action="store_true",help="Retoma last.npz em --output")
    g.add_argument("--init-from",help="Inicializa pesos V1/V2; novo otimizador e nova pasta")
    a=p.parse_args()
    if min(a.steps,a.save_every,a.log_every)<=0 or a.keep_every<0:
        p.error("steps/save-every/log-every > 0; keep-every >= 0")
    out=Path(a.output).resolve()
    old=None
    model=None
    if a.resume:
        model,_,old,path=load_v2(out/"last.npz")
    elif a.init_from:
        model,_,initial,_=load_model(a.init_from)
    else:
        initial=None
    base_cfg=model.cfg.to_dict() if model is not None else ARCH
    arch={k:(getattr(a,k) if getattr(a,k) is not None else base_cfg[k]) for k in ARCH}
    baseline=old["settings"] if old else DEFAULTS
    settings={k:(getattr(a,k) if getattr(a,k) is not None else baseline[k]) for k in DEFAULTS}
    s=settings
    if (min(s["batch_size"],s["eval_every"])<=0 or
        min(s["eval_batches"],s["patience"],s["seed"])<0 or
        not all(math.isfinite(s[k]) for k in ("lr","weight_decay","clip_grad","user_weight")) or
        min(s["lr"],s["clip_grad"])<=0 or s["weight_decay"]<0 or
        not 0<=s["user_weight"]<=1):
        p.error("Configuração de treinamento inválida")
    data=DataV2(a.data,arch["context"],s["sampling"],s["long_conversations"])
    # Canonicaliza auto para comparar resumes e registrar a escolha efetiva.
    s["sampling"]=data.sampling
    if data.sampling!="conversation" and s["loss_mode"]!="all":
        p.error("assistant/weighted exigem conversas isoladas; use prepare_chat_dataset.py")
    cfg=ModelConfig(data.tok.vocab_size,**arch)
    if model is None:
        model=NumpyLLM(cfg,seed=s["seed"])
    else:
        origin=old if old else initial
        if cfg.to_dict()!=model.cfg.to_dict() or data.identity["tokenizer_sha256"]!=origin["data"]["tokenizer_sha256"]:
            raise ValueError("Arquitetura ou tokenizer diferente do checkpoint inicial")
    opt=AdamW(model.parameters(),lr=s["lr"],weight_decay=s["weight_decay"])
    best=None
    start=stale=0
    metric="assistant_loss" if data.sampling=="conversation" else "all_loss"
    if old:
        if old["settings"]!=s or old["data"]!=data.identity:
            raise ValueError("Resume incompatível: configuração/dataset alterado. Use --init-from para novo treino.")
        restore_optimizer(path,model,opt,old)
        start,best,stale=old["step"],old["best_val"],old["stale"]
        if a.steps<=start:
            raise ValueError(f"Já está no passo {start}; aumente --steps")
    else:
        out.mkdir(parents=True,exist_ok=False)
        shutil.copyfile(data.token_path,out/"tokenizer_v4.json")
    print(f"NumPy V2: {cfg.parameter_count():,} parâmetros | vocab={cfg.vocab_size} | "
          f"sampling={data.sampling} | loss={s['loss_mode']} | "
          f"train={data.count('train')} val={data.count('val')} | skip={data.skipped}",flush=True)
    logs=out/"metrics.jsonl"
    log(logs,{"event":"resume" if old else "start","step":start,"target_steps":a.steps,
              "config":cfg.to_dict(),"settings":s,"data":data.identity,"skipped":data.skipped,
              "best_metric":metric})
    def persist(step,better=False,archive=False):
        meta={"version":2,"config":cfg.to_dict(),"settings":s,"data":data.identity,
              "step":step,"best_val":best,"best_metric":metric,"stale":stale}
        save(out/"last.npz",model,opt,meta)
        if better:
            save(out/"best.npz",model,opt,meta)
        if archive:
            save(out/f"step-{step:08d}.npz",model,opt,meta)
    # Baseline validation before any update (also useful for measuring SFT).
    if not old:
        val=evaluate(model,data,s["batch_size"],s["eval_batches"],s["seed"]+777)
        best=float(val[metric])
        if not math.isfinite(best):
            raise FloatingPointError("Validação inicial inválida")
        log(logs,{"event":"validation","step":0,**val,"best_val":best,"improved":True,
                  "stale":stale,"report_only":False})
        persist(0,better=True)
    t0=time.perf_counter()
    seen=0
    for step in range(start+1,a.steps+1):
        # Seed por passo: uma retomada reproduz a amostragem sem depender
        # de logs/validação. Não há dropout no modelo didático.
        rng=np.random.default_rng(np.random.SeedSequence([s["seed"],step]))
        x,y,valid,assistant=data.sample("train",s["batch_size"],rng)
        w=loss_weights(valid,assistant,s["loss_mode"],s["user_weight"])
        model.zero_grad()
        loss=weighted_cross_entropy(model.forward(x),y,w)
        if not np.isfinite(loss.data):
            raise FloatingPointError("Loss não finita; último checkpoint preservado")
        loss.backward()
        norm=opt.step(clip=s["clip_grad"])
        seen+=int(valid.sum())
        if step==start+1 or step%a.log_every==0 or step==a.steps:
            log(logs,{"event":"train","step":step,"loss":float(loss.data),
                      "grad_norm":norm,"real_targets":int(valid.sum()),
                      "assistant_targets":int(assistant.sum()),
                      "weighted_targets":float(w.sum()),"lr":s["lr"],
                      "targets_per_second":seen/max(1e-9,time.perf_counter()-t0)})
        better=False
        stop=False
        scheduled=step%s["eval_every"]==0
        if scheduled or step==a.steps:
            val=evaluate(model,data,s["batch_size"],s["eval_batches"],s["seed"]+777)
            score=float(val[metric])
            if not math.isfinite(score):
                raise FloatingPointError("Validação não finita")
            # An extra report at the end of a run must not change resume.
            if scheduled:
                better=score<best
                if better:
                    best,stale=score,0
                else:
                    stale+=1
                stop=s["patience"]>0 and stale>=s["patience"]
            log(logs,{"event":"validation","step":step,**val,"best_val":best,
                      "improved":better,"stale":stale,"report_only":not scheduled})
        archive=bool(a.keep_every and step%a.keep_every==0)
        if better or archive or stop or step%a.save_every==0 or step==a.steps:
            persist(step,better,archive)
        if stop:
            print(f"Early stopping no passo {step}",flush=True)
            break
    print(f"Treino salvo: {out}/last.npz | melhor: {out}/best.npz",flush=True)
if __name__=="__main__":
    main()
