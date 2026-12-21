"""Controlled causal-Transformer parity experiment, not ALTA replication.

Train on lengths 1..20 and evaluate lengths 21..40 (configurable).
The pure-Python XOR rule is only a sanity reference, not a neural baseline.
"""
import argparse
import json
import math

import numpy as np

from config import ModelConfig
from .model import NumpyLLM
from .optimizer import AdamW
from .mdl_loss import MDLObjective, DEFAULTS
from .scheduler import LRSchedule
from .training_v3 import accumulate_gradients

BOS, PAD, ZERO, ONE, SEP = 257, 256, ord("0"), ord("1"), ord("=")


def examples(count, low, high, seed):
    """Approximately balanced parity targets and sampled lengths."""
    rng=np.random.default_rng(seed)
    result=[]
    for i in range(count):
        size=int(rng.integers(low,high+1))
        bits=rng.integers(0,2,size=size)
        desired=i%2
        if int(bits.sum())%2!=desired:
            bits[-1]^=1
        result.append(([BOS,*[ONE if b else ZERO for b in bits],SEP],ONE if desired else ZERO))
    rng.shuffle(result)
    return result


def parity_batch(rows):
    width=max(len(x) for x,_ in rows)
    x=np.full((len(rows),width),PAD,dtype=np.int64)
    y=np.full_like(x,PAD)
    valid=np.zeros_like(x,dtype=bool)
    for i,(ids,target) in enumerate(rows):
        x[i,:len(ids)]=ids
        y[i,len(ids)-1]=target
        valid[i,len(ids)-1]=True
    return x,y,valid,np.zeros_like(valid)


def parity_eval(model,rows,batch_size):
    correct=binary=reference=0
    for start in range(0,len(rows),batch_size):
        subset=rows[start:start+batch_size]
        x,y,mask,_=parity_batch(subset)
        logits=model.forward(x).data[mask]
        targets=y[mask]
        correct+=int((logits.argmax(axis=-1)==targets).sum())
        binary+=int((np.array([ZERO,ONE])[logits[:,[ZERO,ONE]].argmax(axis=-1)]==targets).sum())
        reference+=sum((ONE if ids.count(ONE)%2 else ZERO)==target for ids,target in subset)
    return {"examples":len(rows),"full_vocab_accuracy":correct/len(rows),
            "binary_choice_accuracy":binary/len(rows),"xor_reference_accuracy":reference/len(rows)}


def run_mode(a,mode,train,id_test,ood_test):
    cfg=ModelConfig(vocab_size=262,dim=a.dim,layers=a.layers,heads=a.heads,
                    hidden_dim=a.hidden_dim,context=a.max_test_length+2)
    model=NumpyLLM(cfg,seed=a.seed)
    settings={**DEFAULTS,"mdl_mode":mode,"mdl_weight":a.mdl_weight,
              "mdl_warmup_steps":a.mdl_warmup_steps}
    mdl=MDLObjective(model,settings,len(train))
    opt=AdamW([*model.parameters(),*mdl.params.values()],lr=a.lr)
    schedule=LRSchedule(a.lr,a.lr*.1,min(100,a.steps//10),a.steps)
    for step in range(1,a.steps+1):
        rng=np.random.default_rng(np.random.SeedSequence([a.seed,step,0]))
        rows=[train[int(i)] for i in rng.integers(0,len(train),size=a.batch_size)]
        param_rng=np.random.default_rng(np.random.SeedSequence([a.seed,step,1]))
        sampled=mdl.prepare(param_rng)
        loss,_=accumulate_gradients(sampled,[parity_batch(rows)],"all",1.)
        penalty=mdl.add_penalty(step)
        opt.lr=schedule.lr_at(step)
        opt.step()
        mdl.after_step()
        if step==1 or step%a.log_every==0 or step==a.steps:
            print(json.dumps({"event":"train","mode":mode,"step":step,"data_loss":loss,
                              "objective_loss":loss+penalty["mdl_penalty"],**penalty}),flush=True)
    result={"event":"parity","mode":mode,"train_lengths":[1,a.max_train_length],
            "ood_lengths":[a.max_train_length+1,a.max_test_length],
            "train_sample":parity_eval(model,train[:min(len(train),a.eval_examples)],a.batch_size),
            "same_length":parity_eval(model,id_test,a.batch_size),
            "ood":parity_eval(model,ood_test,a.batch_size)}
    print(json.dumps(result,allow_nan=False),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modes",nargs="+",choices=["none","rate","quant","variational"],default=["none","rate"])
    p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--train-examples",type=int,default=4096)
    p.add_argument("--eval-examples",type=int,default=1024)
    p.add_argument("--max-train-length",type=int,default=20)
    p.add_argument("--max-test-length",type=int,default=40)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--dim",type=int,default=32)
    p.add_argument("--layers",type=int,default=2)
    p.add_argument("--heads",type=int,default=4)
    p.add_argument("--hidden-dim",type=int,default=64)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--lr",type=float,default=.003)
    p.add_argument("--mdl-weight",type=float,default=.02)
    p.add_argument("--mdl-warmup-steps",type=int,default=100)
    p.add_argument("--log-every",type=int,default=100)
    a=p.parse_args()
    if (min(a.steps,a.train_examples,a.eval_examples,a.batch_size,a.max_train_length,a.log_every)<1
            or a.max_test_length<=a.max_train_length or a.seed<0
            or not math.isfinite(a.lr) or a.lr<=0):
        p.error("Parâmetros inválidos")
    train=examples(a.train_examples,1,a.max_train_length,a.seed)
    id_test=examples(a.eval_examples,1,a.max_train_length,a.seed+1)
    ood_test=examples(a.eval_examples,a.max_train_length+1,a.max_test_length,a.seed+2)
    for mode in a.modes:
        run_mode(a,mode,train,id_test,ood_test)


if __name__=="__main__":
    main()
