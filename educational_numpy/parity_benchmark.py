"""Controlled causal-Transformer parity experiment, not ALTA replication.

Train on lengths 1..20 and evaluate lengths 21..40 (configurable).
The pure-Python XOR rule is only a sanity reference, not a neural baseline.
"""
import argparse
import json
import math

import numpy as np

from .autograd import no_grad
from .recursion import RecursiveConfig
from .training_v5 import AdaptiveMDL, limit_at
from .parity_protocol import (BOS, PAD, ZERO, ONE, SEP, enumerate_rows,
                              heldout, partition, summary)
from .model import NumpyLLM
from .optimizer import AdamW
from .mdl_loss import MDLObjective, DEFAULTS
from .scheduler import LRSchedule
from .training_v3 import accumulate_gradients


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


@no_grad()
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
    cfg=RecursiveConfig(repeats=a.repeats, residual_scale=a.residual_scale,
                        halt_threshold=a.halt_threshold, vocab_size=262,dim=a.dim,layers=a.layers,heads=a.heads,
                    hidden_dim=a.hidden_dim,context=a.max_test_length+2)
    model=NumpyLLM(cfg,seed=a.seed)
    settings={**DEFAULTS,"mdl_mode":mode,"mdl_weight":a.mdl_weight,
              "mdl_warmup_steps":a.mdl_warmup_steps}
    mdl=MDLObjective(model,settings,len(train))
    opt=AdamW([*model.parameters(),*mdl.params.values()],lr=a.lr)
    schedule=LRSchedule(a.lr,a.lr*.1,min(100,a.steps//10),a.steps)
    controller = AdaptiveMDL() if a.adaptive_mdl and mode != "none" else None
    previous = None
    for step in range(1,a.steps+1):
        limit = limit_at(step, a.curriculum_start, a.max_train_length, a.curriculum_steps)
        if limit != previous:
            eligible = [r for r in train if len(r[0])-2 <= limit]
            if not eligible:
                raise ValueError("Currículo sem exemplos elegíveis. Aumente curriculum-start.")
            previous = limit
        rng=np.random.default_rng(np.random.SeedSequence([a.seed,step,0]))
        rows=[eligible[int(i)] for i in rng.integers(0,len(eligible),size=a.batch_size)]
        param_rng=np.random.default_rng(np.random.SeedSequence([a.seed,step,1]))
        sampled=mdl.prepare(param_rng)
        loss,_=accumulate_gradients(sampled,[parity_batch(rows)],"all",1.)
        penalty=mdl.add_penalty(step, controller.observe(loss) if controller else 1.)
        opt.lr=schedule.lr_at(step)
        opt.step()
        mdl.after_step()
        if step==1 or step%a.log_every==0 or step==a.steps:
            print(json.dumps({"event":"train","mode":mode,"seed":a.seed,"max_length":limit,"step":step,"data_loss":loss,
                              "objective_loss":loss+penalty["mdl_penalty"],**penalty}),flush=True)
    novel, overlap = partition(id_test, train)
    _, ood_overlap = partition(ood_test, train)
    by_length = {}
    for length in range(a.max_train_length + 1, a.max_test_length + 1):
        group = [r for r in ood_test if len(r[0])-2 == length]
        by_length[str(length)] = parity_eval(model, group, a.batch_size) if group else None
    rates = [r["binary_choice_accuracy"] for r in by_length.values() if r]
    result={"event":"parity","mode":mode,"seed":a.seed,
            "options":vars(a), "parameters": cfg.parameter_count(),
            "train_unique":len({tuple(ids) for ids,_ in train}),
            "same_length_counts":overlap, "ood_counts":ood_overlap,
            "same_length_unseen":parity_eval(model,novel,a.batch_size) if novel else None,
            "ood_by_length":by_length,
            "ood_length_macro_accuracy":math.fsum(rates)/len(rates),"train_lengths":[1,a.max_train_length],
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
    p.add_argument("--seeds", type=int, nargs="+", help="Lista de seeds distintas")
    p.add_argument("--holdout-fraction", type=float, default=0.,
                   help="Reserva por tamanho e classe, sem sobreposição. Zero reproduz o teste antigo")
    p.add_argument("--exhaustive-ood", action="store_true", help="Testa todas as sequências até 16 bits")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--residual-scale", type=float, default=1.)
    p.add_argument("--halt-threshold", type=float, default=0.)
    p.add_argument("--curriculum-start", type=int, default=0)
    p.add_argument("--curriculum-steps", type=int, default=0)
    p.add_argument("--adaptive-mdl", action="store_true")
    a=p.parse_args()
    if (min(a.steps,a.train_examples,a.eval_examples,a.batch_size,a.max_train_length,a.log_every)<1
            or a.max_test_length<=a.max_train_length or a.seed<0
            or not math.isfinite(a.lr) or a.lr<=0):
        p.error("Parâmetros inválidos")
    seeds = a.seeds or [a.seed]
    if min(seeds) < 0 or len(set(seeds)) != len(seeds) or len(set(a.modes)) != len(a.modes):
        p.error("Use seeds não negativas e opções sem repetições")
    if a.exhaustive_ood and a.max_test_length > 16:
        p.error("exhaustive-ood requer max-test-length <= 16")
    if (a.curriculum_start, a.curriculum_steps) != (0, 0) and not (
            1 <= a.curriculum_start <= a.max_train_length and 2 <= a.curriculum_steps <= a.steps):
        p.error("Currículo fora do intervalo de comprimento ou passos")
    results = {mode: [] for mode in a.modes}
    for seed in seeds:
        run = argparse.Namespace(**{**vars(a), "seed": seed})
        if a.holdout_fraction:
            train, id_test = heldout(a.train_examples, a.max_train_length, a.holdout_fraction, seed)
        else:
            train = examples(a.train_examples, 1, a.max_train_length, seed)
            id_test = examples(a.eval_examples, 1, a.max_train_length, seed+1)
        ood_test = (list(enumerate_rows(a.max_train_length+1, a.max_test_length))
                    if a.exhaustive_ood else
                    examples(a.eval_examples, a.max_train_length+1, a.max_test_length, seed+2))
        for mode in a.modes:
            results[mode].append(run_mode(run, mode, train, id_test, ood_test))
    for runs in results.values():
        print(json.dumps(summary(runs), allow_nan=False))


if __name__ == "__main__":
    main()
