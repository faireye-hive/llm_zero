"""Cross entropy ponderada com derivada explícita (sem PyTorch)."""
import numpy as np
from .autograd import Tensor

def token_nll(logits,targets):
    a=np.asarray(logits)
    y=np.asarray(targets,dtype=np.int64)
    if a.shape[:-1]!=y.shape or np.any(y<0) or np.any(y>=a.shape[-1]):
        raise ValueError("Alvos incompatíveis")
    z=a-a.max(axis=-1,keepdims=True)
    return np.log(np.exp(z).sum(axis=-1))-np.take_along_axis(z,y[...,None],axis=-1)[...,0]

def weighted_cross_entropy(logits,targets,weights):
    shape=logits.data.shape
    y=np.asarray(targets,dtype=np.int64)
    weights=np.asarray(weights,dtype=logits.data.dtype)
    if shape[:-1]!=y.shape or weights.shape!=y.shape:
        raise ValueError("Alvos/pesos incompatíveis")
    if np.any(y<0) or np.any(y>=shape[-1]) or not np.isfinite(weights).all() or np.any(weights<0):
        raise ValueError("Alvos/pesos inválidos")
    w=weights.reshape(-1)
    total=float(w.sum(dtype=np.float64))
    if total<=0:
        raise ValueError("Lote sem alvo supervisionado")
    y=y.reshape(-1)
    a=logits.data.reshape(-1,shape[-1])
    z=a-a.max(axis=-1,keepdims=True)
    ex=np.exp(z)
    denom=ex.sum(axis=-1,keepdims=True)
    losses=np.log(denom[:,0])-z[np.arange(len(y)),y]
    value=np.asarray(np.sum(losses*w,dtype=np.float64)/total,dtype=a.dtype)
    out=Tensor(value,logits.requires_grad,(logits,))
    def back():
        g=ex/denom
        g[np.arange(len(y)),y]-=1
        g*= (w/total)[:,None]
        logits.add_grad(g.reshape(shape)*out.grad)
    out._backward=back
    return out

class Metrics:
    def __init__(self):
        self.sums={"all":0.,"assistant":0.}
        self.counts={"all":0,"assistant":0}
        self.correct={"all":0,"assistant":0}
    def update(self,logits,targets,valid,assistant):
        nll=token_nll(logits,targets)
        hit=logits.argmax(axis=-1)==targets
        for name,mask in (("all",valid),("assistant",valid & assistant)):
            self.sums[name]+=float(nll[mask].sum(dtype=np.float64))
            self.counts[name]+=int(mask.sum())
            self.correct[name]+=int(hit[mask].sum())
    def result(self):
        out={}
        for k,n in self.counts.items():
            out[k+"_tokens"]=n
            if n:
                out[k+"_loss"]=self.sums[k]/n
                out[k+"_accuracy"]=self.correct[k]/n
        return out

def evaluate(model,data,batch_size,max_batches,seed):
    metrics=Metrics()
    for x,y,valid,assistant in data.validation_batches(batch_size,max_batches,seed):
        metrics.update(model.forward(x).data,y,valid,assistant)
    return metrics.result()
