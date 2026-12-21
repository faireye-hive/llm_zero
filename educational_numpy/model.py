"""Transformer causal didático, com todas as derivadas no autograd local."""
import numpy as np
from .autograd import Tensor,stack,cross_entropy
from config import ModelConfig

class NumpyLLM:
    def __init__(self,cfg,seed=42,dtype=np.float32):
        self.cfg=cfg
        self.rng=np.random.default_rng(seed)
        self.dtype=dtype
        self.params={}
        d,h=cfg.dim,cfg.hidden_dim
        self._add("embedding",(cfg.vocab_size,d))
        for j in range(cfg.layers):
            p=f"layer{j}."
            self._add(p+"norm1",(d,),ones=True)
            self._add(p+"qkv",(d,3*d))
            self._add(p+"out",(d,d))
            self._add(p+"norm2",(d,),ones=True)
            self._add(p+"gate",(d,h))
            self._add(p+"up",(d,h))
            self._add(p+"down",(h,d))
        self._add("norm",(d,),ones=True)
    def _add(self,name,shape,ones=False):
        data=np.ones(shape,dtype=self.dtype) if ones else self.rng.normal(0,.02,shape).astype(self.dtype)
        self.params[name]=Tensor(data,True)

    def parameters(self):
        return self.params.values()

    def zero_grad(self):
        for p in self.parameters():
            p.grad=None

    def rmsnorm(self,x,w):
        return x*((x*x).mean(-1,True)+self.cfg.norm_eps)**(-.5)*w

    def rope(self,x):
        b,h,t,d=x.data.shape
        theta=self.cfg.rope_theta**(-np.arange(0,d,2)/d)
        angle=np.arange(t)[:,None]*theta[None,:]
        c=np.cos(angle).astype(self.dtype)[None,None]
        s=np.sin(angle).astype(self.dtype)[None,None]
        pair=x.reshape(b,h,t,d//2,2)
        a,z=pair[...,0],pair[...,1]
        return stack([a*c-z*s,a*s+z*c]).reshape(b,h,t,d)

    def forward(self,ids,dropout=0.,rng=None,params=None):
        # Explicit train-only inverted dropout on both residual branches.
        # Inference/evaluation calls retain the original forward path.
        if not 0 <= dropout < 1 or (dropout and rng is None):
            raise ValueError("Dropout inválido ou RNG de treino ausente")
        def dropped(value):
            if not dropout:
                return value
            mask=(rng.random(value.data.shape)>=dropout).astype(value.data.dtype)
            mask/=1.-dropout
            return value*mask
        ids=np.asarray(ids,dtype=np.int64)
        if ids.ndim!=2 or not 0<ids.shape[1]<=self.cfg.context:
            raise ValueError("IDs fora da forma/contexto")
        b,t=ids.shape
        d,h=self.cfg.dim,self.cfg.heads
        hd=d//h
        params=self.params if params is None else params
        x=params["embedding"][ids]
        # Máscara constante impede acesso ao futuro.
        mask=np.triu(np.full((t,t),-1e9,dtype=self.dtype),k=1)
        for j in range(self.cfg.layers):
            p=f"layer{j}."
            w=lambda name:params[p+name]
            y=self.rmsnorm(x,w("norm1"))@w("qkv")
            qkv=y.reshape(b,t,3,h,hd)
            q,k,v=[qkv[:,:,i].transpose(0,2,1,3) for i in range(3)]
            q,k=self.rope(q),self.rope(k)
            scores=(q@k.transpose(0,1,3,2))*(hd**-.5)+mask
            y=(scores.softmax()@v).transpose(0,2,1,3).reshape(b,t,d)
            x=x+dropped(y@w("out"))
            y=self.rmsnorm(x,w("norm2"))
            x=x+dropped(((y@w("gate")).silu()*(y@w("up")))@w("down"))
        x=self.rmsnorm(x,params["norm"])
        # Weight tying: usa a matriz de embedding transposta.
        return x@params["embedding"].transpose(1,0)

    def loss(self,ids,targets):
        return cross_entropy(self.forward(ids),targets)

    def generate(self,ids,max_new=40,temperature=.8,top_k=40,seed=42):
        rng=np.random.default_rng(seed)
        ids=list(ids)
        result=[]
        for _ in range(max_new):
            logits=self.forward([ids[-self.cfg.context:]]).data[0,-1].copy()
            logits[[256,257,259,260,261]]=-np.inf
            if temperature==0:
                nxt=int(logits.argmax())
            else:
                logits=logits/temperature
                k=min(top_k,len(logits)) if top_k>0 else len(logits)
                top=np.argsort(logits)[-k:]
                p=np.exp(logits[top]-logits[top].max())
                nxt=int(rng.choice(top,p=p/p.sum()))
            if nxt==258:
                break
            ids.append(nxt)
            result.append(nxt)
        return result
