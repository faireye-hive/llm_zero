"""AdamW explícito: momentos, correção do viés e atualização dos pesos."""
import numpy as np

class AdamW:
    def __init__(self,params,lr=3e-3,betas=(.9,.95),eps=1e-8,weight_decay=.01):
        self.params=list(params)
        self.lr=lr
        self.b1,self.b2=betas
        self.eps=eps
        self.decay=weight_decay
        self.t=0
        self.m=[np.zeros_like(p.data) for p in self.params]
        self.v=[np.zeros_like(p.data) for p in self.params]

    def step(self,clip=1.0):
        norm=float(np.sqrt(sum(np.sum(p.grad.astype(np.float64)**2) for p in self.params)))
        if not np.isfinite(norm):
            raise FloatingPointError("Gradiente inválido")
        scale=min(1.,clip/max(norm,1e-12))
        self.t+=1
        for i,p in enumerate(self.params):
            # Preserve optimizer precision from existing checkpoints. New
            # float32 models keep float32 moments instead of widening them.
            g=p.grad.astype(self.m[i].dtype,copy=False)*scale
            vg=g.astype(self.v[i].dtype,copy=False)
            self.m[i]=np.asarray(self.b1*self.m[i]+(1-self.b1)*g, dtype=self.m[i].dtype)
            self.v[i]=np.asarray(self.b2*self.v[i]+(1-self.b2)*vg*vg, dtype=self.v[i].dtype)
            m=self.m[i]/(1-self.b1**self.t)
            v=self.v[i]/(1-self.b2**self.t)
            if p.data.ndim>=2:
                p.data *= 1-self.lr*self.decay
            p.data -= self.lr*m/(np.sqrt(v)+self.eps)
        return norm
