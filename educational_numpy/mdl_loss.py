"""Experimental rate/distortion regularizers, independent of the V3 trainer."""
import math
import numpy as np

from .autograd import Tensor
from .gaussian_mixture import kl_sample

DEFAULTS = {"mdl_mode": "rate", "mdl_weight": .02, "mdl_scale": .05,
            "quant_step": .01, "quant_strength": .1,
            "mdl_warmup_steps": 500, "gmm_components": 5,
            "posterior_std": .001, "eval_quantized": False}


def logistic_rate(values, scale, step):
    """Smooth negative log mass of a logistic bin centered at each weight.

    This is a continuous relaxation of discrete integer-lattice code cost.
    Cost and derivative use stable log-sigmoid identities.
    """
    z = np.asarray(values, dtype=np.float64)/scale
    h = step/(2*scale)
    log_mass = z+h+np.log(-np.expm1(-2*h))-np.logaddexp(0,z+h)-np.logaddexp(0,z-h)
    dx = (np.exp(-np.logaddexp(0,-(z+h))) +
          np.exp(-np.logaddexp(0,-(z-h)))-1)/scale
    return float(-log_mass.sum(dtype=np.float64)),dx


def grid_penalty(values, step):
    """Periodic soft attraction toward lattice points, zero at exact levels."""
    phase = (2*math.pi/step)*np.asarray(values,dtype=np.float64)
    return float(np.sum(1-np.cos(phase),dtype=np.float64)), (2*math.pi/step)*np.sin(phase)


class SampledModel:
    """A single draw of all matrices, reused across independent micrographs."""
    def __init__(self, model, params):
        self.model = model
        self.cfg = model.cfg
        self.params = params

    def zero_grad(self):
        for p in self.params.values():
            p.grad = None

    def forward(self, ids, dropout=0., rng=None, *, packed_document_isolation=False):
        return self.model.forward(ids, dropout=dropout, rng=rng, params=self.params,
                                  packed_document_isolation=packed_document_isolation)


class MDLObjective:
    def __init__(self, model, settings, canonical_targets):
        self.model = model
        self.s = {k:settings[k] for k in DEFAULTS}
        self.n = int(canonical_targets)
        s = self.s
        if (s["mdl_mode"] not in ("none","rate","quant","variational")
                or not all(math.isfinite(s[k]) for k in ("mdl_weight","mdl_scale","quant_step","quant_strength","posterior_std"))
                or s["mdl_weight"] < 0 or s["quant_strength"] < 0
                or min(s["mdl_scale"],s["quant_step"],s["posterior_std"]) <= 0
                or s["mdl_warmup_steps"] < 0 or not 2 <= s["gmm_components"] <= 16
                or not math.exp(-12) <= s["posterior_std"] <= 1
                or not math.exp(-12) <= s["mdl_scale"] <= 1 or self.n <= 0):
            raise ValueError("Configuração MDL inválida")
        self.matrices = {name:p for name,p in model.params.items() if p.data.ndim >= 2}
        self.params = {}
        self.eps = {}
        self.sampled = None
        if s["mdl_mode"] == "variational":
            k=s["gmm_components"]
            self.params = {
                "prior_logits": Tensor(np.zeros(k,dtype=np.float32),True),
                "prior_means": Tensor(np.linspace(-2*s["mdl_scale"],2*s["mdl_scale"],k,dtype=np.float32),True),
                "prior_log_scales": Tensor(np.full(k,math.log(s["mdl_scale"]),dtype=np.float32),True),
            }
            for name in self.matrices:
                self.params["posterior_log_std:"+name]=Tensor(np.asarray(math.log(s["posterior_std"]),dtype=np.float32),True)

    def weight_at(self,step):
        warm = self.s["mdl_warmup_steps"]
        return self.s["mdl_weight"]*(min(1.,step/warm) if warm else 1.)

    def prepare(self,rng):
        self.model.zero_grad()
        for p in self.params.values():
            p.grad=None
        self.eps={}
        self.sampled=None
        if self.s["mdl_mode"] != "variational":
            return self.model
        parameters=dict(self.model.params)
        for name,p in self.matrices.items():
            eps=rng.standard_normal(p.data.shape).astype(p.data.dtype)
            self.eps[name]=eps
            std=math.exp(float(self.params["posterior_log_std:"+name].data))
            values=(p.data+std*eps).astype(p.data.dtype)
            parameters[name]=Tensor(values,True)
        self.sampled=SampledModel(self.model,parameters)
        return self.sampled

    def add_penalty(self,step, multiplier=1.):
        """Accumulate complexity gradient ONCE after all data microbatches."""
        s=self.s
        mode=s["mdl_mode"]
        weight=self.weight_at(step)*multiplier if mode!="none" else 0.
        factor=weight/self.n
        rate=grid=0.
        if mode in ("rate","quant"):
            for p in self.matrices.values():
                r,g=logistic_rate(p.data,s["mdl_scale"],s["quant_step"])
                rate+=r
                if mode=="quant":
                    cost,dg=grid_penalty(p.data,s["quant_step"])
                    grid+=cost
                    g+=s["quant_strength"]*dg
                p.add_grad((factor*g).astype(p.data.dtype))
        elif mode=="variational":
            if self.sampled is None:
                raise RuntimeError("Amostra variacional ausente")
            prior=[self.params[x] for x in ("prior_logits","prior_means","prior_log_scales")]
            # Auxiliary gradients must exist even when lambda is zero.
            for p in prior:
                p.grad=np.zeros_like(p.data)
            for name,p in self.matrices.items():
                q=self.sampled.params[name]
                lstd=self.params["posterior_log_std:"+name]
                eps=self.eps[name]
                displacement=math.exp(float(lstd.data))*eps
                p.add_grad(q.grad.astype(p.data.dtype))
                lstd.add_grad(np.asarray(np.sum(q.grad*displacement,dtype=np.float64),dtype=lstd.data.dtype))
                r,g=kl_sample(p.data,float(lstd.data),eps,*(x.data for x in prior))
                rate+=r
                p.add_grad((factor*g["mu"]).astype(p.data.dtype))
                lstd.add_grad(np.asarray(factor*g["log_std"],dtype=lstd.data.dtype))
                for x,key in zip(prior,("logits","means","log_scales")):
                    x.add_grad((factor*g[key]).astype(x.data.dtype))
            self.sampled=None
            self.eps={}
        auxiliary=rate+s["quant_strength"]*grid
        if not math.isfinite(auxiliary):
            raise FloatingPointError("Penalidade MDL não finita")
        result={"mdl_weight_effective":weight,"mdl_rate_nats":rate,
                "mdl_rate_bits_estimate":rate/math.log(2),
                "mdl_grid_cost":grid,"mdl_penalty":factor*auxiliary,
                "mdl_mode": mode}
        if mode=="variational":
            logits=self.params["prior_logits"].data.astype(np.float64)
            log_pi=logits-np.logaddexp.reduce(logits)
            pi=np.exp(log_pi)
            result.update({"gmm_weights":pi.tolist(),
                           "gmm_means":self.params["prior_means"].data.tolist(),
                           "gmm_scales":np.exp(self.params["prior_log_scales"].data).tolist(),
                           "gmm_effective_components":math.exp(float(-np.dot(pi,log_pi))),
                           "posterior_std_mean":float(np.mean([math.exp(float(self.params["posterior_log_std:"+k].data))
                                                              for k in self.matrices]))})
        return result

    def after_step(self):
        # Bounded scale parameters prevent vanishing/overflowing variances.
        # This is a projected optimization constraint, not a KL approximation.
        for name,p in self.params.items():
            if "log_std:" in name or name=="prior_log_scales":
                np.clip(p.data,-12.,0.,out=p.data)
            elif name=="prior_logits":
                np.clip(p.data,-20.,20.,out=p.data)
            if not np.isfinite(p.data).all():
                raise FloatingPointError("Parâmetro MDL não finito")
