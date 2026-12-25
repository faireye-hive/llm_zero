"""Controles V5 independentes da amostragem de validação e da geração."""
from copy import copy
import math

import numpy as np

from .recursion import RecursiveConfig

DEFAULTS = dict(curriculum_start=0, curriculum_steps=0, adaptive_mdl=False,
                monitor_every=0, sparsity_l1=0.)
ARCH = dict(repeats=1, residual_scale=1., halt_threshold=0.)


def add_options(parser):
    import argparse
    parser.add_argument("--repeats", type=int, help="Passagens pela mesma pilha de blocos")
    parser.add_argument("--residual-scale", type=float, help="Multiplicador das duas atualizações residuais")
    parser.add_argument("--halt-threshold", type=float, help="Congela tokens com pequena mudança relativa")
    parser.add_argument("--curriculum-start", type=int, help="Contexto inicial em tokens")
    parser.add_argument("--curriculum-steps", type=int, help="Passo em que o contexto atinge o máximo")
    parser.add_argument("--adaptive-mdl", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--monitor-every", type=int, help="Intervalo do diagnóstico por camada, 0 desliga")
    parser.add_argument("--sparsity-l1", type=float, help="Encolhimento proximal das matrizes dos blocos")


def configure(args, base, cfg, settings):
    opts = {k: getattr(args, k) if getattr(args, k) is not None else base.get(k, v)
            for k, v in ARCH.items()}
    start, steps = settings["curriculum_start"], settings["curriculum_steps"]
    if (start, steps) != (0, 0) and not (1 <= start <= cfg.context and steps >= 2):
        raise ValueError("Use curriculum-start entre 1 e context e curriculum-steps >= 2")
    if settings["adaptive_mdl"] and settings["mdl_mode"] == "none":
        raise ValueError("adaptive-mdl requer mdl-mode ativo")
    l1 = settings["sparsity_l1"]
    if not math.isfinite(l1) or l1 < 0 or settings["monitor_every"] < 0:
        raise ValueError("monitor-every e sparsity-l1 devem ser não negativos")
    return RecursiveConfig(**cfg.to_dict(), **opts)


def limit_at(step, start, end, steps):
    if not steps or step >= steps:
        return end
    return start + (end - start) * (step - 1) // (steps - 1)


class Curriculum:
    """Janela crescente em texto. Em chat, seleciona conversas inteiras."""
    def __init__(self, data, settings):
        self.data = data
        self.steps = settings["curriculum_steps"]
        self.start = settings["curriculum_start"]
        self.view = copy(data)
        self.view.spans = dict(data.spans)
        if self.steps and data.sampling == "conversation":
            spans = data.spans["train"]
            self.sizes = spans[:, 1] - spans[:, 0] - 1
            if self.sizes.min() > self.start:
                raise ValueError(f"curriculum-start precisa ser >= {self.sizes.min()} para este chat")

    def at(self, step):
        limit = limit_at(step, self.start, self.data.context, self.steps)
        if limit == self.data.context:
            return self.data
        if limit != self.view.context:
            self.view.context = limit
            if self.data.sampling == "conversation":
                self.view.spans["train"] = self.data.spans["train"][self.sizes <= limit]
        return self.view


class AdaptiveMDL:
    """Fração do peso agendado conforme a queda relativa da CE de treino."""
    def __init__(self, state=None):
        self.initial = self.ema = None
        if state is not None:
            self.initial, self.ema = state["initial"], state["ema"]
            if not (self.initial is None and self.ema is None):
                if not all(math.isfinite(x) and x >= 0 for x in (self.initial, self.ema)):
                    raise ValueError("Estado MDL inválido")

    def observe(self, loss):
        if self.initial is None:
            self.initial = self.ema = float(loss)
        self.ema += .02 * (float(loss) - self.ema)
        progress = max(0., 1. - self.ema / max(self.initial, 1e-12))
        return .1 + .9 * progress

    def state(self):
        return {"initial": self.initial, "ema": self.ema}


def shrink(model, amount):
    """Passo proximal L1 depois do AdamW. Preserva normas e embedding atado."""
    zeros = count = 0
    for name, p in model.params.items():
        if name.startswith("layer") and p.data.ndim == 2:
            a = p.data
            a[:] = np.sign(a) * np.maximum(np.abs(a) - amount, 0.)
            count += a.size
            zeros += a.size - np.count_nonzero(a)
    return zeros / count


def diagnostics(model):
    norms = {}
    for name, p in model.params.items():
        block = name.split(".")[0]
        norms[block] = norms.get(block, 0.) + float(np.sum(p.grad**2, dtype=np.float64))
    return {"forward": model.trace, "gradient_norm": {k: math.sqrt(v) for k, v in norms.items()}}
