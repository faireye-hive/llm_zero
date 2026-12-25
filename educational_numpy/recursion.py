"""Configuração NumPy. A profundidade virtual não altera o número de pesos."""
from dataclasses import dataclass
import math
import numpy as np
from config import ModelConfig


@dataclass(frozen=True)
class RecursiveConfig(ModelConfig):
    repeats: int = 1
    residual_scale: float = 1.
    halt_threshold: float = 0.

    def __post_init__(self):
        super().__post_init__()
        if type(self.repeats) is not int or self.repeats < 1:
            raise ValueError("repeats deve ser inteiro positivo")
        if not math.isfinite(self.residual_scale) or self.residual_scale <= 0:
            raise ValueError("residual-scale deve ser positivo e finito")
        if (not math.isfinite(self.halt_threshold) or self.halt_threshold < 0
                or (self.halt_threshold and self.repeats == 1)):
            raise ValueError("halt-threshold positivo requer pelo menos duas passagens")


def numpy_config(values):
    cls = RecursiveConfig if "repeats" in values else ModelConfig
    return cls(**values)


def still_active(before, after, active, threshold, eps):
    """Decisão por token, sem consultar o futuro. A máscara não recebe gradientes."""
    change = np.mean(np.square(after - before), axis=-1, keepdims=True)
    base = np.mean(np.square(before), axis=-1, keepdims=True)
    return active & (change > (base + eps) * threshold**2)
