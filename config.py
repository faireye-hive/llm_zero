from dataclasses import dataclass, asdict
import math

@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    dim: int = 256
    layers: int = 8
    heads: int = 8
    hidden_dim: int = 768
    context: int = 512
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5

    def __post_init__(self):
        if self.vocab_size < 262:
            raise ValueError("vocab_size deve incluir bytes e especiais")
        if min(self.dim, self.layers, self.heads, self.hidden_dim, self.context) <= 0:
            raise ValueError("Dimensões positivas obrigatórias")
        if self.dim % self.heads or (self.dim // self.heads) % 2:
            raise ValueError("dim divisível por heads; head_dim deve ser par")
        if (not math.isfinite(self.rope_theta) or not math.isfinite(self.norm_eps)
                or self.rope_theta <= 1 or self.norm_eps <= 0):
            raise ValueError("rope_theta/norm_eps inválidos")

    def to_dict(self):
        return asdict(self)

    def parameter_count(self):
        d,h = self.dim,self.hidden_dim
        return self.vocab_size*d + self.layers*(4*d*d + 3*d*h + 2*d) + d
