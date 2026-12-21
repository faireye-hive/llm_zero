"""Deterministic LR schedule indexed by optimizer updates, not microbatches."""
from dataclasses import dataclass, asdict
import math


@dataclass(frozen=True)
class LRSchedule:
    peak_lr: float
    min_lr: float
    warmup_steps: int
    total_steps: int
    kind: str = "cosine"

    def __post_init__(self):
        if (self.kind not in ("cosine", "constant")
                or not all(math.isfinite(x) for x in (self.peak_lr, self.min_lr))
                or not 0 <= self.min_lr <= self.peak_lr or self.peak_lr <= 0
                or not 0 <= self.warmup_steps < self.total_steps):
            raise ValueError("Configuração do scheduler inválida")

    def lr_at(self, step):
        """LR for update step (1-based). After the horizon, hold the floor."""
        if step < 1:
            raise ValueError("Passo de atualização deve ser positivo")
        if self.warmup_steps and step <= self.warmup_steps:
            return self.peak_lr * step / self.warmup_steps
        if self.kind == "constant":
            return self.peak_lr
        # With no warmup, the first update uses the peak.
        start = max(1, self.warmup_steps)
        if self.total_steps == start:
            return self.peak_lr if step == start else self.min_lr
        progress = min(1., (step - start) / (self.total_steps - start))
        return self.min_lr + (self.peak_lr - self.min_lr) * (1 + math.cos(math.pi * progress)) / 2

    def state_dict(self, completed_steps):
        if completed_steps < 0:
            raise ValueError("Passo inválido")
        return {"config": asdict(self), "completed_steps": completed_steps,
                "last_lr": self.lr_at(completed_steps) if completed_steps else None}

    @classmethod
    def from_state(cls, state):
        schedule = cls(**state["config"])
        if schedule.state_dict(state["completed_steps"]) != state:
            raise ValueError("Estado do scheduler incompatível")
        return schedule
