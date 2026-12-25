"""Transformer causal didático, com todas as derivadas no autograd local."""
import math
from time import perf_counter
import numpy as np
from .autograd import Tensor, stack, cross_entropy, no_grad, scatter_tokens
from .recursion import still_active
from .data_v2 import PAD, BOS, EOS, USER, ASSISTANT, SYSTEM

FORBIDDEN_GENERATION_IDS = (PAD, BOS, USER, ASSISTANT, SYSTEM)


class NumpyLLM:
    def __init__(self, cfg, seed=42, dtype=np.float32, *, residual_init_scale=True):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.dtype = dtype
        self.params = {}
        self.repeats = getattr(cfg, "repeats", 1)
        self.scale = getattr(cfg, "residual_scale", 1.)
        self.threshold = getattr(cfg, "halt_threshold", 0.)
        self.trace = None  # lista opcional, preenchida só nos passos de diagnóstico
        d, h = cfg.dim, cfg.hidden_dim
        res_std = 0.02 / math.sqrt(2 * cfg.layers) if residual_init_scale else 0.02
        self._add("embedding", (cfg.vocab_size, d))
        for j in range(cfg.layers):
            p = f"layer{j}."
            self._add(p + "norm1", (d,), ones=True)
            self._add(p + "qkv", (d, 3 * d))
            self._add(p + "out", (d, d), std=res_std)
            self._add(p + "norm2", (d,), ones=True)
            self._add(p + "gate", (d, h))
            self._add(p + "up", (d, h))
            self._add(p + "down", (h, d), std=res_std)
        self._add("norm", (d,), ones=True)

    def _add(self, name, shape, ones=False, std=0.02):
        data = np.ones(shape, dtype=self.dtype) if ones else self.rng.normal(0, std, shape).astype(self.dtype)
        self.params[name] = Tensor(data, True)

    def parameters(self):
        return self.params.values()

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None

    def rmsnorm(self, x, w):
        return x * ((x * x).mean(-1, True) + self.cfg.norm_eps) ** (-.5) * w

    def rope(self, x, positions=None):
        b, h, t, d = x.data.shape
        theta = self.cfg.rope_theta ** (-np.arange(0, d, 2) / d)
        if positions is None:
            angle = np.arange(t)[:, None] * theta[None, :]
            c = np.cos(angle).astype(self.dtype)[None, None]
            s = np.sin(angle).astype(self.dtype)[None, None]
        else:
            angle = positions[:, :, None] * theta[None, None, :]
            c = np.cos(angle).astype(self.dtype)[:, None]
            s = np.sin(angle).astype(self.dtype)[:, None]
        pair = x.reshape(b, h, t, d // 2, 2)
        a, z = pair[..., 0], pair[..., 1]
        return stack([a * c - z * s, a * s + z * c]).reshape(b, h, t, d)

    def _rope_array(self, x, positions):
        b, h, t, d = x.shape
        theta = self.cfg.rope_theta ** (-np.arange(0, d, 2) / d)
        angle = positions[:, :, None] * theta[None, None, :]
        c = np.cos(angle).astype(self.dtype)[:, None]
        s = np.sin(angle).astype(self.dtype)[:, None]
        pair = x.reshape(b, h, t, d // 2, 2)
        a, z = pair[..., 0], pair[..., 1]
        return np.stack([a * c - z * s, a * s + z * c], axis=-1).reshape(b, h, t, d)

    def _rmsnorm_array(self, x, w):
        return x * (np.mean(x * x, axis=-1, keepdims=True) + self.cfg.norm_eps) ** (-0.5) * w

    def _residual(self, x, update, active):
        if self.scale != 1.:
            update = update * self.scale
        if active is not None:
            update = update * active
        return x + update

    def forward(self, ids, dropout=0., rng=None, params=None, *, packed_document_isolation=False):
        # Explicit train-only inverted dropout on both residual branches.
        # Inference/evaluation calls retain the original forward path.
        if not 0 <= dropout < 1 or (dropout and rng is None):
            raise ValueError("Dropout inválido ou RNG de treino ausente")

        def dropped(value):
            if not dropout:
                return value
            mask = (rng.random(value.data.shape) >= dropout).astype(value.data.dtype)
            mask /= 1. - dropout
            return value * mask

        ids = np.asarray(ids)
        if ids.ndim != 2 or not ids.shape[0] or not 0 < ids.shape[1] <= self.cfg.context:
            raise ValueError("IDs fora da forma/contexto")
        if ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= self.cfg.vocab_size):
            raise ValueError("IDs devem ser inteiros dentro do vocabulário")
        ids = ids.astype(np.int64, copy=False)
        b, t = ids.shape
        d, h = self.cfg.dim, self.cfg.heads
        hd = d // h
        params = self.params if params is None else params
        x = params["embedding"][ids]
        # Máscara constante com -inf impede acesso ao futuro de forma consistente.
        positions = None
        if packed_document_isolation:
            i = np.arange(t)
            starts = np.maximum.accumulate(np.where(ids == BOS, i, 0), axis=1)
            positions = i - starts
            same = starts[:, :, None] == starts[:, None, :]
            allowed = same & (i[:, None] >= i[None, :])
            # Self is always present: no row is entirely masked.
            mask = np.where(allowed[:, None], 0., -np.inf).astype(self.dtype)
        else:
            mask = np.triu(np.full((t, t), -np.inf, dtype=self.dtype), k=1)
        active = np.ones((b, t, 1), dtype=bool) if self.threshold else None
        for depth in range(self.cfg.layers * self.repeats):
            j = depth % self.cfg.layers
            if self.trace is not None:
                started = perf_counter()
            if self.threshold and j == 0:
                before = x.data
            p = f"layer{j}."
            w = lambda name: params[p + name]
            y = self.rmsnorm(x, w("norm1")) @ w("qkv")
            qkv = y.reshape(b, t, 3, h, hd)
            q, k, v = [qkv[:, :, i].transpose(0, 2, 1, 3) for i in range(3)]
            q, k = self.rope(q, positions), self.rope(k, positions)
            scores = (q @ k.transpose(0, 1, 3, 2)) * (hd ** -.5) + mask
            y = (scores.softmax() @ v).transpose(0, 2, 1, 3).reshape(b, t, d)
            x = self._residual(x, dropped(y @ w("out")), active)
            # Inactive tokens still supply keys and values to their neighbors.
            # The position-wise FFN can safely omit them.
            keep = active[..., 0] if self.threshold and not active.all() else None
            if keep is None or keep.any():
                y = self.rmsnorm(x if keep is None else x[keep], w("norm2"))
                update = dropped(((y @ w("gate")).silu() * (y @ w("up"))) @ w("down"))
                if keep is not None:
                    update = scatter_tokens(update, keep)
                x = self._residual(x, update, None)
            if self.trace is not None:
                self.trace.append({"depth": depth, "layer": j,
                                   "forward_ms": (perf_counter() - started) * 1000,
                                   "rms": float(np.sqrt(np.mean(x.data**2))),
                                   "active": float(active.mean()) if self.threshold else 1.})
            if self.threshold and j == self.cfg.layers - 1:
                active = still_active(before, x.data, active, self.threshold, self.cfg.norm_eps)
        x = self.rmsnorm(x, params["norm"])
        # Weight tying: usa a matriz de embedding transposta.
        return x @ params["embedding"].transpose(1, 0)

    def _forward_kv(self, ids, past_kvs=None, pos_offset=0):
        """Inferência rápida sem autograd com KV cache por camada (batch=1)."""
        ids = np.asarray(ids, dtype=np.int64)
        b, t = ids.shape
        d, h = self.cfg.dim, self.cfg.heads
        hd = d // h
        x = self.params["embedding"].data[ids]
        positions = np.broadcast_to(np.arange(pos_offset, pos_offset + t)[None, :], (b, t))
        if t > 1:
            past_length = 0 if past_kvs is None else past_kvs[0][0].shape[2]
            allowed = np.arange(past_length + t)[None, :] <= past_length + np.arange(t)[:, None]
            mask = np.where(allowed, 0., -np.inf).astype(self.dtype)
        else:
            mask = None
        new_kvs = []
        active = np.ones((b, t, 1), dtype=bool) if self.threshold else None
        for depth in range(self.cfg.layers * self.repeats):
            j = depth % self.cfg.layers
            if self.threshold and j == 0:
                before = x
            p = f"layer{j}."
            w = lambda name: self.params[p + name].data
            y = self._rmsnorm_array(x, w("norm1")) @ w("qkv")
            qkv = y.reshape(b, t, 3, h, hd)
            q, k, v = [qkv[:, :, i].transpose(0, 2, 1, 3) for i in range(3)]
            q = self._rope_array(q, positions)
            k = self._rope_array(k, positions)
            if past_kvs is not None:
                pk, pv = past_kvs[depth]
                k = np.concatenate((pk, k), axis=2)
                v = np.concatenate((pv, v), axis=2)
            new_kvs.append((k, v))
            scores = (q @ np.swapaxes(k, -1, -2)) * (hd ** -0.5)
            if mask is not None:
                scores = scores + mask
            scores = scores - scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=-1, keepdims=True)
            y = (probs @ v).transpose(0, 2, 1, 3).reshape(b, t, d)
            x = self._residual(x, y @ w("out"), active)
            keep = active[..., 0] if self.threshold and not active.all() else None
            if keep is None or keep.any():
                y = self._rmsnorm_array(x if keep is None else x[keep], w("norm2"))
                gate = y @ w("gate")
                sig = np.exp(-np.logaddexp(0, -gate))
                update = ((gate * sig) * (y @ w("up"))) @ w("down")
                if keep is not None:
                    restored = np.zeros_like(x)
                    restored[keep] = update
                    update = restored
                x = self._residual(x, update, None)
            if self.threshold and j == self.cfg.layers - 1:
                active = still_active(before, x, active, self.threshold, self.cfg.norm_eps)
        x = self._rmsnorm_array(x[:, -1:, :], self.params["norm"].data)
        logits = x @ self.params["embedding"].data.T
        return logits[:, -1, :], new_kvs

    def loss(self, ids, targets):
        return cross_entropy(self.forward(ids), targets)

    def generate(self, ids, max_new=40, temperature=.8, top_k=40, seed=42, *, use_cache=True):
        rng = np.random.default_rng(seed)
        ids = list(ids)
        result = []
        if not ids:
            raise ValueError("generate espera prompt não vazio")
        past_kvs = None
        for _ in range(max_new):
            if use_cache and len(ids) <= self.cfg.context:
                if past_kvs is None:
                    logits, past_kvs = self._forward_kv([ids], past_kvs=None, pos_offset=0)
                else:
                    logits, past_kvs = self._forward_kv([[ids[-1]]], past_kvs=past_kvs, pos_offset=len(ids) - 1)
                logits = logits[0].copy()
            else:
                past_kvs = None
                with no_grad():
                    logits = self.forward([ids[-self.cfg.context:]]).data[0, -1].copy()
            logits[list(FORBIDDEN_GENERATION_IDS)] = -np.inf
            if temperature == 0:
                nxt = int(logits.argmax())
            else:
                logits = logits / temperature
                k = min(top_k, len(logits)) if top_k > 0 else len(logits)
                top = np.argsort(logits)[-k:]
                p = np.exp(logits[top] - logits[top].max())
                nxt = int(rng.choice(top, p=p / p.sum()))
            if nxt == EOS:
                break
            ids.append(nxt)
            result.append(nxt)
        return result
