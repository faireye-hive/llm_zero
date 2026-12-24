import torch
from torch import nn
import torch.nn.functional as F
from .rope import RotaryEmbedding


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg, dropout: float = 0.0):
        super().__init__()
        self.heads = cfg.heads
        self.head_dim = cfg.dim // cfg.heads
        self.dropout_p = float(dropout)
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.out = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, cfg.context, cfg.rope_theta)

    def _apply_rope(self, x, positions=None, offset=0):
        if positions is None:
            return self.rope(x, offset=offset)
        # x: [B, H, T, D], positions: [B, T]
        c = self.rope.cos[positions].to(x.dtype)[:, None]
        s = self.rope.sin[positions].to(x.dtype)[:, None]
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * c - odd * s, even * s + odd * c), dim=-1).flatten(-2)

    def forward(self, x, *, attn_mask=None, positions=None, past_kv=None, use_cache=False):
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, self.head_dim).unbind(2)
        q, k, v = [y.transpose(1, 2) for y in (q, k, v)]
        offset = past_kv[0].shape[-2] if past_kv is not None else 0
        q = self._apply_rope(q, positions=positions, offset=offset)
        k = self._apply_rope(k, positions=positions, offset=offset)
        if past_kv is not None:
            pk, pv = past_kv
            k = torch.cat((pk, k), dim=-2)
            v = torch.cat((pv, v), dim=-2)
        present = (k, v) if use_cache else None
        dp = self.dropout_p if self.training else 0.0
        if attn_mask is not None:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False, dropout_p=dp)
        else:
            if past_kv is not None and t > 1:
                # Chunked continuation can see all cached tokens, but not future tokens in this chunk.
                allowed = torch.arange(k.shape[-2], device=x.device)[None, :] <= offset + torch.arange(t, device=x.device)[:, None]
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=dp)
            else:
                is_causal = (past_kv is None) and (t > 1)
                y = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, dropout_p=dp)
        out = self.out(y.transpose(1, 2).contiguous().view(b, t, d))
        if use_cache:
            return out, present
        return out
