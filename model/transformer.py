from torch import nn
from .attention import CausalSelfAttention
from .feed_forward import SwiGLU
from .normalization import RMSNorm


class TransformerBlock(nn.Module):
    def __init__(self, cfg, dropout: float = 0.0):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.attention = CausalSelfAttention(cfg, dropout=dropout)
        self.attn_drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.ffn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.ffn = SwiGLU(cfg.dim, cfg.hidden_dim)
        self.ffn_drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x, *, attn_mask=None, positions=None, past_kv=None, use_cache=False):
        if use_cache:
            attn_out, present = self.attention(
                self.attn_norm(x), attn_mask=attn_mask, positions=positions,
                past_kv=past_kv, use_cache=True)
            x = x + self.attn_drop(attn_out)
            x = x + self.ffn_drop(self.ffn(self.ffn_norm(x)))
            return x, present
        x = x + self.attn_drop(self.attention(
            self.attn_norm(x), attn_mask=attn_mask, positions=positions))
        return x + self.ffn_drop(self.ffn(self.ffn_norm(x)))
