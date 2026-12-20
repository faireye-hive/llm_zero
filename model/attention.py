from torch import nn
import torch.nn.functional as F
from .rope import RotaryEmbedding

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.heads
        self.head_dim = cfg.dim // cfg.heads
        self.qkv = nn.Linear(cfg.dim, 3*cfg.dim, bias=False)
        self.out = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, cfg.context, cfg.rope_theta)

    def forward(self, x):
        b,t,d = x.shape
        q,k,v = self.qkv(x).view(b,t,3,self.heads,self.head_dim).unbind(2)
        q,k,v = [y.transpose(1,2) for y in (q,k,v)]
        q,k = self.rope(q),self.rope(k)
        y = F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.0)
        return self.out(y.transpose(1,2).contiguous().view(b,t,d))
