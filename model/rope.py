import torch
from torch import nn

class RotaryEmbedding(nn.Module):
    """Posições RoPE, dimensões adjacentes giradas em pares."""
    def __init__(self, head_dim, context, theta=10000.0):
        super().__init__()
        inv = theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        angles = torch.outer(torch.arange(context, dtype=torch.float32), inv)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x, offset=0):
        # x: B,H,T,D
        t = x.shape[-2]
        if offset < 0 or offset+t > self.cos.shape[0]:
            raise ValueError("RoPE: posição fora do contexto")
        c = self.cos[offset:offset+t].to(x.dtype)[None,None]
        s = self.sin[offset:offset+t].to(x.dtype)[None,None]
        even, odd = x[...,0::2], x[...,1::2]
        return torch.stack((even*c-odd*s, even*s+odd*c), dim=-1).flatten(-2)
