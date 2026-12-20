from torch import nn
import torch.nn.functional as F

class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate = nn.Linear(dim,hidden,bias=False)
        self.up = nn.Linear(dim,hidden,bias=False)
        self.down = nn.Linear(hidden,dim,bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))
