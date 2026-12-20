from torch import nn
import torch.nn.functional as F

class LMHead(nn.Module):
    """Projeção sem parâmetros independentes: weight tying explícito."""
    def forward(self, x, embedding_weight):
        return F.linear(x, embedding_weight)
