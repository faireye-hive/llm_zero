import math
import torch
from torch import nn
import torch.nn.functional as F
from .embedding import TokenEmbedding
from .transformer import TransformerBlock
from .normalization import RMSNorm
from .lm_head import LMHead

class ModularLLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embedding = TokenEmbedding(cfg.vocab_size,cfg.dim)
        self.blocks = nn.ModuleList(TransformerBlock(cfg) for _ in range(cfg.layers))
        self.norm = RMSNorm(cfg.dim,cfg.norm_eps)
        self.lm_head = LMHead()
        self.apply(self._init)
        # Menor desvio nas projeções de saída dos ramos residuais.
        for block in self.blocks:
            for layer in (block.attention.out, block.ffn.down):
                nn.init.normal_(layer.weight, std=0.02/math.sqrt(2*cfg.layers))

    @staticmethod
    def _init(m):
        if isinstance(m,(nn.Linear,nn.Embedding)):
            nn.init.normal_(m.weight,mean=0.0,std=0.02)

    def forward(self, ids, targets=None, last_only=False):
        if ids.ndim != 2 or not 0 < ids.shape[1] <= self.cfg.context:
            raise ValueError("IDs devem ter forma [batch, 1..context]")
        if targets is not None and (targets.shape != ids.shape or last_only):
            raise ValueError("Alvos incompatíveis")
        x = self.embedding(ids)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        if last_only:
            x = x[:,-1:]
        logits = self.lm_head(x,self.embedding.weight)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().reshape(-1,self.cfg.vocab_size),
                                   targets.reshape(-1),ignore_index=-100)
        return logits, loss

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())

    @torch.inference_mode()
    def generate(self, ids, max_new_tokens=100, temperature=0.8, top_k=50,
                 eos_id=258, forbidden=(256,257,259,260,261)):
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1:
            raise ValueError("generate espera [1,T] não vazio")
        if max_new_tokens < 0 or temperature < 0 or top_k < 0:
            raise ValueError("Parâmetros de geração inválidos")
        generated = ids
        for _ in range(max_new_tokens):
            logits, _ = self(generated[:,-self.cfg.context:],last_only=True)
            scores = logits[:,-1,:].float()
            if forbidden:
                scores[:,list(forbidden)] = -torch.inf
            if temperature == 0:
                nxt = scores.argmax(-1,keepdim=True)
            else:
                scores = scores / temperature
                if top_k:
                    vals, indices = torch.topk(scores,min(top_k,scores.shape[-1]))
                    sample = torch.multinomial(vals.softmax(-1),1)
                    nxt = indices.gather(-1,sample)
                else:
                    nxt = torch.multinomial(scores.softmax(-1),1)
            generated = torch.cat((generated,nxt),dim=1)
            if nxt.item() == eos_id:
                break
        return generated
