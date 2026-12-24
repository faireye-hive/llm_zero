import math
import torch
from torch import nn
import torch.nn.functional as F
from .embedding import TokenEmbedding
from .transformer import TransformerBlock
from .normalization import RMSNorm
from .lm_head import LMHead

PAD_ID, BOS_ID, EOS_ID, USER_ID, ASSISTANT_ID, SYSTEM_ID = 256, 257, 258, 259, 260, 261
DEFAULT_FORBIDDEN_IDS = (PAD_ID, BOS_ID, USER_ID, ASSISTANT_ID, SYSTEM_ID)


def build_packed_doc_mask_and_positions(ids, bos_id: int = BOS_ID):
    """Build per-document RoPE positions and causal block-diagonal attention mask."""
    b, t = ids.shape
    device = ids.device
    i = torch.arange(t, device=device)
    bos_pos = torch.where(ids == bos_id, i.unsqueeze(0), torch.zeros_like(ids))
    starts = torch.cummax(bos_pos, dim=1).values
    positions = i.unsqueeze(0) - starts
    same_doc = starts.unsqueeze(2) == starts.unsqueeze(1)
    causal = i.unsqueeze(1) >= i.unsqueeze(0)
    # Shape [B, 1, T, T], True = allowed to attend.
    attn_mask = (same_doc & causal.unsqueeze(0)).unsqueeze(1)
    return attn_mask, positions


class ModularLLM(nn.Module):
    def __init__(self, cfg, dropout: float = 0.0):
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout deve estar em [0, 1)")
        self.cfg = cfg
        self.dropout = float(dropout)
        self.embedding = TokenEmbedding(cfg.vocab_size, cfg.dim)
        self.blocks = nn.ModuleList(TransformerBlock(cfg, dropout=self.dropout) for _ in range(cfg.layers))
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.lm_head = LMHead()
        self.apply(self._init)
        # Menor desvio nas projeções de saída dos ramos residuais.
        for block in self.blocks:
            for layer in (block.attention.out, block.ffn.down):
                nn.init.normal_(layer.weight, std=0.02 / math.sqrt(2 * cfg.layers))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, ids, targets=None, last_only=False, *,
                packed_document_isolation=False, loss_weights=None,
                past_kvs=None, use_cache=False):
        if ids.ndim != 2 or not 0 < ids.shape[1] <= self.cfg.context:
            raise ValueError("IDs devem ter forma [batch, 1..context]")
        if past_kvs is not None and (not use_cache or len(past_kvs) != len(self.blocks)):
            raise ValueError("past_kvs exige use_cache=True e um cache por camada")
        if targets is not None and (targets.shape != ids.shape or last_only):
            raise ValueError("Alvos incompatíveis")
        if loss_weights is not None and targets is None:
            raise ValueError("loss_weights requer targets")
        attn_mask = positions = None
        if packed_document_isolation:
            if past_kvs is not None or use_cache:
                raise ValueError("packed_document_isolation não é combinado com KV cache")
            attn_mask, positions = build_packed_doc_mask_and_positions(ids)
        x = self.embedding(ids)
        new_kvs = [] if use_cache else None
        for idx, block in enumerate(self.blocks):
            past = past_kvs[idx] if past_kvs is not None else None
            if use_cache:
                x, present = block(x, attn_mask=attn_mask, positions=positions,
                                   past_kv=past, use_cache=True)
                new_kvs.append(present)
            else:
                x = block(x, attn_mask=attn_mask, positions=positions)
        x = self.norm(x)
        if last_only:
            x = x[:, -1:]
        logits = self.lm_head(x, self.embedding.weight)
        loss = None
        if targets is not None:
            if loss_weights is not None:
                per_token = F.cross_entropy(
                    logits.float().reshape(-1, self.cfg.vocab_size),
                    targets.reshape(-1),
                    ignore_index=-100,
                    reduction="none")
                if loss_weights.shape != targets.shape:
                    raise ValueError("loss_weights deve ter a mesma forma que targets")
                w = loss_weights.float().reshape(-1).masked_fill(targets.reshape(-1) == -100, 0.)
                denom = w.sum()
                loss = (per_token * w).sum() / denom.clamp_min(1e-12)
            else:
                loss = F.cross_entropy(
                    logits.float().reshape(-1, self.cfg.vocab_size),
                    targets.reshape(-1),
                    ignore_index=-100)
        if use_cache:
            return logits, loss, new_kvs
        return logits, loss

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())

    @torch.inference_mode()
    def generate(self, ids, max_new_tokens=100, temperature=0.8, top_k=50,
                 eos_id=EOS_ID, forbidden=DEFAULT_FORBIDDEN_IDS, use_cache=True):
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1:
            raise ValueError("generate espera [1,T] não vazio")
        if max_new_tokens < 0 or temperature < 0 or top_k < 0:
            raise ValueError("Parâmetros de geração inválidos")
        generated = ids
        past_kvs = None
        for _ in range(max_new_tokens):
            if use_cache and generated.shape[1] <= self.cfg.context:
                step_ids = generated if past_kvs is None else generated[:, -1:]
                logits, _, past_kvs = self(
                    step_ids, last_only=True, past_kvs=past_kvs, use_cache=True)
            else:
                past_kvs = None
                logits, _ = self(generated[:, -self.cfg.context:], last_only=True)
            scores = logits[:, -1, :].float()
            if forbidden:
                scores[:, list(forbidden)] = -torch.inf
            if temperature == 0:
                nxt = scores.argmax(-1, keepdim=True)
            else:
                scores = scores / temperature
                if top_k:
                    vals, indices = torch.topk(scores, min(top_k, scores.shape[-1]))
                    sample = torch.multinomial(vals.softmax(-1), 1)
                    nxt = indices.gather(-1, sample)
                else:
                    nxt = torch.multinomial(scores.softmax(-1), 1)
            generated = torch.cat((generated, nxt), dim=1)
            if nxt.item() == eos_id:
                break
        return generated
