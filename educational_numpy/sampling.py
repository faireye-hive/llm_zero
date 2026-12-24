"""Geração com validador incremental de UTF-8; não altera a rede."""
import codecs
import numpy as np

from .autograd import no_grad

class UTF8Sampler:
    def __init__(self,tok):
        self.tok=tok
        self.cache={}
    def transitions(self,pending):
        if pending in self.cache:
            return self.cache[pending]
        allowed={}
        for idx,piece in self.tok.vocab.items():
            try:
                text,used=codecs.utf_8_decode(pending+piece,"strict",False)
            except UnicodeDecodeError:
                continue
            # Evita caracteres de controle indesejados na saída de chat.
            if any((ord(c)<32 and c not in "\n\r\t") or 127<=ord(c)<=159 for c in text):
                continue
            allowed[idx]=(pending+piece)[used:]
        if not pending:
            allowed[self.tok.SPECIAL["<EOS>"]]=b""
        self.cache[pending]=allowed
        return allowed

def generate_utf8(model,tok,prompt,max_new=64,temperature=0.,top_k=40,seed=42,
                  on_step=None, on_finish=None, *, use_cache=True):
    """Optional on_step receives (step, IDs, base_probs, sample_probs, chosen).

    Base probabilities use temperature 1 over all valid UTF-8 candidates.
    sample_probs are the actual distribution after temperature and top-k;
    None denotes deterministic greedy selection. EOS is reported too.
    Optional on_finish(reason, discarded_utf8_tokens) never changes sampling.
    """
    if not prompt or len(prompt)>model.cfg.context:
        raise ValueError(f"Prompt deve ter de 1 a {model.cfg.context} tokens; encurte a pergunta")
    if max_new<0 or top_k<0 or temperature<0 or not np.isfinite(temperature):
        raise ValueError("Parâmetros de geração inválidos")
    if max_new==0:
        if on_finish is not None:
            on_finish("token_budget",0)
        return []
    rng=np.random.default_rng(seed)
    sampler=UTF8Sampler(tok)
    ids=list(prompt)
    result=[]
    pending=b""
    complete=0
    reason="token_budget"
    past_kvs = None
    cache_forward = getattr(model, "_forward_kv", None) if use_cache else None
    for step in range(1,max_new+1):
        if callable(cache_forward) and len(ids) <= model.cfg.context:
            if past_kvs is None:
                scores, past_kvs = cache_forward([ids])
            else:
                scores, past_kvs = cache_forward([[ids[-1]]], past_kvs, len(ids)-1)
            logits = scores[0]
        else:
            # The previous sliding-window semantics reset positions when the context is full.
            past_kvs = None
            with no_grad():
                logits=model.forward([ids[-model.cfg.context:]]).data[0,-1]
        transitions=sampler.transitions(pending)
        candidates=np.array(sorted(transitions),dtype=np.int64)
        scores=logits[candidates].astype(np.float64)
        if not np.isfinite(scores).all():
            raise FloatingPointError("Logits não finitos")
        sample_probs=None
        if temperature==0:
            nxt=int(candidates[scores.argmax()])
        else:
            k=min(top_k,len(candidates)) if top_k else len(candidates)
            top=np.argsort(scores)[-k:]
            z=(scores[top]-scores[top].max())/temperature
            probs=np.exp(z)
            probs=probs/probs.sum()
            nxt=int(rng.choice(candidates[top],p=probs))
            if on_step is not None:
                sample_probs=np.zeros_like(scores)
                sample_probs[top]=probs
        if on_step is not None:
            base_probs=np.exp(scores-scores.max())
            base_probs/=base_probs.sum()
            on_step(step,candidates,base_probs,sample_probs,nxt)
        if nxt==tok.SPECIAL["<EOS>"]:
            reason="eos"
            break
        ids.append(nxt)
        result.append(nxt)
        pending=transitions[nxt]
        if not pending:
            complete=len(result)
    # Se o limite interrompeu um caractere multi-byte, corta apenas o
    # sufixo incompleto. EOS nunca é aceito com bytes pendentes.
    if on_finish is not None:
        on_finish(reason,len(result)-complete)
    return result[:complete]
