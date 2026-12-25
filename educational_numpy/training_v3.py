"""Shared, testable NumPy V3 training and validation operations."""
import math
import numpy as np

from .autograd import no_grad
from .data_v2 import BOS, EOS, pad_conversations, loss_weights
from .loss_v2 import weighted_cross_entropy, token_nll
from .sampling import generate_utf8
from .search import beam_search


def token_byte_lengths(tok):
    lengths = np.zeros(tok.vocab_size, dtype=np.int64)
    for idx, piece in tok.vocab.items():
        lengths[idx] = len(piece)
    return lengths


def corpus_totals(data, lengths):
    """Eligible canonical targets and text bytes (no padding or BOS input)."""
    if data.sampling == "conversation":
        targets = int(np.sum(data.spans["train"][:, 1] - data.spans["train"][:, 0] - 1))
        byte_count = sum(int(lengths[data.arrays["train"][lo+1:hi]].sum())
                         for lo, hi in data.spans["train"])
    else:
        n_bos = data.packed_documents["train"] if getattr(data, "packed_document_isolation", False) else 1
        targets = len(data.arrays["train"]) - n_bos
        byte_count = sum(int(lengths[data.arrays["train"][i:i+1_000_000]].sum())
                         for i in range(1, len(data.arrays["train"]), 1_000_000))
    return {"canonical_targets": targets, "text_bytes": byte_count}


def regularize_batch(data, batch, regularizer, rng):
    """Augment training windows only; preserve all conversation boundaries."""
    if regularizer is None or not regularizer.probability:
        return batch
    x, y, valid, assistant = batch
    seqs = []
    for i in range(len(x)):
        # For packed rows, BOS targets can be masked but remain in the input.
        # Dropping them before augmentation would silently rejoin documents.
        if data.sampling == "conversation":
            # Os alvos podem ter EOS no lugar de USER. Recupere os papéis de x.
            n = int(valid[i].sum())
            seq = [*map(int, x[i, :n]), int(y[i, n-1])]
            seqs.append(regularizer.split(seq, rng, max_length=data.context+1))
        else:
            seq = [int(x[i, 0]), *map(int, y[i])]
            # The packed sample is a fixed-length context window, not a
            # document. Expanding it may move its right boundary left.
            seqs.append(regularizer.split(seq, rng)[:len(seq)])
    if data.sampling == "conversation":
        return pad_conversations(seqs, turn_end=getattr(data, "turn_end", "final"))
    arr = np.asarray(seqs, dtype=np.int64)
    x, y = arr[:, :-1], arr[:, 1:]
    valid = y != BOS if getattr(data, "packed_document_isolation", False) else np.ones_like(y, dtype=bool)
    return x, y, valid, np.zeros_like(y, dtype=bool)


def accumulate_gradients(model, microbatches, mode, user_weight, dropout=0., rngs=None,
                         packed_eos_weight=1., *, packed_document_isolation=False):
    """Gradient of the combined weighted mean, even with unequal microbatches."""
    batches = list(microbatches)
    weighted = [loss_weights(valid, assistant, mode, user_weight)
                for x, y, valid, assistant in batches]
    if packed_eos_weight != 1.:
        # Line-based corpora insert EOS at every nonblank line. A short line
        # should still teach when to stop, just not outweigh its text.
        if not 0. < packed_eos_weight <= 1. or mode != "all":
            raise ValueError("Peso de EOS exige loss all e valor em (0, 1]")
        for (_, y, _, _), w in zip(batches, weighted):
            w[y == EOS] *= packed_eos_weight
    masses = [float(w.sum(dtype=np.float64)) for w in weighted]
    total = math.fsum(masses)
    if total <= 0:
        raise ValueError("Passo sem alvos supervisionados")
    if rngs is None:
        rngs = [None]*len(batches)
    if len(rngs) != len(batches):
        raise ValueError("RNGs incompatíveis com microbatches")
    model.zero_grad()
    loss_sum = 0.
    forward_options = {"packed_document_isolation": True} if packed_document_isolation else {}
    for (x, y, _, _), w, mass, rng in zip(batches, weighted, masses, rngs):
        if not mass:
            continue
        loss = weighted_cross_entropy(model.forward(x, dropout=dropout, rng=rng, **forward_options), y, w)
        if not np.isfinite(loss.data):
            raise FloatingPointError("Loss não finita; último checkpoint preservado")
        loss_sum += float(loss.data)*mass
        # Independent autograd graphs accumulate into the shared parameters.
        # Scaling by target mass is essential for padded/weighted chat.
        (loss*(mass/total)).backward(release=True)
    return loss_sum/total, total


def evaluate_v3(model, data, batch_size, max_batches, seed, lengths=None, *, split="val"):
    """Teacher-forcing metrics, with canonical segmentation and dropout off."""
    lengths = token_byte_lengths(data.tok) if lengths is None else lengths
    stats = {name: {"nll": 0., "count": 0, "correct": 0, "bytes": 0, "text_nll": 0.}
             for name in ("all", "assistant")}
    forward_options = ({"packed_document_isolation": True}
                       if getattr(data, "packed_document_isolation", False) else {})
    batches = (data.validation_batches(batch_size, max_batches, seed) if split == "val"
               else data.evaluation_batches(batch_size, max_batches, seed, split))
    for x, y, valid, assistant in batches:
        with no_grad():
            logits = model.forward(x, **forward_options).data
        nll = token_nll(logits, y)
        hits = logits.argmax(axis=-1) == y
        sizes = lengths[y]
        for name, mask in (("all", valid), ("assistant", valid & assistant)):
            s = stats[name]
            s["nll"] += float(nll[mask].sum(dtype=np.float64))
            s["count"] += int(mask.sum())
            s["correct"] += int(hits[mask].sum())
            s["bytes"] += int(sizes[mask].sum())
            s["text_nll"] += float(nll[mask & (sizes > 0)].sum(dtype=np.float64))
    out = {}
    for name, s in stats.items():
        n, byte_count = s["count"], s["bytes"]
        out[name+"_tokens"] = n
        out[name+"_bytes"] = byte_count
        if n:
            loss = s["nll"]/n
            if not math.isfinite(loss):
                raise FloatingPointError("Loss de validação não finita")
            out[name+"_loss"] = loss
            out[name+"_accuracy"] = s["correct"]/n
            out[name+"_perplexity"] = math.exp(loss) if loss < 709 else None
        if byte_count:
            # Primary BPB includes predicted structural tokens' cost.
            out[name+"_bits_per_byte"] = s["nll"]/(math.log(2)*byte_count)
            out[name+"_text_bits_per_byte"] = s["text_nll"]/(math.log(2)*byte_count)
    return out


def generation_examples(model, tok, sampling, prompts, max_new, beam_width, seed):
    examples = []
    for i, prompt in enumerate(prompts):
        ids = tok.encode(prompt, bos=True)
        if sampling == "conversation":
            ids = [tok.SPECIAL["<BOS>"], tok.SPECIAL["<USER>"]] + ids[1:] + [tok.SPECIAL["<ASSISTANT>"]]
        if len(ids) > model.cfg.context:
            examples.append({"prompt": prompt, "error": "prompt maior que o contexto"})
            continue
        if beam_width > 1:
            beams = beam_search(model, tok, ids, max_new=max_new, width=beam_width)
            result = beams[0].ids
        else:
            result = generate_utf8(model, tok, ids, max_new=max_new, temperature=0, seed=seed+i)
        examples.append({"prompt": prompt, "generated": tok.decode(result)})
    return examples
