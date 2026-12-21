"""Read-only, same-document prefix/suffix examples for the NumPy pretrainer."""
import codecs

import numpy as np


def _spans(ids, bos, eos):
    # Stream offsets rather than materializing a list of millions of documents.
    start = None
    for off in range(0, len(ids), 65536):
        block = ids[off:off + 65536]
        for i in np.flatnonzero((block == bos) | (block == eos)):
            index = off + int(i)
            if ids[index] == bos:
                start = index + 1
            elif start is not None:
                yield start, index
                start = None


def _cut(tok, seq, context, reference_tokens):
    """Split only between whole tokens AND complete UTF-8 characters."""
    ids = list(map(int, seq[:context - 1 + reference_tokens]))
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    offsets = {0: 0}
    chunks, count = [], 0
    for pos, idx in enumerate(ids, 1):
        if idx not in tok.vocab:  # never surface role IDs in a plain-text probe
            return None
        text = decoder.decode(tok.vocab[idx])
        chunks.append(text)
        count += len(text)
        if not decoder.getstate()[0]:
            offsets[pos] = count
    text = "".join(chunks)
    midpoint = min((len(seq) + 1) // 2, max(1, context // 2))
    cuts = []
    for pos, char in offsets.items():
        if not 0 < pos < context or not 0 < char < len(text):
            continue
        # Prefer a complete word, then the boundary closest to the midpoint.
        word_boundary = (text[char - 1].isalnum() != text[char].isalnum())
        cuts.append((not word_boundary, abs(pos - midpoint), pos, char))
    for _, _, pos, char in sorted(cuts):
        end = min(len(ids), pos + reference_tokens)
        while end > pos and end not in offsets:
            end -= 1
        if end > pos and text[:char].strip() and text[char:offsets[end]].strip():
            return [tok.SPECIAL["<BOS>"], *ids[:pos]], ids[pos:end]
    return None


def heldout_completions(tok, ids, context, limit, reference_tokens=32):
    """First distinct eligible document prefixes in val; never use train or EOS."""
    if context < 2 or limit <= 0 or reference_tokens <= 0:
        return
    seen = set()
    for lo, hi in _spans(ids, tok.SPECIAL["<BOS>"], tok.SPECIAL["<EOS>"]):
        result = _cut(tok, ids[lo:hi], context, reference_tokens)
        if result is None:
            continue
        prefix, suffix = result
        key = tuple(prefix)
        if key in seen:
            continue
        seen.add(key)
        yield prefix, suffix
        if len(seen) >= limit:
            return
