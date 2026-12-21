"""Experimental V5 segmentation regularization, reusing the frozen V4 IDs.

Only selected multi-byte tokens are split. No new vocabulary, normalization,
or corpus writes. The canonical V4 tokenizer remains the inference tokenizer.
"""
import math


class SegmentationRegularizer:
    def __init__(self, tokenizer, probability):
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Probabilidade de segmentação inválida")
        self.tok = tokenizer
        self.probability = probability
        self.cache = {}

    def alternatives(self, idx):
        if idx not in self.cache:
            piece = self.tok.vocab.get(idx, b"")
            # Prefer character boundaries; a single multibyte character
            # can still be represented by its original UTF-8 bytes.
            cuts = [i for i in range(1, len(piece)) if piece[i] & 0xc0 != 0x80]
            if not cuts:
                cuts = list(range(1, len(piece)))
            self.cache[idx] = tuple(dict.fromkeys(
                tuple(self.tok._segment(piece[:i]) + self.tok._segment(piece[i:]))
                for i in cuts))
        return self.cache[idx]

    def split(self, ids, rng, max_length=None):
        """Lossless alternative segmentation with optional expansion budget.

        max_length never truncates input: alternatives that do not fit the
        remaining budget are skipped. Special IDs are copied exactly.
        """
        ids = list(map(int, ids))
        budget = math.inf if max_length is None else max_length - len(ids)
        if budget < 0:
            raise ValueError("Sequência original excede o limite")
        if not self.probability:
            return ids
        result = []
        for idx in ids:
            piece = self.tok.vocab.get(idx, b"")
            if len(piece) > 1 and budget > 0 and rng.random() < self.probability:
                options = [seq for seq in self.alternatives(idx) if len(seq)-1 <= budget]
                if options:
                    seq = options[int(rng.integers(len(options)))]
                    result.extend(seq)
                    budget -= len(seq)-1
                    continue
            result.append(idx)
        return result
