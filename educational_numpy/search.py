"""Busca e diagnóstico causal, usando as mesmas restrições UTF-8 do chat.

Nenhum peso é alterado. Todos os escores usam temperatura 1, sem top-k,
sobre os tokens permitidos pelo UTF8Sampler.
"""
import codecs
from dataclasses import dataclass
import math
import unicodedata

import numpy as np

from .autograd import no_grad
from .sampling import UTF8Sampler


def _prompt(model, prompt):
    prompt = tuple(int(i) for i in prompt)
    if not 0 < len(prompt) <= model.cfg.context:
        raise ValueError(f"Prompt deve ter de 1 a {model.cfg.context} tokens")
    return prompt


def _distribution(model, sampler, ids, pending):
    transitions = sampler.transitions(pending)
    candidates = np.array(sorted(transitions), dtype=np.int64)
    with no_grad():
        logits = model.forward([ids[-model.cfg.context:]]).data[0, -1]
    scores = logits[candidates].astype(np.float64)
    if not np.isfinite(scores).all():
        raise FloatingPointError("Logits não finitos")
    shifted = scores - scores.max()
    logs = shifted - np.log(np.exp(shifted).sum())
    return candidates, logs, transitions


@dataclass(frozen=True)
class PathScore:
    ids: tuple
    log_probability: float

    @property
    def probability(self):
        return math.exp(self.log_probability)

    @property
    def mean_nll(self):
        return -self.log_probability / len(self.ids) if self.ids else 0.

    @property
    def perplexity(self):
        return math.exp(self.mean_nll) if self.mean_nll < 709 else math.inf


def score_path(model, tok, prompt, target, on_step=None):
    """Score the exact supplied token path, conditioning on fixed prompt IDs.

    The caller may include EOS as the final target. This is not a sum over
    alternate tokenizations. No sampling or retokenization of the prompt.
    """
    ids = _prompt(model, prompt)
    target = tuple(int(i) for i in target)
    sampler = UTF8Sampler(tok)
    pending = b""
    total = 0.
    eos = tok.SPECIAL["<EOS>"]
    for step, nxt in enumerate(target, 1):
        candidates, logs, transitions = _distribution(model, sampler, ids, pending)
        if nxt not in transitions:
            raise ValueError(f"Token {nxt} inválido no passo {step}")
        if nxt == eos and step != len(target):
            raise ValueError("EOS deve ser o último alvo")
        pos = int(np.searchsorted(candidates, nxt))
        total += float(logs[pos])
        if on_step is not None:
            on_step(step, candidates, np.exp(logs), None, nxt)
        pending = transitions[nxt]
        ids += (nxt,)
    if pending:
        raise ValueError("Alvo termina com caractere UTF-8 incompleto")
    return PathScore(target, total)


@dataclass(frozen=True)
class Beam(PathScore):
    pending: bytes = b""
    ended: bool = False

    def rank(self, length_penalty=0.):
        return self.log_probability / max(1, len(self.ids)) ** length_penalty


def beam_search(model, tok, prompt, max_new=64, width=5, length_penalty=0.):
    """Return up to width ranked token paths (including EOS if generated).

    Finished paths compete with active paths. On the final step paths
    ending with incomplete UTF-8 are excluded, without renormalizing.
    """
    prompt = _prompt(model, prompt)
    if max_new < 0 or width < 1 or not math.isfinite(length_penalty) or length_penalty < 0:
        raise ValueError("Parâmetros de beam search inválidos")
    sampler = UTF8Sampler(tok)
    eos = tok.SPECIAL["<EOS>"]
    beams = [Beam((), 0.)]
    last_complete = beams
    for step in range(max_new):
        proposed = []
        for path in beams:
            if path.ended:
                proposed.append(path)
                continue
            candidates, logs, transitions = _distribution(
                model, sampler, prompt + path.ids, path.pending)
            # At each parent all expansions have the same length.
            # The best width children suffice to find the global top width.
            order = np.argsort(-logs, kind="stable")
            kept = 0
            for pos in order:
                nxt = int(candidates[pos])
                pending = transitions[nxt]
                if step == max_new - 1 and pending:
                    continue
                proposed.append(Beam(path.ids + (nxt,),
                                     path.log_probability + float(logs[pos]),
                                     pending, nxt == eos))
                kept += 1
                if kept == width:
                    break
        beams = sorted(proposed, key=lambda b: (-b.rank(length_penalty), b.ids))[:width]
        complete = [b for b in beams if not b.pending]
        if complete:
            last_complete = complete
        if not beams:
            # All remaining paths may need more UTF-8 continuation bytes
            # than the token budget permits. Preserve exact earlier paths.
            return last_complete
        if all(b.ended for b in beams):
            break
    return [b for b in beams if not b.pending] or last_complete


_WORD_JOINERS = frozenset("-\u2010\u2011'\u2019")


def _word_base(char):
    return char.isalnum() or char == "_"


def _word_mark(char):
    return unicodedata.category(char).startswith("M")


def requires_word_separator(prompt):
    """Can a generated letter continue the final word of this prompt?"""
    end = len(prompt)
    if end and prompt[-1] in _WORD_JOINERS:
        end -= 1
    while end and _word_mark(prompt[end - 1]):
        end -= 1
    return bool(end and _word_base(prompt[end - 1]))


@dataclass(frozen=True)
class _WordPath:
    ids: tuple
    log_probability: float
    text: str
    pending: bytes


@dataclass(frozen=True)
class WordPrediction:
    words: dict
    no_word_mass: float
    pruned_mass: float
    unfinished_mass: float

    @property
    def word_mass(self):
        return math.fsum(self.words.values())

    @property
    def unresolved_mass(self):
        return self.pruned_mass + self.unfinished_mass


def _first_word(text, ended, require_separator):
    """Return (complete, word or None) for the first generated lexical span.

    Leading whitespace is allowed; initial punctuation or continuation of
    the prompt's last word is reported separately as no next word.
    Combining marks and internal hyphens/apostrophes belong to the word.
    A dangling connector needs one more character before it can be
    classified as internal or as a delimiter.
    """
    if require_separator and text and _word_base(text[0]):
        return True, None
    stripped = text.lstrip()
    if not stripped:
        return (ended, None)
    if not _word_base(stripped[0]):
        return True, None
    end = 1
    while end < len(stripped):
        char = stripped[end]
        if _word_base(char) or _word_mark(char):
            end += 1
        elif char in _WORD_JOINERS:
            if end + 1 < len(stripped) and _word_base(stripped[end + 1]):
                end += 2
            elif end + 1 == len(stripped) and not ended:
                return False, None
            else:
                break
        else:
            break
    if not ended and end == len(stripped):
        return False, None
    return True, unicodedata.normalize("NFC", stripped[:end])


def predict_words(model, tok, prompt, width=32, max_tokens=8, require_separator=False):
    """Approximate first completed-word probabilities across tokenizations.

    All valid child tokens of retained paths are considered. Terminal
    events are accumulated before pruning active paths; disjoint paths
    spelling the same word (including canonically equivalent Unicode forms)
    are summed. The result reports all unresolved
    probability mass, so word estimates are lower bounds, not normalized
    percentages conditional on the words discovered.
    """
    prompt = _prompt(model, prompt)
    if width < 1 or max_tokens < 1:
        raise ValueError("Limites da busca de palavras devem ser positivos")
    sampler = UTF8Sampler(tok)
    eos = tok.SPECIAL["<EOS>"]
    live = [_WordPath((), 0., "", b"")]
    words = {}
    no_word = 0.
    pruned = 0.
    unfinished = 0.
    for step in range(max_tokens):
        proposed = []
        for path in live:
            candidates, logs, transitions = _distribution(
                model, sampler, prompt + path.ids, path.pending)
            for nxt, logp in zip(candidates, logs):
                nxt = int(nxt)
                score = path.log_probability + float(logp)
                mass = math.exp(score)
                if not mass:
                    continue
                ended = nxt == eos
                decoded = "" if ended else codecs.utf_8_decode(
                    path.pending + tok.vocab[nxt], "strict", False)[0]
                text = path.text + decoded
                complete, word = _first_word(text, ended, require_separator)
                if complete:
                    if word is None:
                        no_word += mass
                    else:
                        words[word] = words.get(word, 0.) + mass
                elif step == max_tokens - 1:
                    unfinished += mass
                else:
                    proposed.append(_WordPath(path.ids + (nxt,), score, text,
                                              transitions[nxt]))
        proposed.sort(key=lambda p: (-p.log_probability, p.ids))
        pruned += math.fsum(math.exp(p.log_probability) for p in proposed[width:])
        live = proposed[:width]
        if not live:
            break
    return WordPrediction(words, no_word, pruned, unfinished)
