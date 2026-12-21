import math
import unittest

import numpy as np

from config import ModelConfig
from educational_numpy.autograd import Tensor
from educational_numpy.sampling import generate_utf8
from educational_numpy.search import (
    beam_search, predict_words, requires_word_separator, score_path,
)
from tokenizer_v4 import HybridTokenizerV4


class Fake:
    """A tiny conditional distribution with known nonzero token masses."""
    def __init__(self, tok, table):
        self.cfg = ModelConfig(tok.vocab_size, dim=8, layers=1, heads=2,
                               hidden_dim=16, context=16)
        self.tok = tok
        self.table = table

    def forward(self, ids):
        z = np.full((1, len(ids[0]), self.cfg.vocab_size), -1000., dtype=np.float64)
        prefix = tuple(ids[0][1:])
        probs = self.table.get(prefix, {self.tok.SPECIAL["<EOS>"]: 1.})
        for idx, prob in probs.items():
            z[0, -1, idx] = math.log(prob)
        return Tensor(z)


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.tok = HybridTokenizerV4()
        self.bos = self.tok.SPECIAL["<BOS>"]
        self.eos = self.tok.SPECIAL["<EOS>"]

    def test_beam_beats_greedy_and_matches_score(self):
        a, b, c, d, x, y = map(ord, "abcdxy")
        model = Fake(self.tok, {
            (): {a: .6, b: .4},
            (a,): {c: .5, d: .5},
            (b,): {x: .95, y: .05},
        })
        greedy = generate_utf8(model, self.tok, [self.bos], 2)
        self.assertEqual(greedy, [a, c])
        beams = beam_search(model, self.tok, [self.bos], 2, 2)
        self.assertEqual(beams[0].ids, (b, x))
        self.assertAlmostEqual(beams[0].probability, .38)
        self.assertAlmostEqual(beams[1].probability, .30)
        events = []
        score = score_path(model, self.tok, [self.bos], beams[0].ids,
                           on_step=lambda *args: events.append(args))
        self.assertAlmostEqual(score.log_probability, beams[0].log_probability)
        self.assertAlmostEqual(score.perplexity, .38 ** -.5)
        self.assertEqual([e[-1] for e in events], [b, x])
        self.assertAlmostEqual(float(events[0][2].sum()), 1.)

    def test_eos_and_utf8(self):
        a = ord("a")
        model = Fake(self.tok, {(): {self.eos: .6, a: .4}})
        beams = beam_search(model, self.tok, [self.bos], 4, 2)
        self.assertEqual(beams[0].ids, (self.eos,))
        self.assertTrue(beams[0].ended)
        self.assertEqual(beams[1].ids, (a, self.eos))
        self.assertAlmostEqual(beams[1].probability, .4)
        self.assertEqual(beam_search(model, self.tok, [self.bos], 0, 2)[0].ids, ())
        # A 4-byte UTF-8 prefix cannot finish after just one more byte.
        model = Fake(self.tok, {(): {0xF0: 1.}, (0xF0,): {0x9F: 1.}})
        beams = beam_search(model, self.tok, [self.bos], 2, 1)
        self.assertEqual(beams[0].ids, ())
        self.assertEqual(beams[0].log_probability, 0.)
        with self.assertRaises(ValueError):
            score_path(model, self.tok, [self.bos], [0xF0])
        with self.assertRaises(ValueError):
            score_path(model, self.tok, [self.bos], [self.eos, a])
        with self.assertRaises(ValueError):
            score_path(model, self.tok, [self.bos], [0x80])

    def test_word_mass_across_segmentations(self):
        tok = self.tok
        for piece in (b" a", b" b ", b"a "):
            tok._add(piece, "word", 2)
        space, a, punctuation = map(ord, " a!")
        whole_a = tok._reverse[b" a"]
        whole_b = tok._reverse[b" b "]
        a_space = tok._reverse[b"a "]
        model = Fake(tok, {
            (): {whole_a: .4, space: .3, whole_b: .2, punctuation: .1},
            (whole_a,): {space: .5, self.eos: .5},
            (space,): {a: .5, a_space: .5},
        })
        full = predict_words(model, tok, [self.bos], 10, 3, True)
        self.assertAlmostEqual(full.words["a"], .7)
        self.assertAlmostEqual(full.words["b"], .2)
        self.assertAlmostEqual(full.no_word_mass, .1)
        self.assertAlmostEqual(full.unresolved_mass, 0.)
        small = predict_words(model, tok, [self.bos], 1, 3, True)
        self.assertAlmostEqual(small.words["a"], .4)
        self.assertAlmostEqual(small.pruned_mass, .3)
        self.assertAlmostEqual(small.word_mass + small.no_word_mass + small.unresolved_mass, 1.)
        short = predict_words(model, tok, [self.bos], 10, 1, True)
        self.assertAlmostEqual(short.unfinished_mass, .7)
        self.assertNotIn("a", short.words)
        self.assertAlmostEqual(short.word_mass + short.no_word_mass + short.unresolved_mass, 1.)

    def test_word_boundary_and_unicode(self):
        model = Fake(self.tok, {
            (): {ord("a"): .5, 0xc3: .5},
            (0xc3,): {0xa1: 1.},
            (0xc3, 0xa1): {ord(" "): 1.},
        })
        result = predict_words(model, self.tok, [self.bos], 4, 3)
        self.assertAlmostEqual(result.words["á"], .5)
        self.assertAlmostEqual(result.words["a"], .5)
        result = predict_words(model, self.tok, [self.bos], 4, 3, True)
        self.assertAlmostEqual(result.no_word_mass, 1.)
        self.assertFalse(result.words)

    def test_word_keeps_combining_marks_and_internal_connectors(self):
        tok = self.tok
        for text, word in [
            (" café.", "café"), (" cafe\u0301.", "café"),
            (" guarda-chuva.", "guarda-chuva"), (" guarda‑chuva.", "guarda‑chuva"),
            (" d’água.", "d’água"), (" guarda-", "guarda"), (" guarda - chuva", "guarda"),
        ]:
            with self.subTest(text=text):
                ids = tok.encode(text, eos=True)
                model = Fake(tok, {tuple(ids[:i]): {nxt: 1.} for i, nxt in enumerate(ids)})
                predicted = predict_words(model, tok, [self.bos], 1, 32, True)
                self.assertEqual(predicted.words, {word: 1.})
                self.assertEqual(tok.decode(generate_utf8(model, tok, [self.bos], 32)), text)

    def test_canonical_forms_share_mass_and_prompt_combining_mark_needs_separator(self):
        tok = self.tok
        nfc, nfd = (text.encode() for text in (" café ", " cafe\u0301 "))
        for piece in (nfc, nfd):
            tok._add(piece, "word", 2)
        model = Fake(tok, {(): {tok._reverse[nfc]: .4, tok._reverse[nfd]: .6}})
        result = predict_words(model, tok, [self.bos], 2, 1, True)
        self.assertEqual(list(result.words), ["café"])
        self.assertAlmostEqual(result.words["café"], 1.)
        self.assertTrue(requires_word_separator("cafe\u0301"))
        self.assertTrue(requires_word_separator("guarda-"))
        self.assertFalse(requires_word_separator("cafe\u0301 "))
        self.assertFalse(requires_word_separator(" "))
        self.assertFalse(requires_word_separator("-"))

    def test_invalid_parameters(self):
        model = Fake(self.tok, {})
        with self.assertRaises(ValueError):
            beam_search(model, self.tok, [self.bos], width=0)
        with self.assertRaises(ValueError):
            predict_words(model, self.tok, [self.bos], max_tokens=0)
        with self.assertRaises(ValueError):
            score_path(model, self.tok, [], [self.eos])


if __name__ == "__main__":
    unittest.main()
