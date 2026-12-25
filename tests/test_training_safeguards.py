from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from educational_numpy import lab
from educational_numpy.compare import compare
from educational_numpy.data_v2 import DataV2, EOS, USER, pad_conversations
from educational_numpy.lab_examples import demo, exchange
from educational_numpy.training_v3 import regularize_batch
from prepare_chat_dataset import conversations, prepare, split
from scripts.prepare_ryzen import ensure_data
from split_dataset import document_key
from tokenizer_v4 import HybridTokenizerV4
from tokenizer_v5 import SegmentationRegularizer


class TrainingSafeguards(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.input = self.root/"treino.txt"

    def test_cache_requires_matching_source_options_and_files(self):
        source = "".join(f"Documento alpha numero {n}.\n" for n in range(1, 76))
        self.input.write_text(source, encoding="utf-8")
        args = self.input, self.root/"split", self.root/"split/tok.json", self.root/"tokens"
        with redirect_stdout(io.StringIO()):
            ensure_data(*args, 300)
            ensure_data(*args, 300)
        self.input.write_text(source.replace("alpha", "beta"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Corpus"):
            ensure_data(*args, 300)
        self.input.write_text(source, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "configuração"):
            ensure_data(*args, 301)
        for path in (args[2], args[1]/"train.txt", args[3]/"manifest.json",
                     args[3]/"tokenizer_v4.json", args[3]/"val.bin"):
            saved = path.read_bytes()
            path.write_bytes(saved + b" ")
            with self.assertRaisesRegex(ValueError, "alterado"):
                ensure_data(*args, 300)
            path.write_bytes(saved)
        (args[3]/"ryzen-cache.json").unlink()
        with self.assertRaisesRegex(ValueError, "incompleto"):
            ensure_data(*args, 300)

    def test_group_by_normalized_does_not_change_text(self):
        questions = [q for n in range(1, 101) for q in
                     (f"Qual é o dobro de {n}?", f"qual é o dobro de {n}?",
                      f" QUAL  e\u0301 o dobro de {n} ? ")]
        self.input.write_text("".join(json.dumps(exchange(q, "ok"))+"\n" for q in questions),
                              encoding="utf-8")
        paths = [self.root/"train", self.root/"val"]
        split(self.input, *paths, .1, 42)
        train, val = [[msgs[0]["content"] for msgs in conversations(p)] for p in paths]
        self.assertCountEqual(train+val, questions)
        self.assertFalse(set(map(document_key, train)) & set(map(document_key, val)))
        split(self.input, *paths, .1, 42, group_by="exact")
        groups = [{document_key(m[0]["content"]) for m in conversations(p)} for p in paths]
        self.assertTrue(groups[0] & groups[1])

    def test_per_turn_stop_keeps_legacy_prompt_and_resume_identity(self):
        _, chat = demo(self.root/"demo", "chat")
        frozen = self.root/"frozen.json"
        HybridTokenizerV4().save(frozen)
        folder = self.root/"chat"
        with redirect_stdout(io.StringIO()):
            manifest = prepare(chat, folder, existing_tokenizer=frozen)
        data = DataV2(folder, 128)
        self.assertEqual(frozen.read_bytes(), data.token_path.read_bytes())
        x, y, valid, mask = data.batch("val", [0])
        self.assertEqual(int((x == USER).sum()), 2)
        self.assertEqual(int(((y == EOS) & mask).sum()), 2)
        self.assertFalse(mask[y == USER].any())
        self.assertEqual(int((y == USER).sum()), 1)
        np.testing.assert_array_equal(x[0], data.sequence("val", 0)[:-1])
        with self.assertRaisesRegex(ValueError, "conversation"):
            DataV2(folder, 128, "packed")
        del manifest["turn_end"]
        (folder/"manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        legacy = DataV2(folder, 128)
        self.assertNotEqual(data.identity, legacy.identity)
        self.assertNotIn("turn_end", legacy.identity)
        old_x, old_y, _, old_mask = legacy.batch("val", [0])
        np.testing.assert_array_equal(x, old_x)
        self.assertEqual(int(((old_y == EOS) & old_mask).sum()), 1)

    def test_subword_dropout_rebuilds_turns_from_input_and_respects_padding(self):
        tok = HybridTokenizerV4()
        tok._add(b"dia", "word", 4)
        seq = [257, 261, 89, USER, 65, 260, *tok.encode("dia"), USER, 67, 260, 68, EOS]
        original = pad_conversations([seq, [257, USER, 65, 260, 66, EOS]], turn_end="each")
        class Data:
            sampling, context, turn_end = "conversation", 32, "each"
        x, y, valid, mask = regularize_batch(Data(), original,
                                            SegmentationRegularizer(tok, 1.), np.random.default_rng(2))
        self.assertEqual((x[0] == USER).sum(), 2)
        self.assertEqual(y[0, mask[0]].tolist(), [100, 105, 97, EOS, 68, EOS])
        self.assertEqual(y[1, mask[1]].tolist(), [66, EOS])
        self.assertFalse(mask[~valid].any())

    def test_comparison_of_base_and_chat_on_common_splits(self):
        base, chat = self.root/"base", self.root/"chat"
        source, pairs = demo(self.root/"demo", "chat")
        with redirect_stdout(io.StringIO()):
            lab.base_data(source, base, dim=8, heads=2, hidden=16, layers=1, vocab=300, context=128)
            lab.fit(base, 2, batch=1, interval=1)
            lab.sft_data(pairs, chat, base/"model/last.npz")
            lab.fit(chat, 2, batch=1, interval=1)
        models = [base/"model/last.npz", chat/"model/last.npz"]
        cases = Path(__file__).resolve().parents[1]/"examples/habilidades.jsonl"
        result = compare(models, text_data=base/"tokens", chat_data=chat/"tokens",
                         batches=0, cases=cases, budget=2)
        a, b = result["models"]
        self.assertEqual(a["skills"]["codigo"]["cases"], 2)
        for name in ("text", "chat"):
            self.assertEqual(a[name]["delta_val_loss"], 0)
            self.assertEqual(a[name]["val"]["tokens"], b[name]["val"]["tokens"])
            self.assertAlmostEqual(b[name]["delta_val_loss"],
                                   b[name]["val"]["loss"]-a[name]["val"]["loss"])
        self.input.write_text(json.dumps(dict(tipo="chat", pergunta="MEU NÚMERO FAVORITO É 1.",
                                              resposta="ok")), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "já presente"):
            compare(models, chat_data=chat/"tokens", cases=self.input)
