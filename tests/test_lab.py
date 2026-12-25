from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from educational_numpy import lab
from educational_numpy.dialogue import prompt_with_history, Dialogue
from educational_numpy.lab_examples import demo, TASKS
from prepare_chat_dataset import encode_conversation, conversations
from tokenizer_v4 import HybridTokenizerV4


class LabTests(unittest.TestCase):
    def test_history_preserves_roles_and_removes_whole_turns(self):
        tok = HybridTokenizerV4()
        turns = [("primeira", "um"), ("segunda", "dois")]
        expected = encode_conversation(tok, [
            dict(role="system", content="PT"), dict(role="user", content="segunda"),
            dict(role="assistant", content="dois"), dict(role="user", content="terceira"),
            dict(role="assistant", content="A")])[:-2]
        ids, kept = prompt_with_history(tok, "terceira", turns, len(expected), "PT")
        self.assertEqual((ids, kept), (expected, 1))
        with self.assertRaises(ValueError):
            prompt_with_history(tok, "pergunta", turns, 3)

    def test_profiles_and_qa(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            for task in TASKS:
                _, path = demo(folder/task, task)
                rows = list(conversations(path))
                self.assertGreaterEqual(len(rows), 60)
                if task == "chat":
                    self.assertEqual(len(rows[0]), 4)
                if task == "codigo":
                    self.assertIn("\n    return", rows[0][-1]["content"])
            source, dst = folder/"qa", folder/"out"
            source.write_text('{"pergunta":"Que cor?", "resposta":"Azul."}\n', encoding="utf-8")
            lab.normalize_pairs(source, dst)
            self.assertEqual(next(conversations(dst))[1]["content"], "Azul.")

    def test_scoring_does_not_run_generated_code(self):
        with patch.object(Dialogue, "ask", return_value=("raise RuntimeError('never')", 0)):
            self.assertTrue(lab.grade(None, None, "Q", "", "codigo")["syntax_ok"])
        with patch.object(Dialogue, "ask", return_value=("7 + 4 = 11\nResposta: 11", 0)):
            self.assertTrue(lab.grade(None, None, "Q", "11", "raciocinio")["correct_final"])
            self.assertFalse(lab.grade(None, None, "Q", "1", "raciocinio")["correct_final"])

    def test_pipeline_and_portable_resume(self):
        with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()):
            folder = Path(root)
            source, chat = demo(folder/"demo")
            base, sft = folder/"base", folder/"sft"
            lab.base_data(source, base, dim=8, heads=2, hidden=16, layers=1, vocab=300, context=160)
            lab.fit(base, 2, batch=1, interval=1)
            lab.sft_data(chat, sft, base/"model/last.npz")
            lab.fit(sft, 2, batch=1, interval=1)
            saved = folder/"restored"
            lab.restore(sft, saved)
            (base/"model/last.npz").unlink()
            lab.fit(saved, 3, resume=True)
            path = lab.evaluate(saved, checkpoint="last", examples=1, budget=3)
            _, _, meta, _ = lab.load_model(path)
            self.assertEqual(meta["settings"]["loss_mode"], "assistant")
            self.assertEqual(meta["step"], 3)
            with self.assertRaises(FileExistsError):
                lab.restore(sft, saved)
            with self.assertRaises(FileExistsError):
                lab.fit(saved, 3)
            bad = folder/"long.jsonl"
            bad.write_text(json.dumps(dict(pergunta="?"*300, resposta="ok")), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "contexto"):
                lab.sft_data(bad, folder/"bad", saved/"model")
            self.assertFalse((folder/"bad").exists())
