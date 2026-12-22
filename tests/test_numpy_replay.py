"""Smoke do roteiro público com dados sintéticos e retomada determinística."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from educational_numpy.data_v2 import BOS, EOS, USER, ASSISTANT, PAD, pad_conversations
from educational_numpy.train_replay import prepare


class ReplayTests(unittest.TestCase):
    def test_masks_exact_and_deterministic(self):
        class Raw:
            def sample(self, split, count, rng):
                x = np.array([[BOS, 66, EOS, BOS, 67]])
                y = np.array([[66, EOS, BOS, 67, EOS]])
                return x, y, y != BOS, np.zeros_like(y, bool)

        class Chat:
            def sample(self, split, count, rng):
                return pad_conversations([[BOS, USER, 97, ASSISTANT, 98, EOS]] * count)

        previous = None
        for target in (10, 8, 5):
            x, y, keep, _ = prepare(Raw(), Chat(), 42, 1, 10, target)
            self.assertEqual(keep.sum(), 10)
            self.assertEqual((keep & (x[:, :1] == BOS) &
                              (x[:, 1:2] == USER)).sum(), target)
            self.assertFalse(np.any(keep & np.isin(y, [BOS, PAD, USER, ASSISTANT, 97])))
            if previous is not None:
                np.testing.assert_array_equal(x, previous)
            previous = x
            for a, b in zip((x, y, keep), prepare(Raw(), Chat(), 42, 1, 10, target)):
                np.testing.assert_array_equal(a, b)

    def test_cli_resume_matches_continuous(self):
        root = Path(__file__).resolve().parents[1]
        env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}

        def run(*args, ok=True):
            r = subprocess.run([sys.executable, *map(str, args)], cwd=root,
                               env=env, text=True, capture_output=True, timeout=30)
            if ok:
                self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            else:
                self.assertNotEqual(r.returncode, 0, r.stdout)
            return r

        with TemporaryDirectory() as tmp:
            t = Path(tmp)
            train, val = t/"train.txt", t/"val.txt"
            train.write_text("O gato corre.\nO cão dorme.\n"*4, encoding="utf-8")
            val.write_text("O cão corre.\n", encoding="utf-8")
            tok, raw, chats = t/"tok.json", t/"raw", t/"chat"
            run("tokenizer_v4.py", "train", train, "--output", tok, "--vocab-size", 270)
            run("prepare_dataset.py", "--train", train, "--val", val,
                "--tokenizer", tok, "--output", raw)
            j = t/"chat.jsonl"
            j.write_text("".join(json.dumps({"messages": [
                {"role":"user", "content":f"Q{i}?"},
                {"role":"assistant", "content":"Sim."}]})+"\n" for i in range(20)), encoding="utf-8")
            run("prepare_chat_dataset.py", j, "--existing-tokenizer", tok,
                "--output", chats, "--val-fraction", ".5")
            pre = t/"pre"
            run("-m", "educational_numpy.train_v4", "--data", raw, "--output", pre,
                "--dim", 8, "--layers", 1, "--heads", 2, "--hidden-dim", 16,
                "--context", 16, "--steps", 2, "--warmup-steps", 0,
                "--mdl-mode", "none", "--generate-every", 0, "--packed-document-isolation")
            base = ["-m", "educational_numpy.train_replay", "--raw", raw, "--chat", chats,
                    "--targets-per-step", 10, "--eval-batches", 1, "--warmup-steps", 1]
            whole, part = t/"whole", t/"part"
            run(*base, "--init-from", pre/"last.npz", "--steps", 6, "--output", whole)
            run(*base, "--init-from", pre/"last.npz", "--steps", 3, "--schedule-steps", 6,
                "--output", part)
            run(*base, "--resume", "--steps", 6, "--output", part)
            with np.load(whole/"last.npz", allow_pickle=False) as a, np.load(part/"last.npz", allow_pickle=False) as b:
                self.assertEqual(set(a.files),set(b.files))
                for name in a.files:
                    np.testing.assert_array_equal(a[name], b[name], err_msg=name)
            run(*base, "--resume", "--steps", 7, "--output", part, "--chat-percent", 80, ok=False)
            run("chat.py", "--model", part/"last.npz", "--chat", "Q?", "--max-new-tokens", 2)


if __name__ == "__main__":
    unittest.main()
