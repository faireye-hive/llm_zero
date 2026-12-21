"""Off-cadence final reporting must not change resume's stopping decisions."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np


class ResumeCadenceTests(unittest.TestCase):
    def test_resume_off_cadence_preserves_scheduled_early_stopping(self):
        root = Path(__file__).resolve().parents[1]
        env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}

        def run(*args):
            r = subprocess.run(
                [sys.executable, *map(str, args)],
                cwd=root, env=env, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)

        def validations(path):
            events = map(json.loads, (path / "metrics.jsonl").read_text(encoding="utf-8").splitlines())
            return [event for event in events if event["event"] == "validation"]

        def metadata(path):
            with np.load(path, allow_pickle=False) as arrays:
                return json.loads(arrays["__metadata__"].tobytes())

        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            train, val = path / "train.txt", path / "val.txt"
            train.write_text("O cachorro bebe água.\nO gato dorme na sala.\n"*4, encoding="utf-8")
            val.write_text("O cachorro bebe leite.\nO gato dorme na rua.\n", encoding="utf-8")
            tok, data = path / "tok.json", path / "data"
            run("tokenizer_v4.py", "train", train, "--output", tok, "--vocab-size", 270)
            run("prepare_dataset.py", "--train", train, "--val", val, "--tokenizer", tok, "--output", data)
            common = [
                "--dim", 8, "--layers", 1, "--heads", 2, "--hidden-dim", 16,
                "--context", 8, "--batch-size", 2, "--eval-every", 4,
                "--patience", 2, "--keep-every", 2, "--save-every", 99,
            ]
            for version in (2, 3, 4):
                with self.subTest(version=version):
                    # Fix the loss plateau reproducibly: a negligible FP32
                    # update in V2; exactly one update, then zero LR in V3/V4.
                    if version == 2:
                        opts = ["--lr", "1e-20"]
                        expected_stop = 8
                    else:
                        opts = [
                            "--schedule-steps", 1, "--warmup-steps", 0, "--min-lr", 0,
                            "--dropout", 0, "--generate-every", 0,
                        ]
                        expected_stop = 12
                    if version == 4:
                        opts += ["--mdl-mode", "none"]
                    base = ["-m", f"educational_numpy.train_v{version}", "--data", data]
                    continuous, split = path / f"whole{version}", path / f"split{version}"
                    run(*base, *common, *opts, "--steps", 16, "--output", continuous)
                    run(*base, *common, *opts, "--steps", 2, "--output", split)
                    initial, terminal = validations(split)
                    self.assertFalse(initial["report_only"])
                    self.assertEqual(terminal["step"], 2)
                    self.assertTrue(terminal["report_only"])
                    self.assertFalse(terminal["improved"])
                    self.assertEqual(terminal["stale"], 0)
                    self.assertEqual(terminal["best_val"], initial["all_loss"])
                    if version != 2:
                        self.assertLess(terminal["all_loss"], initial["all_loss"])
                    self.assertEqual(metadata(split / "best.npz")["step"], 0)
                    self.assertEqual(metadata(split / "last.npz")["step"], 2)
                    self.assertEqual(metadata(split / "step-00000002.npz")["step"], 2)

                    run(*base, "--resume", "--steps", 16, "--output", split, "--keep-every", 2)
                    a, b = validations(continuous), validations(split)
                    self.assertEqual(a[-1]["step"], expected_stop)
                    self.assertEqual(a, [event for event in b if not event["report_only"]])
                    for name in ("last.npz", "best.npz", f"step-{expected_stop:08d}.npz"):
                        with (np.load(continuous / name, allow_pickle=False) as expected,
                              np.load(split / name, allow_pickle=False) as actual):
                            self.assertEqual(set(expected.files), set(actual.files))
                            for key in expected.files:
                                np.testing.assert_array_equal(expected[key], actual[key], err_msg=key)


if __name__ == "__main__":
    unittest.main()
