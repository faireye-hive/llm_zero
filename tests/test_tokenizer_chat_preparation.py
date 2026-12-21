import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from prepare_chat_dataset import conversations
from tokenizer_v4 import HybridTokenizerV4


class JSONLPreparationTests(unittest.TestCase):
    def test_tokenizer_benchmark_reads_only_jsonl_text(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            tokenizer = d / "tokenizer.json"
            HybridTokenizerV4().save(tokenizer)
            dataset = d / "sample.jsonl"
            texts = [" Olá!\r\nTudo bem? ", "Vamos ao café."]
            dataset.write_text("".join(json.dumps({
                "source_id": f"metadata-{i}", "text": value,
            }) + "\n" for i, value in enumerate(texts)), encoding="utf-8")
            argv = [sys.executable, "tokenizer_v4.py", "benchmark",
                    str(dataset), "--model", str(tokenizer)]
            result = subprocess.check_output([*argv, "--input-format", "jsonl"],
                                             cwd=root, text=True)
            stats = json.loads(result)
            self.assertEqual(stats["documents"], 2)
            self.assertEqual(stats["bytes"], sum(len(s.encode("utf-8")) for s in texts))
            self.assertTrue(stats["exact_roundtrip"])
            legacy = json.loads(subprocess.check_output(argv, cwd=root, text=True))
            self.assertEqual(legacy["bytes"], dataset.stat().st_size)

    def test_assistant_messages_need_text_without_stripping_valid_content(self):
        with tempfile.TemporaryDirectory() as directory:
            test_file = Path(directory)/"chat.jsonl"
            for content in ("", " \n\t", " \u00a0"):
                with self.subTest(content=content):
                    test_file.write_text("\n"+json.dumps({"messages": [
                        {"role": "user", "content": "Pode responder?"},
                        {"role": "assistant", "content": content},
                    ]}), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "linha 2.*assistant.*vazio"):
                        list(conversations(test_file))
            good = "  Sim!\n"
            test_file.write_text(json.dumps({"messages": [
                {"role": "user", "content": "Pode responder?"},
                {"role": "assistant", "content": good},
            ]}), encoding="utf-8")
            self.assertEqual(list(conversations(test_file))[0][-1]["content"], good)
