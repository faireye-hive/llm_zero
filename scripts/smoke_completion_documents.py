"""Exercise JSONL documents -> NumPy V4 -> fixed completion reports."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env, check=True)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        corpus = p / "corpus.jsonl"
        rows = []
        for i in range(90):
            rows.append({
                "source_id": f"doc-{i}",
                "text": f"No caderno {i}, Marina anotou a hora da chegada.\n"
                        "Depois abriu a janela para ouvir a chuva e preparar o café.",
            })
            rows.append({
                "source_id": f"doc-{i}",
                "text": f"O desenho {i} ficou sobre a mesa. O papel ainda estava úmido.",
            })
        rows.append({"text": "O ônibus saiu cedo. A praça ainda estava vazia."})
        corpus.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        split = p / "split"
        run("split_dataset.py", corpus, "--input-format", "jsonl", "--output", split,
            "--deduplicate", "--val-fraction", ".4")
        train, val = (split / f"{part}.jsonl" for part in ("train", "val"))
        grouped = []
        for path in (train, val):
            grouped.append({row["source_id"] for line in path.read_text(encoding="utf-8").splitlines()
                            if "source_id" in (row := json.loads(line))})
        assert grouped[0] and grouped[1] and not grouped[0].intersection(grouped[1])
        tok = p / "tokenizer.json"
        run("tokenizer_v4.py", "train", train, "--input-format", "jsonl", "--output", tok,
            "--vocab-size", "300")
        data, checkpoints = p / "tokens", p / "run"
        run("prepare_dataset.py", "--input-format", "jsonl", "--train", train, "--val", val,
            "--tokenizer", tok, "--output", data)
        run("-m", "educational_numpy.train_v4", "--data", data, "--output", checkpoints,
            "--context", "48", "--dim", "16", "--heads", "2", "--layers", "1", "--hidden-dim", "32",
            "--steps", "2", "--batch-size", "2", "--eval-batches", "2", "--eval-every", "1",
            "--save-every", "1", "--keep-every", "1", "--generate-every", "0", "--mdl-mode", "none")
        older, newer = checkpoints / "step-00000001.npz", checkpoints / "last.npz"
        report = p / "benchmark.json"
        run("benchmark_completion.py", "--eval-data", data, "--model", older, "--model", newer,
            "--output", report, "--seed", "42", "--examples", "30", "--max-new-tokens", "4")
        result = json.loads(report.read_text(encoding="utf-8"))
        key = json.loads(report.with_suffix(".key.json").read_text(encoding="utf-8"))
        assert len(result["cases"]) == 30
        assert len({case["id"] for case in result["cases"]}) == 30
        assert all(set(case["models"]) == {"A", "B"} for case in result["cases"])
        assert {entry["step"] for entry in key.values()} == {1, 2}
        print("SMOKE OK: preparação JSONL, treino NumPy V4 e comparação de dois checkpoints.")


if __name__ == "__main__":
    main()
