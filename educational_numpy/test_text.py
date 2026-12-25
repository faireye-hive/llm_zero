"""Teste final de texto com arquivo externo e auditoria de cópias literais."""
import argparse
from copy import copy
import json
from pathlib import Path
import unicodedata

import numpy as np

from .checkpoint_v2 import load_model
from .completion_probes import _spans, heldout_completions
from .data_v2 import BOS, EOS, DataV2
from .sampling import generate_utf8
from .training_v3 import evaluate_v3


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def encode_test(path, tok):
    keys, ids = set(), []
    with Path(path).open(encoding="utf-8", newline="") as source:
        for line in source:
            key = normalize(line)
            if not key:
                continue
            if key in keys:
                raise ValueError("Documento repetido no teste externo")
            keys.add(key)
            ids.extend(tok.encode(line, bos=True, eos=True))
    if not keys:
        raise ValueError("Teste externo vazio")
    return keys, np.asarray(ids, dtype="<u4")


def audit(data, keys, generated):
    """Indexa somente os casos de teste, percorrendo os conjuntos originais."""
    copies = set()
    for split in ("train", "val"):
        stream = data.arrays[split]
        for lo, hi in _spans(stream, BOS, EOS):
            text = normalize(data.tok.decode(stream[lo:hi]))
            if text in keys:
                raise ValueError(f"Teste externo contém documento já presente em {split}")
            if split == "train" and text in generated:
                copies.add(text)
    return copies


def evaluate(model, data, path, batch_size, examples, budget):
    if data.manifest.get("format") == "chat_role_ids_v1":
        raise ValueError("Use somente pré-treino de texto")
    tok = data.tok
    keys, ids = encode_test(path, tok)
    generated = []
    for prompt, _ in heldout_completions(tok, ids, model.cfg.context, examples):
        output = generate_utf8(model, tok, prompt, budget, temperature=0.)
        if tok.decode(output).strip():
            generated.append(normalize(tok.decode(prompt + output)))
    copies = audit(data, keys, set(generated))
    test = copy(data)
    test.arrays = {**data.arrays, "val": ids}
    test.packed_eval = "once"
    test.packed_document_isolation = True
    metrics = evaluate_v3(model, test, batch_size, 0, 42)
    return {"test_documents": len(keys), "nonempty_generations": len(generated),
            "generated_train_document_matches": sum(t in copies for t in generated),
            "metrics": metrics}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--test", required=True, help="TXT independente, um documento por linha")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--examples", type=int, default=30)
    p.add_argument("--max-new-tokens", type=int, default=32)
    a = p.parse_args()
    if min(a.batch_size, a.max_new_tokens) <= 0 or a.examples < 0:
        p.error("Contagens inválidas")
    model, _, meta, _ = load_model(a.model)
    data = DataV2(a.data, model.cfg.context, packed_eval="once", packed_document_isolation=True)
    if data.identity != meta["data"]:
        p.error("Informe o checkpoint de treino e seus dados originais, incluindo validação")
    report = evaluate(model, data, a.test, a.batch_size, a.examples, a.max_new_tokens)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
