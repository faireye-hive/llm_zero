"""Compara checkpoints NumPy sobre os mesmos dados, sem atualizar pesos."""
import argparse
import json
from pathlib import Path

from prepare_dataset import sha256
from split_dataset import document_key
from .checkpoint_v2 import load_model
from .data_v2 import DataV2, USER, ASSISTANT
from .lab import grade
from .training_v3 import evaluate_v3


def read_cases(path):
    cases = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Esperado objeto na linha {line_no}")
            kind, queries, expected = (row.get(k) for k in ("tipo", "pergunta", "resposta"))
            if isinstance(queries, str):
                queries = [queries]
            if (kind not in ("perguntas", "chat", "codigo", "raciocinio")
                    or not isinstance(queries, list) or not queries
                    or not all(isinstance(q, str) and q.strip() for q in queries)
                    or not isinstance(expected, str) or not expected.strip()):
                raise ValueError(f"Caso inválido na linha {line_no}")
            cases.append((kind, queries, expected))
    if not cases:
        raise ValueError("Arquivo de casos vazio")
    return cases


def check_cases(chat, cases):
    """Evita reutilizar perguntas da base de chat em um teste externo."""
    keys = {document_key(queries[0]) for _, queries, _ in cases}
    for split in ("train", "val"):
        for i in range(chat.count(split)):
            ids = chat.sequence(split, i).tolist()
            first = ids[ids.index(USER)+1:ids.index(ASSISTANT)]
            if document_key(chat.tok.decode(first)) in keys:
                raise ValueError(f"Pergunta de teste já presente no chat ({split})")


def skills(model, tok, cases, budget):
    groups = {}
    for kind, queries, expected in cases:
        result = grade(model, tok, queries, expected, kind, budget)
        scores = groups.setdefault(kind, {"cases": 0})
        scores["cases"] += 1
        for key in ("exact", "correct_final", "syntax_ok"):
            if key in result:
                scores[key] = scores.get(key, 0) + int(result[key])
        if kind == "chat":
            scores["full_history"] = scores.get("full_history", 0) + int(
                result["kept_turns"] == len(queries)-1)
    return groups


def compare(models, *, text_data=None, chat_data=None, cases=None, batch_size=4,
            batches=32, seed=42, budget=64):
    if not models or not any((text_data, chat_data, cases)):
        raise ValueError("Informe checkpoints e pelo menos uma fonte de avaliação")
    if min(batch_size, budget) < 1 or min(batches, seed) < 0:
        raise ValueError("Revise batch-size, batches, seed e max-new-tokens")
    questions = read_cases(cases) if cases else []
    report = {"seed": seed, "batch_size": batch_size, "batches": batches,
              "max_new_tokens": budget, "models": [], "datasets": {}}
    if cases:
        report["cases_sha256"] = sha256(cases)
    datasets, baseline = {}, {}
    for path in models:
        model, tok, meta, resolved = load_model(path)
        identity = meta["data"]["tokenizer_sha256"]
        if not report["models"]:
            report.update(context=model.cfg.context, tokenizer_sha256=identity)
            if text_data:
                datasets["text"] = DataV2(text_data, model.cfg.context, packed_eval="once",
                                          packed_document_isolation=True)
            if chat_data:
                datasets["chat"] = DataV2(chat_data, model.cfg.context, sampling="conversation")
            for name, data in datasets.items():
                if data.identity["tokenizer_sha256"] != identity:
                    raise ValueError(f"Tokenizer incompatível em {name}")
                report["datasets"][name] = data.identity
            if questions and chat_data:
                check_cases(datasets["chat"], questions)
        if model.cfg.context != report["context"] or identity != report["tokenizer_sha256"]:
            raise ValueError("Compare checkpoints com o mesmo contexto e tokenizer")
        entry = {"checkpoint": str(resolved), "step": meta.get("step")}
        for name, data in datasets.items():
            prefix = "assistant" if name == "chat" else "all"
            scores = {}
            for split in ("train", "val"):
                stats = evaluate_v3(model, data, batch_size, batches, seed, split=split)
                scores[split] = {k: stats[prefix+"_"+k] for k in
                                 ("loss", "accuracy", "perplexity", "tokens", "bits_per_byte")}
            val = scores["val"]["loss"]
            scores["loss_gap"] = val - scores["train"]["loss"]
            scores["delta_val_loss"] = val - baseline.setdefault(name, val)
            entry[name] = scores
        if questions:
            entry["skills"] = skills(model, tok, questions, budget)
        report["models"].append(entry)
        del model
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", help="Primeiro checkpoint é a referência")
    p.add_argument("--text-data", help="Pré-treino isolado com avaliação once")
    p.add_argument("--chat-data", help="Conversas com métricas do assistente")
    p.add_argument("--cases", help="JSONL de testes externos por habilidade")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--batches", type=int, default=32, help="Por partição. 0 percorre tudo")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-new-tokens", dest="budget", type=int, default=64)
    try:
        print(json.dumps(compare(**vars(p.parse_args())), indent=2, ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
