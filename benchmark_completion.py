#!/usr/bin/env python3
"""Compara continuações de texto puro em uma amostra fixa da validação."""
import argparse
import hashlib
import heapq
import json
import random
import statistics
from pathlib import Path

import numpy as np

from educational_numpy.checkpoint_v2 import load_model, resolve
from educational_numpy.completion_probes import _cut, _spans
from educational_numpy.data_v2 import DataV2
from educational_numpy.sampling import generate_utf8


# Comprimento integral do documento, sem BOS/EOS, e não o tamanho da referência.
BUCKETS = ("curto", "medio", "longo")


def bucket(size):
    return BUCKETS[0 if size <= 32 else 1 if size <= 96 else 2]


def select_cases(tok, ids, context, count, seed, reference_tokens=32):
    """Menores prioridades por faixa, em rodízio; guarda só O(count) casos."""
    pools = {name: [] for name in BUCKETS}
    seen = {name: set() for name in BUCKETS}
    bos, eos = (tok.SPECIAL[key] for key in ("<BOS>", "<EOS>"))
    for lo, hi in _spans(ids, bos, eos):
        name = bucket(hi - lo)
        pool = pools[name]
        priority = int.from_bytes(hashlib.blake2b(
            f"{seed}:{lo}".encode("ascii"), digest_size=8).digest(), "big")
        if len(pool) == count and priority >= -pool[0][0]:
            continue
        result = _cut(tok, ids[lo:hi], context, reference_tokens)
        if result is None:
            continue
        prefix_ids, suffix_ids = result
        prompt, reference = tok.decode(prefix_ids), tok.decode(suffix_ids)
        cli_ids = tok.encode(prompt, bos=True)
        if prompt in seen[name] or len(cli_ids) > context:
            continue
        case = {
            "id": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16],
            "bucket": name,
            "document_tokens": hi - lo,
            "reference_complete": len(prefix_ids) - 1 + len(suffix_ids) == hi - lo,
            "prompt": prompt,
            "reference": reference,
            "prompt_tokens": len(cli_ids),
            "prefix_retokenized": cli_ids != prefix_ids,
        }
        if len(pool) == count:
            old = heapq.heappop(pool)[2]["prompt"]
            seen[name].remove(old)
        heapq.heappush(pool, (-priority, lo, case))
        seen[name].add(prompt)
    queues = {name: sorted(pool, key=lambda entry: (-entry[0], entry[1]), reverse=True)
              for name, pool in pools.items()}
    cases, prompts = [], set()
    while len(cases) < count and any(queues.values()):
        for name in BUCKETS:
            while queues[name]:
                case = queues[name].pop()[2]
                if case["prompt"] not in prompts:
                    cases.append(case)
                    prompts.add(case["prompt"])
                    break
            if len(cases) == count:
                break
    return cases


def generate_case(model, tok, prompt, budget, early_eos, seed):
    # Exactly the same tokenizer, decoding function and greedy options as --prompt.
    finish = []
    ids = generate_utf8(model, tok, tok.encode(prompt, bos=True), budget,
                        seed=seed, on_finish=lambda why, trimmed: finish.append((why, trimmed)))
    reason, trimmed = finish[0]
    trigrams = list(zip(ids, ids[1:], ids[2:]))
    return {"completion": tok.decode(ids), "stop": reason, "generated_tokens": len(ids),
            "early_eos": reason == "eos" and len(ids) <= early_eos,
            "repeated_token_trigrams": len(trigrams) - len(set(trigrams)),
            "token_trigrams": len(trigrams), "unrendered_utf8_tokens": trimmed}


def summarize(results):
    lengths = [r["generated_tokens"] for r in results]
    return {"examples": len(lengths), "eos": sum(r["stop"] == "eos" for r in results),
            "early_eos": sum(r["early_eos"] for r in results),
            "token_budget": sum(r["stop"] == "token_budget" for r in results),
            "with_repeated_trigrams": sum(r["repeated_token_trigrams"] > 0 for r in results),
            "repeated_token_trigrams": sum(r["repeated_token_trigrams"] for r in results),
            "token_trigrams": sum(r["token_trigrams"] for r in results),
            "generated_tokens": {"min": min(lengths), "median": statistics.median(lengths),
                                 "max": max(lengths)}}


def checkpoint_context(path):
    # Read only the tiny config, not the weight arrays, before selecting shared prompts.
    if path.name == "weights.npz":
        config = json.loads(path.with_name("config.json").read_text(encoding="utf-8"))
    else:
        with np.load(path, allow_pickle=False) as checkpoint:
            config = json.loads(checkpoint["__metadata__"].tobytes())["config"]
    return int(config["context"])


def write_json(path, payload):
    # Exclusive creation: never overwrite a prior run or its blind key.
    with path.open("x", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-data", required=True, help="Pasta preparada com validação em texto puro")
    p.add_argument("--model", required=True, action="append", help="Checkpoint; repita para comparação")
    p.add_argument("--output", type=Path, required=True, help="Novo relatório JSON (sem identidade dos modelos)")
    p.add_argument("--seed", type=int, default=42, help="Semente da seleção")
    p.add_argument("--examples", type=int, default=30)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--early-eos-tokens", type=int, default=3, help="Conta EOS após no máximo N tokens gerados")
    a = p.parse_args()
    if len(a.model) not in (1, 2) or min(a.examples, a.max_new_tokens) < 1 or a.seed < 0 or a.early_eos_tokens < 0:
        p.error("Use 1 ou 2 modelos, contagens positivas, semente e limite EOS não negativos")
    key_path = a.output.with_suffix(".key.json")
    if a.output.exists() or key_path.exists():
        p.error("O relatório ou sua chave já existe; escolha outro --output")

    # Balance the prompt budget across both models, but don't keep two big NumPy models in RAM.
    paths = [resolve(entry) for entry in a.model]
    context = min(map(checkpoint_context, paths))
    data = DataV2(a.eval_data, context, sampling="packed")
    if data.manifest.get("format") == "chat_role_ids_v1":
        p.error("Este benchmark não aceita datasets de conversa")
    cases = select_cases(data.tok, data.arrays["val"], context, a.examples, a.seed)
    if not cases:
        p.error("Nenhum prefixo e referência elegíveis na validação")
    labels = list("AB"[:len(a.model)])
    # Keep blinding independent of the public selection seed. The key makes the run auditable.
    random.SystemRandom().shuffle(labels)
    summaries, key = {}, {}
    for label, entry in zip(labels, paths):
        model, tok, meta, path = load_model(entry)
        identity = meta["data"]
        if identity["tokenizer_sha256"] != data.identity["tokenizer_sha256"]:
            p.error("Datasets e modelos devem usar exatamente o mesmo tokenizer")
        if identity.get("train") == data.identity["val"]:
            p.error("A validação é idêntica ao binário de treino de um dos modelos; "
                    "use textos inéditos para ambos")
        results = []
        for case in cases:
            result = generate_case(model, tok, case["prompt"], a.max_new_tokens, a.early_eos_tokens, a.seed)
            case.setdefault("models", {})[label] = result
            results.append(result)
        summaries[label] = summarize(results)
        key[label] = {"checkpoint": str(path), "step": meta.get("step"),
                      "same_train_split": identity.get("train") == data.identity["train"]
                      if "train" in identity else None,
                      "same_validation_split": identity.get("val") == data.identity["val"]
                      if "val" in identity else None}
        del model, tok
    for case in cases:
        case["models"] = dict(sorted(case["models"].items()))
    report = {
        "version": 1, "selection_seed": a.seed, "requested_examples": a.examples,
        "validation_sha256": data.identity["val"], "tokenizer_sha256": data.identity["tokenizer_sha256"],
        "prompt_context": context, "decoding": "greedy", "max_new_tokens": a.max_new_tokens,
        "early_eos_at_most_tokens": a.early_eos_tokens,
        "counts_by_document_length": {name: sum(c["bucket"] == name for c in cases) for name in BUCKETS},
        "note": "EOS curto e repetição são sinais mecânicos, não notas de qualidade. "
                "Julgue pertinência e fluência manualmente, sem abrir a chave até terminar. "
                "Confirme que a validação não contém dados de treino de nenhum modelo.",
        "summary": dict(sorted(summaries.items())), "cases": cases,
    }
    write_json(a.output, report)
    write_json(key_path, dict(sorted(key.items())))
    print(f"{len(cases)}/{a.examples} exemplos. Relatório: {a.output}. Chave separada: {key_path}.")


if __name__ == "__main__":
    main()
