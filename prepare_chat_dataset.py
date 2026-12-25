#!/usr/bin/env python3
"""Prepare JSONL messages for LLM Modular V1 (no PyTorch required).

Format: {"messages": [{"role": "user", "content": "..."},
                       {"role": "assistant", "content": "..."}]}
The trainer selects the loss mask. In conversation mode each reply ends with an EOS target.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from tokenizer_v4 import HybridTokenizerV4
from prepare_dataset import sha256
from split_dataset import document_key

ROLE_IDS = {"system": "<SYSTEM>", "user": "<USER>", "assistant": "<ASSISTANT>"}


def conversations(source):
    with open(source, encoding="utf-8-sig") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                msgs = obj["messages"]
                if not isinstance(msgs, list) or not msgs:
                    raise ValueError("messages deve ser uma lista não vazia")
                expected = "user"
                for i, msg in enumerate(msgs):
                    role, content = msg["role"], msg["content"]
                    if not isinstance(content, str):
                        raise ValueError("content deve ser texto")
                    if role == "system" and i == 0:
                        continue
                    if role != expected:
                        raise ValueError(f"esperado {expected}, recebido {role}")
                    if role == "assistant" and not content.strip():
                        raise ValueError("content de assistant não pode ser vazio ou apenas espaços")
                    expected = "assistant" if role == "user" else "user"
                if msgs[-1]["role"] != "assistant":
                    raise ValueError("a conversa deve terminar com assistant")
                yield msgs
            except (ValueError, KeyError, TypeError) as e:
                raise ValueError(f"{source}: linha {lineno}: {e}") from e


def split(source, train, val, fraction, seed, *, group_by="normalized"):
    """Agrupa pela primeira pergunta sem modificar o texto do exemplo."""
    if group_by not in ("normalized", "exact"):
        raise ValueError("Use --group-by normalized ou exact")
    counts = {"train": 0, "val": 0}
    with train.open("w", encoding="utf-8") as tr, val.open("w", encoding="utf-8") as va:
        for msgs in conversations(source):
            first_question = next(m["content"] for m in msgs if m["role"] == "user")
            if group_by == "normalized":
                first_question = document_key(first_question)
            key = str(seed).encode() + b"\0" + first_question.encode("utf-8")
            h = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")
            name = "val" if h / 2**64 < fraction else "train"
            (va if name == "val" else tr).write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
            counts[name] += 1
    if not all(counts.values()):
        raise ValueError("Split vazio. Use mais conversas ou ajuste --val-fraction/--seed.")
    return counts


def texts(path):
    for msgs in conversations(path):
        for msg in msgs:
            yield msg["content"]


def encode_conversation(tok, msgs):
    ids = [tok.SPECIAL["<BOS>"]]
    for msg in msgs:
        ids.append(tok.SPECIAL[ROLE_IDS[msg["role"]]])
        content_ids = tok.encode(msg["content"])
        if tok.decode(content_ids) != msg["content"]:
            raise ValueError("Reconstrução do conteúdo falhou")
        ids.extend(content_ids)
    ids.append(tok.SPECIAL["<EOS>"])
    return ids


def encode_file(tok, source, dest):
    total = docs = text_bytes = 0
    with dest.open("wb") as f:
        for msgs in conversations(source):
            ids = encode_conversation(tok, msgs)
            np.asarray(ids, dtype="<u4").tofile(f)
            total += len(ids)
            docs += 1
            text_bytes += sum(len(m["content"].encode("utf-8")) for m in msgs)
    return {
        "documents": docs,
        "tokens": total,
        "text_bytes": text_bytes,
        "sha256": sha256(dest),
        "source_sha256": sha256(source),
    }


def prepare(source, output, vocab_size=4096, min_freq=2, val_fraction=.1,
            seed=42, existing_tokenizer=None, keep_splits=False, *,
            group_by="normalized", turn_end="each"):
    if turn_end not in ("each", "final"):
        raise ValueError("Use --turn-end each ou final")
    if not 0 < val_fraction < 1:
        raise ValueError("--val-fraction deve estar entre 0 e 1")
    if vocab_size < 262 or min_freq < 1:
        raise ValueError("vocab_size >= 262 e min_freq >= 1")
    src, out = Path(source).resolve(), Path(output).resolve()
    if out.exists():
        raise FileExistsError(f"Use uma pasta nova: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    source_hash = sha256(src)
    with tempfile.TemporaryDirectory(dir=out.parent) as d:
        tmp = Path(d)
        train, val = tmp / "train.jsonl", tmp / "val.jsonl"
        counts = split(src, train, val, val_fraction, seed, group_by=group_by)
        stage = tmp / "prepared"
        stage.mkdir()
        tok = HybridTokenizerV4()
        tokenfile = stage / "tokenizer_v4.json"
        if existing_tokenizer:
            # Preserve exact JSON bytes for existing checkpoints.
            shutil.copyfile(existing_tokenizer, tokenfile)
            tok.load(tokenfile)
        else:
            tok.train(texts(train), vocab_size=vocab_size, min_freq=min_freq)
            tok.save(tokenfile)
        manifest = {
            "version": 1,
            "dtype": "<u4",
            "vocab_size": tok.vocab_size,
            "tokenizer_sha256": sha256(tokenfile),
            "document_policy": "JSONL conversation; BOS, role IDs, exact message content, EOS",
            "format": "chat_role_ids_v1",
            "turn_end": turn_end,
            "training_objective": "causal language modeling with trainer-selected loss mask",
            "source_sha256": source_hash,
            "split": {"seed": seed, "val_fraction": val_fraction, "group": f"{group_by} first user message", "counts": counts},
        }
        for name, path in (("train", train), ("val", val)):
            manifest[name] = encode_file(tok, path, stage / (name + ".bin"))
            if keep_splits:
                shutil.copyfile(path, stage / (name + ".jsonl"))
        (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.rename(stage, out)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", help="arquivo JSONL (também aceita extensão .txt)")
    p.add_argument("--output", required=True, help="pasta nova para os tokens")
    p.add_argument("--vocab-size", type=int, default=4096)
    p.add_argument("--min-freq", type=int, default=2)
    p.add_argument("--val-fraction", type=float, default=.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--existing-tokenizer", help="reutiliza vocabulário congelado em vez de treiná-lo")
    p.add_argument("--keep-splits", action="store_true", help="guarda train.jsonl e val.jsonl para auditoria")
    p.add_argument("--group-by", choices=("normalized", "exact"), default="normalized",
                   help="Chave da primeira pergunta. exact reproduz a divisão antiga")
    p.add_argument("--turn-end", choices=("each", "final"), default="each",
                   help="Alvo EOS em cada resposta ou somente na última (legado)")
    a = p.parse_args()
    prepare(a.source, a.output, a.vocab_size, a.min_freq, a.val_fraction,
            a.seed, a.existing_tokenizer, a.keep_splits, group_by=a.group_by, turn_end=a.turn_end)


if __name__ == "__main__":
    main()
