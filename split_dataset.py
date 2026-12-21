"""Divide TXT UTF-8 por documento (uma linha), sem reescrever o texto.

O agrupamento normalizado separa *famílias* antes da tokenização, para que
variações de caixa, espaçamento e composição Unicode não vazem para validação.
Não detecta paráfrases. --deduplicate mantém a primeira grafia de cada família;
sem essa opção, todas as variantes e repetições são preservadas no mesmo lado.
--group-by exact reproduz o particionamento antigo (sem --deduplicate).
"""
import argparse
from contextlib import closing, nullcontext
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import unicodedata


def document_key(line, group_by="normalized"):
    """Chave de comparação, nunca o conteúdo gravado/entregue ao tokenizador."""
    text = line.rstrip("\r\n")
    if group_by == "exact":
        return text
    if group_by != "normalized":
        raise ValueError("group_by deve ser normalized ou exact")
    # Mantém acentos e pontuação; 'avó' não é 'avô' e '?' não é '!'.
    text = unicodedata.normalize("NFC", text.removeprefix("\ufeff")).casefold()
    text = " ".join(text.split())
    return re.sub(r" (?=[.,;:!?…])", "", text)


def open_document_index(path):
    """Índice temporário em disco. Não guarda o texto dos documentos."""
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY) WITHOUT ROWID")
    return db


def indexed_digest(key):
    return hashlib.sha256(key.encode("utf-8")).digest()


def split(source, output, fraction=.1, seed=42, *, group_by="normalized", deduplicate=False):
    if not 0 < fraction < 1:
        raise ValueError("val-fraction deve estar entre 0 e 1")
    if group_by not in ("normalized", "exact"):
        raise ValueError("group_by deve ser normalized ou exact")
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError(f"Use uma nova pasta: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "val": 0}
    input_documents = removed = 0
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "split"
        stage.mkdir()
        # O agrupamento por si só não precisa de índice nem de um set na RAM.
        index = closing(open_document_index(Path(tmp)/"groups.db")) if deduplicate else nullcontext()
        with index as db, open(source, encoding="utf-8", newline="") as f, \
             open(stage/"train.txt", "w", encoding="utf-8", newline="") as tr, \
             open(stage/"val.txt", "w", encoding="utf-8", newline="") as va:
            for line in f:
                if not line.strip():
                    continue
                input_documents += 1
                key = document_key(line, group_by)
                if db is not None:
                    cursor = db.execute("INSERT OR IGNORE INTO seen VALUES (?)", (indexed_digest(key),))
                    if not cursor.rowcount:
                        removed += 1
                        continue
                salted = f"{seed}:".encode() + key.encode("utf-8")
                n = int.from_bytes(hashlib.blake2b(salted, digest_size=8).digest(), "big")
                which = "val" if n/2**64 < fraction else "train"
                (va if which == "val" else tr).write(line)
                counts[which] += 1
        if not all(counts.values()):
            raise ValueError("Split vazio: use mais documentos únicos ou ajuste seed/fraction")
        report = {"seed": seed, "val_fraction": fraction, "documents": counts,
                  "group_by": group_by, "deduplicate": deduplicate,
                  "input_documents": input_documents, "duplicates_removed": removed}
        (stage/"split.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.rename(stage, out)
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("--output", required=True)
    p.add_argument("--val-fraction", type=float, default=.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--group-by", choices=("normalized","exact"), default="normalized",
                   help="Chave usada apenas na separação (padrão: normalized)")
    p.add_argument("--deduplicate", action="store_true",
                   help="Manter só a primeira ocorrência por chave; padrão preserva todas as linhas")
    a = p.parse_args()
    print(split(a.input, a.output, a.val_fraction, a.seed, group_by=a.group_by, deduplicate=a.deduplicate))
