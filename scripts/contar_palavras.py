#!/usr/bin/env python3
"""Conta palavras, não tokens, em linhas TXT ou registros JSONL com campo text."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
import unicodedata


CONNECTORS = "'’ʼ-‐‑"
NORMALIZE_CONNECTORS = str.maketrans({"’": "'", "ʼ": "'", "‐": "-", "‑": "-"})


def word_spans(text):
    """Yield (normalized_key, start, end) for words in NFC-normalized text."""
    i = 0
    while i < len(text):
        if not text[i].isalnum():
            i += 1
            continue
        start = i
        numeric = text[i].isnumeric()
        i += 1
        while i < len(text):
            c = text[i]
            if c.isalnum():
                numeric = numeric or c.isnumeric()
            elif c in CONNECTORS and i + 1 < len(text) and text[i + 1].isalnum():
                pass
            elif not unicodedata.category(c).startswith("M"):
                break
            i += 1
        if not numeric:
            word = text[start:i].translate(NORMALIZE_CONNECTORS).casefold()
            yield unicodedata.normalize("NFC", word), start, i


@dataclass
class WordCount:
    hits: int = 0
    lines: int = 0
    last_line: int = 0
    examples: list = field(default_factory=list)


def example(text, start, end, width=116):
    width = max(width, end - start)
    left = max(0, start - (width - (end - start)) // 2)
    right = min(len(text), left + width)
    left = max(0, right - width)
    piece = " ".join(text[left:right].split())
    return ("…" if left else "") + piece + ("…" if right < len(text) else "")


def records(path, fmt):
    with path.open(encoding="utf-8-sig") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            if fmt == "jsonl":
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as err:
                    raise ValueError(f"linha {lineno}: JSON inválido ({err.msg})") from err
                if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                    raise ValueError(f"linha {lineno}: esperado objeto com campo \"text\" textual")
                line = row["text"]
            yield lineno, unicodedata.normalize("NFC", line.rstrip("\r\n"))


def count_words(path, fmt, n_examples):
    counts = defaultdict(WordCount)
    total = 0
    for lineno, text in records(path, fmt):
        for word, a, b in word_spans(text):
            total += 1
            entry = counts[word]
            entry.hits += 1
            if entry.last_line != lineno:
                entry.last_line = lineno
                entry.lines += 1
                if len(entry.examples) < n_examples:
                    entry.examples.append((lineno, example(text, a, b)))
    return counts, total


def export_tsv(path, groups, examples):
    # Do not overwrite an existing file, including the input corpus.
    with path.open("x", encoding="utf-8", newline="") as fh:
        out = csv.writer(fh, delimiter="\t", lineterminator="\n")
        header = ["ocorrencias", "palavra", "linhas_distintas"]
        for n in range(1, examples + 1):
            header.extend((f"linha_{n}", f"exemplo_{n}"))
        out.writerow(header)
        for n, group in sorted(groups.items()):
            for word, entry in sorted(group):
                row = [n, word, entry.lines]
                for lineno, context in entry.examples:
                    # Treat corpus snippets as plain text in spreadsheet apps.
                    if context.startswith(("=", "+", "-", "@")):
                        context = "'" + context
                    row.extend((lineno, context))
                row.extend([""] * 2 * (examples - len(entry.examples)))
                out.writerow(row)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, epilog=(
        "Exemplo: python contar_palavras.py \"dataset/split/train.txt\" "
        "--min-count 1 --max-count 4 --tsv raras.tsv"))
    cli.add_argument("arquivo", type=Path, help="arquivo de treino em UTF-8 (aceita caminhos com espaços)")
    cli.add_argument("--format", choices=("txt", "jsonl"), default=None,
                     help="padrão: JSONL pela extensão .jsonl; TXT nos demais arquivos")
    cli.add_argument("--min-count", type=int, default=1, help="menor frequência incluída (padrão: 1)")
    cli.add_argument("--max-count", type=int, default=4, help="maior frequência incluída (padrão: 4; 0 = sem limite)")
    cli.add_argument("--examples", type=int, default=1, metavar="N",
                     help="exemplos em linhas distintas por palavra (padrão: 1; 0 não copia trechos; máximo: 10)")
    cli.add_argument("--limit-per-group", type=int, default=0, metavar="N",
                     help="limita a listagem no terminal; TSV sempre inclui todas as palavras filtradas")
    cli.add_argument("--summary-only", action="store_true", help="mostra só os totais; não imprime palavras/trechos")
    cli.add_argument("--tsv", type=Path, metavar="SAÍDA", help="exporta o relatório completo sem sobrescrever arquivos")
    args = cli.parse_args(argv)
    if args.min_count < 1 or args.max_count < 0 or (args.max_count and args.min_count > args.max_count):
        cli.error("--min-count deve ser positivo e --max-count deve ser 0 ou pelo menos --min-count")
    if not 0 <= args.examples <= 10 or args.limit_per_group < 0:
        cli.error("--examples deve estar entre 0 e 10 e --limit-per-group deve ser não negativo")
    try:
        fmt = args.format or ("jsonl" if args.arquivo.suffix.lower() == ".jsonl" else "txt")
        n_examples = 0 if args.summary_only and not args.tsv else args.examples
        counts, total = count_words(args.arquivo, fmt, n_examples)
        groups = defaultdict(list)
        for word, entry in counts.items():
            if entry.hits >= args.min_count and (not args.max_count or entry.hits <= args.max_count):
                groups[entry.hits].append((word, entry))
        if args.tsv:
            export_tsv(args.tsv, groups, n_examples)
    except UnicodeDecodeError:
        cli.exit(1, f"Erro: {args.arquivo}: texto inválido; salve o arquivo como UTF-8.\n")
    except (OSError, ValueError) as err:
        cli.exit(1, f"Erro: {err}\n")

    print(f"{total} ocorrências de palavras; {len(counts)} palavras distintas.")
    if not groups:
        print("Nenhuma palavra na faixa informada.")
    for n, group in sorted(groups.items()):
        print(f"\n{n} ocorrência(s): {len(group)} palavra(s)")
        if args.summary_only:
            continue
        limit = args.limit_per_group or len(group)
        for word, entry in sorted(group)[:limit]:
            print(f"  {word} | {entry.lines} linha(s)")
            for lineno, context in entry.examples:
                print(f"    linha {lineno}: {context}")
        if limit < len(group):
            print(f"  … mais {len(group) - limit}; use --tsv para a lista completa.")
    if args.tsv:
        print(f"\nExportado: {args.tsv}")


if __name__ == "__main__":
    main()
