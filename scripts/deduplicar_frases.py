#!/usr/bin/env python3
"""Remove frases repetidas de um TXT ou JSONL, sem modificar o arquivo de origem."""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
import unicodedata


@dataclass
class Report:
    documents: int = 0
    duplicates: int = 0
    blank_lines: int = 0

    @property
    def unique(self):
        return self.documents - self.duplicates


def comparison_key(text, ignore_case=False):
    # Só a chave muda; a primeira linha do grupo sai no formato original.
    key = " ".join(unicodedata.normalize("NFC", text).split())
    if ignore_case:
        key = unicodedata.normalize("NFC", key.casefold())
    return key


def jsonl_text(record, lineno):
    try:
        row = json.loads(record)
    except (ValueError, RecursionError):
        raise ValueError(f"linha {lineno}: JSONL inválido") from None
    if not isinstance(row, dict):
        raise ValueError(f"linha {lineno}: esperado um objeto JSON")
    text = row.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"linha {lineno}: o campo text deve ser texto não vazio")
    source_id = row.get("source_id")
    if "source_id" in row and (not isinstance(source_id, str) or not source_id.strip()):
        raise ValueError(f"linha {lineno}: source_id deve ser texto não vazio")
    try:
        text.encode("utf-8")
        if source_id is not None:
            source_id.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"linha {lineno}: Unicode inválido no texto ou no source_id") from None
    return text


def scan(source, input_format, ignore_case, writer=None):
    seen = set()
    report = Report()
    with source.open(encoding="utf-8", newline="") as fh:
        for lineno, raw in enumerate(fh, 1):
            # Ignore a BOM at file start for parsing only: the saved line is raw.
            text = raw.removeprefix("\ufeff") if lineno == 1 else raw
            if not text.strip():
                report.blank_lines += 1
                if writer is not None:
                    writer.write(raw)
                continue
            if input_format == "jsonl":
                text = jsonl_text(text, lineno)
            key = comparison_key(text, ignore_case)
            report.documents += 1
            if key in seen:
                report.duplicates += 1
                continue
            seen.add(key)
            if writer is not None:
                writer.write(raw)
    return report


def deduplicate(source, output=None, *, input_format="txt", ignore_case=False):
    """If output=None, analyze only. Otherwise publish one complete new file."""
    if output is None:
        return scan(source, input_format, ignore_case)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"a saída já existe: {output}")
    tmp = None
    try:
        # Same filesystem as output and mode 0600 (private dataset).
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         prefix=".dedup-", suffix=".tmp",
                                         dir=output.parent, delete=False) as out:
            tmp = Path(out.name)
            report = scan(source, input_format, ignore_case, writer=out)
            out.flush()
            os.fsync(out.fileno())
        # Unlike rename/replace, link refuses an existing destination even if
        # another process created it after the check. The link is atomic.
        try:
            os.link(tmp, output)
        except FileExistsError:
            raise FileExistsError(f"a saída já existe: {output}") from None
        return report
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, epilog=(
        "Exemplo: python deduplicar_frases.py \"dataset com espaços/pre.txt\" "
        "--output pre-sem-duplicatas.txt"))
    cli.add_argument("arquivo", type=Path, help="arquivo original em UTF-8")
    cli.add_argument("--output", "-o", type=Path, help="novo arquivo; nunca sobrescreve outro")
    cli.add_argument("--format", choices=("txt", "jsonl"), default=None,
                     help="padrão: JSONL pela extensão .jsonl; TXT nos demais arquivos")
    cli.add_argument("--ignore-case", action="store_true",
                     help="ignora maiúsculas e minúsculas ao comparar; mantém acentos e pontuação")
    cli.add_argument("--dry-run", action="store_true", help="mostra totais sem gravar nenhum arquivo")
    args = cli.parse_args(argv)
    if args.output is None and not args.dry_run:
        cli.error("--output é obrigatório, exceto com --dry-run")
    input_format = args.format or ("jsonl" if args.arquivo.suffix.lower() == ".jsonl" else "txt")
    try:
        report = deduplicate(args.arquivo, None if args.dry_run else args.output,
                             input_format=input_format, ignore_case=args.ignore_case)
    except UnicodeDecodeError:
        cli.exit(1, f"Erro: {args.arquivo}: arquivo inválido; salve em UTF-8.\n")
    except (OSError, ValueError) as err:
        cli.exit(1, f"Erro: {err}\n")
    print(f"Frases lidas: {report.documents} | Únicas: {report.unique} | "
          f"Duplicatas {'a remover' if args.dry_run else 'removidas'}: {report.duplicates}")
    print(f"Linhas vazias preservadas: {report.blank_lines}")
    print("Simulação: nenhum arquivo foi gravado." if args.dry_run else f"Novo arquivo: {args.output}")


if __name__ == "__main__":
    main()
