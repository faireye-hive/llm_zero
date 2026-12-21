"""Leitura de documentos de pré-treino, sem transformar o texto."""
import json


def read_jsonl(path):
    """Produz (texto, source_id, registro original); erros não expõem o texto."""
    found = False
    with open(path, encoding="utf-8", newline="") as stream:
        for number, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except (ValueError, RecursionError):
                raise ValueError(f"JSONL inválido na linha {number}") from None
            if not isinstance(row, dict):
                raise ValueError(f"O registro JSONL na linha {number} deve ser um objeto")
            text, source = row.get("text"), row.get("source_id")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"text deve ser texto não vazio na linha {number}")
            if "source_id" in row and (not isinstance(source, str) or not source.strip()):
                raise ValueError(f"source_id deve ser texto não vazio na linha {number}")
            try:
                text.encode("utf-8")
                if source is not None:
                    source.encode("utf-8")
            except UnicodeEncodeError:
                raise ValueError(f"Unicode inválido na linha {number}") from None
            found = True
            yield text, source, raw
    if not found:
        raise ValueError("JSONL não contém documentos")


def read_documents(path, input_format="txt"):
    if input_format == "jsonl":
        for text, _, _ in read_jsonl(path):
            yield text
    elif input_format == "txt":
        # newline="" preserva CRLF e todos os outros caracteres.
        with open(path, encoding="utf-8", newline="") as stream:
            yield from stream
    else:
        raise ValueError(f"Formato não suportado: {input_format}")
