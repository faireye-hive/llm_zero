"""Prepara uma execução ou confere a procedência de todo o cache do Ryzen."""
import argparse
import json
from pathlib import Path

from prepare_dataset import prepare, sha256
from split_dataset import split
from tokenizer_v4 import HybridTokenizerV4, read_lines


def ensure_data(source, parts, tokenizer, tokens, vocab_size):
    if vocab_size < 262:
        raise ValueError("VOCAB_SIZE deve ser >= 262")
    split_options = dict(fraction=.1, seed=42, group_by="normalized")
    vocabulary = dict(vocab_size=vocab_size, min_freq=2, max_words=4)
    config = dict(version=1, source_sha256=sha256(source), split=split_options,
                  tokenizer=vocabulary)
    receipt = tokens / "ryzen-cache.json"
    train, val = parts / "train.txt", parts / "val.txt"
    files = {"train.txt": train, "val.txt": val, "split.json": parts/"split.json",
             "tokenizer": tokenizer, "manifest": tokens/"manifest.json",
             "tokenizer_copy": tokens/"tokenizer_v4.json",
             "train.bin": tokens/"train.bin", "val.bin": tokens/"val.bin"}

    if receipt.is_file():
        saved = json.loads(receipt.read_text(encoding="utf-8"))
        if not isinstance(saved, dict) or saved.get("config") != config:
            raise ValueError("Corpus ou configuração diferente do cache")
        if not isinstance(saved.get("files"), dict):
            raise ValueError("Registro de cache inválido")
        for key, path in files.items():
            if not path.is_file() or saved["files"].get(key) != sha256(path):
                raise ValueError(f"Arquivo ausente ou alterado: {path}")
        print("Cache verificado. SHA-256 do corpus:", config["source_sha256"])
        return

    if any(p.exists() for p in (parts, tokenizer, tokens)):
        raise ValueError("Cache antigo ou incompleto, sem comprovante de origem")
    if tokenizer.resolve() in {p.resolve() for k, p in files.items() if k != "tokenizer"}:
        raise ValueError("TOK_PATH coincide com outro arquivo da preparação")
    print("[1/4] Separando o corpus", source)
    split(source, parts, **split_options)
    print("[2/4] Treinando o tokenizador")
    tok = HybridTokenizerV4()
    tok.train(read_lines(train), **vocabulary)
    tokenizer.parent.mkdir(parents=True, exist_ok=True)
    tok.save(tokenizer)
    print("[3/4] Preparando e verificando os tokens")
    prepare(train, val, tokenizer, tokens, check_normalized_overlap=True)
    if sha256(source) != config["source_sha256"]:
        raise ValueError("O corpus mudou durante a preparação")
    record = dict(config=config, files={k: sha256(p) for k, p in files.items()})
    # Publicar por último. Uma execução interrompida nunca autoriza o reúso.
    tmp = receipt.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    tmp.replace(receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "parts", "tokenizer", "tokens"):
        parser.add_argument(key, type=Path)
    parser.add_argument("vocab_size", type=int)
    try:
        ensure_data(**vars(parser.parse_args()))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\nConfira as entradas. Para outro treino use um RUN_ID novo "
                       "e remova variáveis de caminhos antigos.\n")
