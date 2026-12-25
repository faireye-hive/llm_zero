"""Exemplos sintéticos pequenos, sem chamadas de rede ou execução de código."""
import json
from pathlib import Path


TASKS = ("perguntas", "chat", "codigo", "raciocinio", "misto")


def exchange(*texts):
    return {"messages": [{"role": ("user", "assistant")[i % 2], "content": text}
                         for i, text in enumerate(texts)]}


def samples(task):
    if task not in TASKS:
        raise ValueError(f"Tarefa desconhecida. Use {TASKS}")
    for i in range(1, 61):
        if task in ("perguntas", "misto"):
            yield exchange(f"A sala {i} fica no andar {i+1}. Onde fica a sala {i}?",
                           f"No andar {i+1}.")
        if task in ("chat", "misto"):
            yield exchange(f"Meu número favorito é {i}.", "Anotado.",
                           "Qual é meu número favorito?", f"É {i}.")
        if task in ("codigo", "misto"):
            yield exchange(f"Escreva em Python a função somar_{i}(x) que soma {i} a x.",
                           f"def somar_{i}(x):\n    return x + {i}")
        if task in ("raciocinio", "misto"):
            b = i % 7 + 1
            yield exchange(f"Há {i} livros. Chegam mais {b}. Quantos há agora?",
                           f"Somamos os livros: {i} + {b} = {i+b}.\nResposta: {i+b}")


def demo(folder, task="misto"):
    folder = Path(folder)
    folder.mkdir(exist_ok=False, parents=True)
    text, chat = folder / "pre.txt", folder / "instrucoes.jsonl"
    with text.open("w", encoding="utf-8") as f:
        for a in ("A menina", "A vizinha", "O aluno", "A professora", "O professor", "O artista"):
            for b in ("leu um livro", "tomou café", "descansou", "viu o sol", "escreveu uma carta"):
                for c in ("na praça", "em casa", "no jardim", "na varanda", "na escola"):
                    print(a, b, c + ".", file=f)
    with chat.open("w", encoding="utf-8") as f:
        for row in samples(task):
            print(json.dumps(row, ensure_ascii=False), file=f)
    return text, chat
