"""Corpus sintético minúsculo para teste técnico, não treinamento útil."""
import argparse
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--output",default="dataset/demo.txt")
a=p.parse_args()
verbs=["observa","estuda","encontra","desenha","visita","organiza"]
subjects=["A professora","O estudante","A pesquisadora","O escritor","A artista","O programador"]
objects=["a cidade","o jardim","o livro","uma história","o computador","a escola"]
path=Path(a.output)
path.parent.mkdir(parents=True,exist_ok=True)
with path.open("x",encoding="utf-8") as f:
    for s in subjects:
        for v in verbs:
            for o in objects:
                f.write(f"Bom dia! {s} {v} {o}. O dia está bonito.\n")
print(path)
