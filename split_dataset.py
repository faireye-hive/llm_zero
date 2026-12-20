"""Divide um TXT UTF-8 com um documento por linha, sem fuga de duplicatas exatas."""
import argparse
import hashlib
import json
import tempfile
import os
from pathlib import Path

def split(source, output, fraction=.1, seed=42):
    if not 0 < fraction < 1:
        raise ValueError("val-fraction deve estar entre 0 e 1")
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError(f"Use uma nova pasta: {out}")
    out.parent.mkdir(parents=True,exist_ok=True)
    counts = {"train":0,"val":0}
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/"split"
        stage.mkdir()
        with open(source,encoding="utf-8",newline="") as f, \
             open(stage/"train.txt","w",encoding="utf-8",newline="") as tr, \
             open(stage/"val.txt","w",encoding="utf-8",newline="") as va:
            for line in f:
                if not line.strip():
                    continue
                # Linhas iguais, inclusive com terminação CRLF/LF diferente,
                # sempre vão para o mesmo conjunto.
                key=f"{seed}:".encode()+line.rstrip("\r\n").encode("utf-8")
                n=int.from_bytes(hashlib.blake2b(key,digest_size=8).digest(),"big")
                which="val" if n/2**64 < fraction else "train"
                (va if which=="val" else tr).write(line)
                counts[which]+=1
        if not all(counts.values()):
            raise ValueError("Split vazio: use mais documentos únicos ou ajuste seed/fraction")
        (stage/"split.json").write_text(json.dumps(
            {"seed":seed,"val_fraction":fraction,"documents":counts},indent=2))
        os.rename(stage,out)
    return counts

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("--output",required=True)
    p.add_argument("--val-fraction",type=float,default=.1)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    print(split(a.input,a.output,a.val_fraction,a.seed))
