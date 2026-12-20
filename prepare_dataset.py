"""Codifica treino/validação com vocabulário congelado em uint32 little-endian."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import numpy as np
from tokenizer_v4 import HybridTokenizerV4, read_lines

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def encode_file(tok, source, dest):
    tokens=docs=text_bytes=0
    with open(dest,"wb") as out:
        for line in read_lines(source):
            if not line.strip():
                continue
            ids=tok.encode(line,bos=True,eos=True)
            if tok.decode(ids)!=line:
                raise ValueError("Falha na reconstrução")
            np.asarray(ids,dtype="<u4").tofile(out)
            tokens+=len(ids)
            text_bytes+=len(line.encode("utf-8"))
            docs+=1
    if not tokens:
        raise ValueError(f"Dataset vazio: {source}")
    return {"tokens":tokens,"documents":docs,"text_bytes":text_bytes,
            "sha256":sha256(dest),"source_sha256":sha256(source)}

def prepare(train, val, tokenizer, output):
    paths=[Path(p).resolve() for p in (train,val)]
    if paths[0]==paths[1] or sha256(paths[0])==sha256(paths[1]):
        raise ValueError("Treino e validação devem ser arquivos distintos")
    out=Path(output).resolve()
    if out.exists():
        raise FileExistsError(f"Use uma pasta de saída nova: {out}")
    tok=HybridTokenizerV4().load(tokenizer)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/"prepared"
        stage.mkdir()
        shutil.copyfile(tokenizer,stage/"tokenizer_v4.json")
        manifest={"version":1,"dtype":"<u4","vocab_size":tok.vocab_size,
                  "tokenizer_sha256":sha256(stage/"tokenizer_v4.json"),
                  "document_policy":"nonblank UTF-8 line; exact line ending; BOS/EOS"}
        for name,source in zip(("train","val"),paths):
            manifest[name]=encode_file(tok,source,stage/f"{name}.bin")
        (stage/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
        os.rename(stage,out)
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",required=True)
    p.add_argument("--val",required=True)
    p.add_argument("--tokenizer",required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    print(json.dumps(prepare(a.train,a.val,a.tokenizer,a.output),indent=2))
