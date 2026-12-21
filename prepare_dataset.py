"""Codifica treino/validação com vocabulário congelado em uint32 little-endian."""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import numpy as np
from tokenizer_v4 import HybridTokenizerV4, read_lines
from split_dataset import document_key, indexed_digest, open_document_index, record_keys
from pretrain_documents import read_documents, read_jsonl

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def encode_file(tok, source, dest, input_format="txt"):
    tokens=docs=text_bytes=0
    with open(dest,"wb") as out:
        for line in read_documents(source,input_format):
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

def check_overlap(train, val, index_path):
    """Audita partições externas sem guardar corpus em memória nem expor texto."""
    with closing(open_document_index(index_path)) as db:
        db.executemany("INSERT OR IGNORE INTO seen VALUES (?)",
                       ((indexed_digest(document_key(line)),)
                        for line in read_lines(train) if line.strip()))
        overlap = sum(1 for line in read_lines(val) if line.strip() and
                      db.execute("SELECT 1 FROM seen WHERE digest=?",
                                 (indexed_digest(document_key(line)),)).fetchone())
    if overlap:
        raise ValueError(f"Sobreposição treino/validação em {overlap} linha(s) de validação "
                         "após normalização. Refaça a divisão com split_dataset.py.")



def check_jsonl_overlap(train, val, index_path):
    counts = [0, 0]
    with closing(open_document_index(index_path)) as db:
        db.executemany(
            "INSERT OR IGNORE INTO seen VALUES (?)",
            ((key,) for text, source, _ in read_jsonl(train)
             for key in record_keys(text, source) if key is not None),
        )
        for text, source, _ in read_jsonl(val):
            for i, key in enumerate(record_keys(text, source)):
                if key is not None and db.execute("SELECT 1 FROM seen WHERE digest=?", (key,)).fetchone():
                    counts[i] += 1
    if any(counts):
        raise ValueError("Sobreposição treino/validação no JSONL: "
                         f"{counts[0]} documento(s) por texto normalizado, "
                         f"{counts[1]} por source_id. Refaça a divisão com split_dataset.py.")

def prepare(train, val, tokenizer, output, *, check_normalized_overlap=False, input_format="txt"):
    paths=[Path(p).resolve() for p in (train,val)]
    if paths[0]==paths[1] or sha256(paths[0])==sha256(paths[1]):
        raise ValueError("Treino e validação devem ser arquivos distintos")
    out=Path(output).resolve()
    if out.exists():
        raise FileExistsError(f"Use uma pasta de saída nova: {out}")
    tok=HybridTokenizerV4().load(tokenizer)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        if input_format == "jsonl":
            check_jsonl_overlap(*paths, Path(tmp)/"overlap.db")
        elif check_normalized_overlap:
            check_overlap(*paths, Path(tmp)/"overlap.db")
        stage=Path(tmp)/"prepared"
        stage.mkdir()
        shutil.copyfile(tokenizer,stage/"tokenizer_v4.json")
        manifest={"version":1,"dtype":"<u4","vocab_size":tok.vocab_size,
                  "tokenizer_sha256":sha256(stage/"tokenizer_v4.json"),
                  "document_policy":"nonblank UTF-8 line; exact line ending; BOS/EOS"}
        if input_format == "jsonl":
            manifest.update(input_format="jsonl", document_policy="JSONL text field; exact UTF-8; BOS/EOS")
            manifest["overlap_check"]={"group_by":"normalized", "source_id":True,
                                       "overlapping_validation_documents":0}
        elif check_normalized_overlap:
            manifest["overlap_check"]={"group_by":"normalized","overlapping_validation_documents":0}
        for name,source in zip(("train","val"),paths):
            manifest[name]=encode_file(tok,source,stage/f"{name}.bin",input_format)
        (stage/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
        os.rename(stage,out)
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",required=True)
    p.add_argument("--val",required=True)
    p.add_argument("--tokenizer",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--input-format", choices=("txt", "jsonl"), default="txt")
    p.add_argument("--check-overlap",action="store_true",
                   help="Recusar documentos equivalentes entre arquivos externos (texto original preservado)")
    a=p.parse_args()
    print(json.dumps(prepare(a.train,a.val,a.tokenizer,a.output,check_normalized_overlap=a.check_overlap,
                             input_format=a.input_format),indent=2))
