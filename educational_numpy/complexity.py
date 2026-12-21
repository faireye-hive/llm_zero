"""Measure actual compressed weight bytes and evaluate lattice distortion."""
import argparse
import json
import math
import numpy as np
from pathlib import Path
import shutil

from prepare_dataset import sha256
from .checkpoint_v2 import load_model
from .data_v2 import DataV2
from .quantization import weight_payload, quantized_clone, quantize_matrix, dequantize
from .training_v3 import evaluate_v3


def complexity_metrics(model, tokenizer_sha256, quant_step, payload=None):
    raw=sum(p.data.nbytes for p in model.params.values())
    count=sum(p.data.size for p in model.params.values())
    lossless=len(weight_payload(model,tokenizer_sha256))
    quantized=len(payload if payload is not None else weight_payload(model,tokenizer_sha256,quant_step))
    squared_error=0.
    matrix_count=zeros=0
    for p in model.params.values():
        if p.data.ndim>=2:
            q=quantize_matrix(p.data,quant_step)
            diff=p.data.astype(np.float64)-dequantize(q,quant_step).astype(np.float64)
            squared_error+=float(np.sum(diff*diff,dtype=np.float64))
            zeros+=int(np.count_nonzero(q==0))
            matrix_count+=q.size
    return {"weight_parameters":count, "weight_raw_bytes":raw,
            "weight_lossless_npz_bytes":lossless,"weight_quantized_npz_bytes":quantized,
            "weight_lossless_bits_per_parameter":8*lossless/count,
            "weight_quantized_bits_per_parameter":8*quantized/count,
            "quant_step":quant_step,
            "quantized_matrix_rmse":math.sqrt(squared_error/matrix_count),
            "quantized_matrix_zero_fraction":zeros/matrix_count}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True)
    p.add_argument("--eval-data")
    p.add_argument("--packed-eval",choices=["once","windows"],
                   help="Validação de texto; padrão: mesmo protocolo do checkpoint.")
    p.add_argument("--packed-document-isolation",action=argparse.BooleanOptionalAction,default=None,
                   help="Isola documentos na avaliação packed e no protocolo do export.")
    p.add_argument("--quant-step",type=float,default=.01)
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--eval-batches",type=int,default=64)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--export",help="Arquivo NPZ quantizado; não sobrescreve arquivos")
    a=p.parse_args()
    if a.batch_size<1 or a.eval_batches<0 or a.seed<0:
        p.error("Argumentos de avaliação inválidos")
    model,tok,meta,path=load_model(a.model)
    digest=meta["data"]["tokenizer_sha256"]
    # Use the same protocol for in-process evaluation and subsequent use
    # of the export. Old artifacts without settings keep legacy defaults.
    settings=dict(meta.get("settings",{}))
    if a.packed_eval is not None:
        settings["packed_eval"]=a.packed_eval
    if a.packed_document_isolation is not None:
        settings["packed_document_isolation"]=a.packed_document_isolation
    payload=weight_payload(model,digest,a.quant_step,evaluation_settings=settings)
    result=complexity_metrics(model,digest,a.quant_step,payload)
    result["source"]=str(path)
    if a.eval_data:
        data=DataV2(a.eval_data,model.cfg.context,
                    sampling=settings.get("sampling","auto"),
                    long_conversations=settings.get("long_conversations","error"),
                    packed_eval=settings.get("packed_eval","windows"),
                    packed_document_isolation=settings.get("packed_document_isolation",False))
        result["eval_protocol"]=data.packed_eval if data.sampling=="packed" else "conversation"
        result["packed_document_isolation"]=data.packed_document_isolation
        if data.identity["tokenizer_sha256"]!=digest:
            raise ValueError("Dataset com tokenizer incompatível")
        result["float"]=evaluate_v3(model,data,a.batch_size,a.eval_batches,a.seed)
        result["quantized"]=evaluate_v3(quantized_clone(model,a.quant_step),data,a.batch_size,a.eval_batches,a.seed)
        result["delta_loss"]=result["quantized"]["all_loss"]-result["float"]["all_loss"]
    if a.export:
        target=Path(a.export)
        if target.name=="weights.npz":
            raise ValueError("Nome weights.npz reservado ao formato V1; use quantized.npz")
        if target.exists():
            raise FileExistsError(target)
        target.parent.mkdir(parents=True,exist_ok=True)
        token_path=target.parent/"tokenizer_v4.json"
        if token_path.exists():
            if sha256(token_path)!=digest:
                raise ValueError("Tokenizador diferente já existe na pasta de saída")
        else:
            shutil.copyfile(path.parent/"tokenizer_v4.json",token_path)
        with target.open("xb") as f:
            f.write(payload)
        result["export"]=str(target)
        result["export_bytes"]=target.stat().st_size
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
