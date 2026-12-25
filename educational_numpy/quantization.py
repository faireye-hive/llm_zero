"""Uniform lattice quantization and a portable, weights-only NPZ format."""
import io
import json
import math
from pathlib import Path

import numpy as np
from .recursion import numpy_config
from tokenizer_v4 import HybridTokenizerV4
from prepare_dataset import sha256
from .model import NumpyLLM

FORMAT = "numpy-lattice-v1"
_EVALUATION_SETTINGS = ("sampling", "long_conversations", "packed_eval",
                        "packed_document_isolation")


def quantize_matrix(values, step):
    if not math.isfinite(step) or step <= 0:
        raise ValueError("quant-step deve ser positivo e finito")
    q = np.rint(np.asarray(values, dtype=np.float64)/step)
    if not np.isfinite(q).all() or q.min() < -(2**31) or q.max() > 2**31-1:
        raise ValueError("Índices de quantização fora de int32")
    for dtype in (np.int8, np.int16, np.int32):
        lim = np.iinfo(dtype)
        if q.min() >= lim.min and q.max() <= lim.max:
            return q.astype(dtype)
    raise AssertionError("int32 já validado")


def dequantize(q, step, dtype=np.float32):
    return (q.astype(np.float64)*step).astype(dtype)


def _serialize(arrays):
    out = io.BytesIO()
    np.savez_compressed(out, **arrays)
    return out.getvalue()


def weight_payload(model, tokenizer_sha256, step=None, *, evaluation_settings=None):
    """Actual compressed bytes, including header/config, excluding tokenizer.

    Quantized matrices use the smallest signed integer dtype that fits; norm
    vectors retain their original float values. No optimizer state included.
    Quantized exports may carry the source's evaluation protocol for parity
    with the original checkpoint. Older exports have no explicit protocol.
    """
    if step is not None and (not math.isfinite(step) or step <= 0):
        raise ValueError("quant-step inválido")
    meta = {"version": FORMAT if step is not None else "numpy-float-weights-v1",
            "config": model.cfg.to_dict(), "data": {"tokenizer_sha256": tokenizer_sha256}}
    arrays = {}
    if step is not None:
        meta["quant_step"] = step
        if evaluation_settings:
            settings = {key: evaluation_settings[key] for key in _EVALUATION_SETTINGS
                        if key in evaluation_settings}
            if settings:
                meta["settings"] = settings
    for name, p in model.params.items():
        if not np.isfinite(p.data).all():
            raise FloatingPointError("Peso não finito")
        if step is not None and p.data.ndim >= 2:
            arrays["q::"+name] = quantize_matrix(p.data,step)
        else:
            arrays["weight::"+name] = p.data
    arrays["__metadata__"] = np.frombuffer(json.dumps(meta,sort_keys=True,allow_nan=False).encode(),dtype=np.uint8)
    return _serialize(arrays)


def quantized_clone(model, step):
    clone = NumpyLLM(model.cfg, dtype=model.dtype)
    for name, p in model.params.items():
        clone.params[name].data[:] = (dequantize(quantize_matrix(p.data,step),step,p.data.dtype)
                                     if p.data.ndim >= 2 else p.data)
    return clone


def load_quantized(path):
    path = Path(path)
    with np.load(path,allow_pickle=False) as z:
        meta = json.loads(z["__metadata__"].tobytes())
        if meta["version"] != FORMAT:
            raise ValueError("Formato quantizado incompatível")
        step = meta["quant_step"]
        if not math.isfinite(step) or step <= 0:
            raise ValueError("Passo de quantização inválido")
        token_path = path.parent/"tokenizer_v4.json"
        if sha256(token_path) != meta["data"]["tokenizer_sha256"]:
            raise ValueError("Tokenizador incompatível com pesos quantizados")
        tok = HybridTokenizerV4().load(token_path)
        cfg = numpy_config(meta["config"])
        if cfg.vocab_size != tok.vocab_size:
            raise ValueError("Vocabulário incompatível")
        model = NumpyLLM(cfg)
        expected = {"__metadata__"}
        for name,p in model.params.items():
            key = ("q::" if p.data.ndim >= 2 else "weight::")+name
            expected.add(key)
            a = z[key]
            if a.shape != p.data.shape:
                raise ValueError(f"Forma inválida: {name}")
            if p.data.ndim >= 2:
                if a.dtype not in (np.dtype("int8"),np.dtype("int16"),np.dtype("int32")):
                    raise ValueError("Índices de quantização inválidos")
                a = dequantize(a,step,p.data.dtype)
            elif a.dtype != p.data.dtype:
                raise ValueError("Dtype incompatível")
            if not np.isfinite(a).all():
                raise ValueError("Pesos não finitos")
            p.data[:] = a
        if set(z.files) != expected:
            raise ValueError("Chaves de pesos quantizados incompatíveis")
    return model,tok,meta,path
