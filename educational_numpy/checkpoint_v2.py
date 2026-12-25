"""NPZ atômico de pesos + estado AdamW. Nenhum pickle."""
import json
import os
from pathlib import Path
import tempfile
import numpy as np
from .recursion import numpy_config
from tokenizer_v4 import HybridTokenizerV4
from prepare_dataset import sha256
from .model import NumpyLLM

def resolve(path):
    p=Path(path)
    if p.is_dir():
        if (p/"best.npz").is_file():
            return p/"best.npz"
        if (p/"last.npz").is_file():
            return p/"last.npz"
        if (p/"weights.npz").is_file():
            return p/"weights.npz"
        raise FileNotFoundError(f"Nenhum modelo em {p}")
    if not p.is_file():
        raise FileNotFoundError(p)
    return p

def save(path,model,optimizer,metadata,extra_params=None):
    path=Path(path)
    arrays={"__metadata__":np.frombuffer(json.dumps(metadata,allow_nan=False).encode("utf-8"),dtype=np.uint8)}
    for i,(k,p) in enumerate(model.params.items()):
        arrays["weight::"+k]=p.data
        arrays["m::"+k]=optimizer.m[i]
        arrays["v::"+k]=optimizer.v[i]
    for i,(k,p) in enumerate((extra_params or {}).items(),len(model.params)):
        arrays["aux::"+k]=p.data
        arrays["auxm::"+k]=optimizer.m[i]
        arrays["auxv::"+k]=optimizer.v[i]
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix=".npz",delete=False) as f:
        tmp=Path(f.name)
        try:
            np.savez_compressed(f,**arrays)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(tmp,path)
        finally:
            tmp.unlink(missing_ok=True)

def _copy_weights(model, arrays,prefix="weight::"):
    weights={k[len(prefix):] for k in arrays.files if k.startswith(prefix)}
    if weights!=set(model.params):
        raise ValueError("Nomes de parâmetros incompatíveis")
    for name,p in model.params.items():
        a=arrays[prefix+name]
        if a.shape!=p.data.shape or not np.isfinite(a).all() or a.dtype!=p.data.dtype:
            raise ValueError(f"Peso inválido: {name}")
        p.data[:]=a

def _load_npz(path, versions):
    path=resolve(path)
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(z["__metadata__"].tobytes().decode("utf-8"))
        if meta.get("version") not in versions:
            raise ValueError(f"Checkpoint NumPy incompatível; versões aceitas: {versions}")
        if meta.get("version")=="numpy-lattice-v1":
            from .quantization import load_quantized
            return load_quantized(path)
        token_path=path.parent/"tokenizer_v4.json"
        if sha256(token_path)!=meta["data"]["tokenizer_sha256"]:
            raise ValueError("Tokenizador incompatível")
        tok=HybridTokenizerV4().load(token_path)
        cfg=numpy_config(meta["config"])
        if cfg.vocab_size!=tok.vocab_size:
            raise ValueError("Vocabulário incompatível")
        model=NumpyLLM(cfg)
        _copy_weights(model,z)
    return model,tok,meta,path

def load_v2(path):
    return _load_npz(path, (2,))

def load_v3(path):
    return _load_npz(path, (3,))

def load_v4(path):
    return _load_npz(path, (4,))

def load_v5(path):
    return _load_npz(path, (5,))

def restore_optimizer(path,model,opt,meta,extra_params=None):
    with np.load(path,allow_pickle=False) as z:
        for i,(k,p) in enumerate(model.params.items()):
            for tag,arr in (("m",opt.m),("v",opt.v)):
                a=z[tag+"::"+k]
                if a.shape!=p.data.shape or not np.isfinite(a).all():
                    raise ValueError(f"Estado AdamW inválido: {k}")
                arr[i]=a.copy()
        extra_params=extra_params or {}
        expected={tag+k for k in extra_params for tag in ("aux::","auxm::","auxv::")}
        actual={k for k in z.files if k.startswith(("aux::","auxm::","auxv::"))}
        if expected!=actual:
            raise ValueError("Estado auxiliar MDL incompatível")
        for i,(k,p) in enumerate(extra_params.items(),len(model.params)):
            for tag,dest in (("aux::",None),("auxm::",opt.m),("auxv::",opt.v)):
                a=z[tag+k]
                if (a.shape!=p.data.shape or not np.isfinite(a).all()
                        or (a.dtype!=p.data.dtype if dest is None else a.dtype not in (np.float32, np.float64))):
                    raise ValueError(f"Estado auxiliar inválido: {k}")
                if dest is None:
                    p.data[...]=a
                else:
                    dest[i]=a.copy()
        opt.t=int(meta["step"])
        if opt.t<0:
            raise ValueError("Passo inválido")

def load_model(path):
    """Compatibilidade com diretórios/pesos V1, checkpoints V2/V3/V4/V5 e pesos quantizados."""
    path=resolve(path)
    if path.name=="weights.npz":
        from .inference import load
        model,tok=load(path.parent)
        return model,tok,{"version":1,"data":{"tokenizer_sha256":sha256(path.parent/"tokenizer_v4.json")}},path
    return _load_npz(path, (2, 3, 4, 5, "numpy-lattice-v1"))
