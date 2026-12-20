"""Dataset binário com memory mapping e janelas causais."""
import json
from pathlib import Path
import numpy as np
import torch
from prepare_dataset import sha256

class TokenDataset:
    def __init__(self, directory, verify=True):
        self.directory=Path(directory)
        self.manifest=json.loads((self.directory/"manifest.json").read_text())
        m=self.manifest
        if m.get("version")!=1 or m.get("dtype")!="<u4":
            raise ValueError("Manifesto incompatível")
        if sha256(self.directory/"tokenizer_v4.json")!=m["tokenizer_sha256"]:
            raise ValueError("Tokenizador modificado")
        self.arrays={}
        for name in ("train","val"):
            path=self.directory/f"{name}.bin"
            n=m[name]["tokens"]
            if n<2 or path.stat().st_size!=4*n:
                raise ValueError(f"Tamanho incorreto: {path}")
            if verify and sha256(path)!=m[name]["sha256"]:
                raise ValueError(f"Checksum incorreto: {path}")
            self.arrays[name]=np.memmap(path,dtype="<u4",mode="r",shape=(n,))
            if verify and self.arrays[name].max()>=m["vocab_size"]:
                raise ValueError(f"ID fora do vocabulário: {path}")

    @property
    def vocab_size(self):
        return self.manifest["vocab_size"]

    def batch(self, split, batch_size, context, generator, device="cpu"):
        a=self.arrays[split]
        if len(a)<=context:
            raise ValueError(f"{split}: precisa de pelo menos {context+1} tokens, mas tem {len(a)}")
        starts=torch.randint(len(a)-context,(batch_size,),generator=generator).numpy()
        offsets=starts[:,None]+np.arange(context+1,dtype=np.int64)[None,:]
        windows=torch.from_numpy(a[offsets].astype(np.int64))
        return windows[:,:-1].contiguous().to(device),windows[:,1:].contiguous().to(device)
