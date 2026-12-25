"""Datasets binários V1, amostragem isolada de conversas ou janelas causais."""
import json
from pathlib import Path
import numpy as np
from prepare_dataset import sha256
from tokenizer_v4 import HybridTokenizerV4

PAD,BOS,EOS,USER,ASSISTANT,SYSTEM=256,257,258,259,260,261
ROLES={USER,ASSISTANT,SYSTEM}

def assistant_targets(sequence):
    """Máscara no alvo, não na entrada: texto do assistente e EOS final."""
    seq=np.asarray(sequence)
    if len(seq)<4 or seq[0]!=BOS or seq[-1]!=EOS:
        raise ValueError("Conversa sem BOS/EOS válidos")
    mask=np.zeros(len(seq),dtype=bool)
    role=None
    expected=USER
    for i,x in enumerate(seq[1:],1):
        x=int(x)
        if x in ROLES:
            if x==SYSTEM and i==1:
                role=x
                continue
            if x!=expected:
                raise ValueError("Ordem inválida de papéis na conversa")
            role=x
            expected=ASSISTANT if x==USER else USER
        elif x==EOS:
            if i!=len(seq)-1 or role!=ASSISTANT:
                raise ValueError("EOS fora do final da resposta")
            mask[i]=True
        elif x in (BOS,PAD):
            raise ValueError("BOS/PAD inesperado dentro de conversa")
        elif role is None:
            raise ValueError("Conteúdo antes do primeiro papel")
        else:
            mask[i]=role==ASSISTANT
    return mask[1:]

def turn_end_policy(manifest, sampling):
    """Dados antigos conservam exatamente a supervisão do checkpoint original."""
    policy = manifest.get("turn_end", "final")
    if policy not in ("each", "final"):
        raise ValueError("Política turn_end inválida")
    if policy == "each" and sampling != "conversation":
        raise ValueError("EOS por turno exige --sampling conversation ou auto")
    return policy


def pad_conversations(sequences, *, turn_end="final"):
    """Preenche à direita. A atenção causal não vê PAD futuro."""
    if not sequences:
        raise ValueError("Lote vazio")
    width=max(len(s)-1 for s in sequences)
    x=np.full((len(sequences),width),PAD,dtype=np.int64)
    y=np.full_like(x,PAD)
    valid=np.zeros_like(x,dtype=bool)
    assistant=np.zeros_like(x,dtype=bool)
    for i,seq in enumerate(sequences):
        n=len(seq)-1
        x[i,:n]=seq[:-1]
        y[i,:n]=seq[1:]
        valid[i,:n]=True
        assistant[i,:n]=assistant_targets(seq)
        if turn_end == "each":
            # O próximo USER é fornecido pelo cliente. Na saída desse passo,
            # o modelo precisa encerrar a resposta. O histórico em x é intacto.
            stops = np.flatnonzero(y[i,:n] == USER)[1:]
            y[i,stops] = EOS
            assistant[i,stops] = True
    return x,y,valid,assistant

def loss_weights(valid, assistant, mode, user_weight):
    if mode=="all":
        return valid.astype(np.float32)
    if mode=="assistant":
        return (valid & assistant).astype(np.float32)
    if mode=="weighted":
        return np.where(valid,np.where(assistant,1.,user_weight),0.).astype(np.float32)
    raise ValueError("Modo de loss inválido")

def packed_document_count(ids):
    """Validate BOS/EOS pairs without allocating arrays the size of the corpus."""
    ids=np.asarray(ids)
    if ids.ndim!=1 or len(ids)<2 or ids[0]!=BOS or ids[-1]!=EOS:
        raise ValueError("Pré-treino isolado exige BOS/EOS em todos os documentos")
    count=1
    block=1_000_000
    for start in range(1,len(ids),block):
        end=min(start+block,len(ids))
        begins=ids[start:end]==BOS
        if not np.array_equal(begins,ids[start-1:end-1]==EOS):
            raise ValueError("Fronteira inválida no pré-treino: EOS deve ser seguido de BOS")
        count+=int(begins.sum())
    return count


class DataV2:
    def __init__(self, directory, context, sampling="auto", long_conversations="error", *,
                 packed_eval="windows", packed_document_isolation=False):
        self.root=Path(directory)
        self.manifest=json.loads((self.root/"manifest.json").read_text(encoding="utf-8"))
        m=self.manifest
        if m.get("version")!=1 or m.get("dtype")!="<u4":
            raise ValueError("Manifesto incompatível")
        self.token_path=self.root/"tokenizer_v4.json"
        if sha256(self.token_path)!=m["tokenizer_sha256"]:
            raise ValueError("Tokenizador alterado")
        self.tok=HybridTokenizerV4().load(self.token_path)
        if self.tok.vocab_size!=m["vocab_size"]:
            raise ValueError("Vocabulário incompatível")
        chat=m.get("format")=="chat_role_ids_v1"
        self.sampling=("conversation" if chat else "packed") if sampling=="auto" else sampling
        if self.sampling not in ("conversation","packed"):
            raise ValueError("Amostragem inválida")
        if self.sampling=="conversation" and not chat:
            raise ValueError("Conversas exigem prepare_chat_dataset.py")
        self.turn_end=turn_end_policy(m,self.sampling)
        if packed_eval not in ("once","windows"):
            raise ValueError("packed_eval deve ser once ou windows")
        self.packed_eval=packed_eval
        if packed_document_isolation and (self.sampling!="packed" or chat or context<1):
            raise ValueError("--packed-document-isolation exige pré-treino packed de texto (TXT/JSONL)")
        self.packed_document_isolation=packed_document_isolation
        self.packed_documents={}
        self.context=context
        self.arrays={}
        self.spans={}
        self.skipped={}
        for name in ("train","val"):
            path=self.root/f"{name}.bin"
            count=int(m[name]["tokens"])
            if count<2 or path.stat().st_size!=4*count or sha256(path)!=m[name]["sha256"]:
                raise ValueError(f"Arquivo inválido/alterado: {path}")
            a=np.memmap(path,dtype="<u4",mode="r",shape=(count,))
            if int(a.max())>=self.tok.vocab_size:
                raise ValueError(f"ID fora do vocabulário: {path}")
            self.arrays[name]=a
            if self.packed_document_isolation:
                self.packed_documents[name]=packed_document_count(a)
            self.skipped[name]=0
            if self.sampling=="conversation":
                # Indexa apenas offsets. Os tokens continuam no memmap.
                starts=[]
                block=1_000_000
                for offset in range(0,len(a),block):
                    starts.extend((np.flatnonzero(a[offset:offset+block]==BOS)+offset).tolist())
                if not starts or starts[0]!=0 or len(starts)!=m[name]["documents"]:
                    raise ValueError(f"Fronteiras de conversa inválidas em {name}")
                ends=starts[1:]+[len(a)]
                spans=[]
                longest=0
                for lo,hi in zip(starts,ends):
                    assistant_targets(a[lo:hi])
                    longest=max(longest,hi-lo-1)
                    if hi-lo-1>context:
                        self.skipped[name]+=1
                    else:
                        spans.append((lo,hi))
                if self.skipped[name] and long_conversations=="error":
                    raise ValueError(f"{name}: {self.skipped[name]} conversas excedem context={context}; "
                                     f"use --context {longest} ou --long-conversations skip")
                if not spans:
                    raise ValueError(f"Nenhuma conversa utilizável em {name}")
                self.spans[name]=np.asarray(spans,dtype=np.int64)
    @property
    def identity(self):
        result = {"tokenizer_sha256": self.manifest["tokenizer_sha256"],
                  **{s: self.manifest[s]["sha256"] for s in ("train", "val")}}
        if self.turn_end == "each":
            result["turn_end"] = self.turn_end
        return result
    def count(self,split):
        if self.sampling=="conversation":
            return len(self.spans[split])
        return len(self.arrays[split])-min(self.context,len(self.arrays[split])-1)
    def sequence(self,split,index):
        lo,hi=self.spans[split][index]
        return self.arrays[split][lo:hi].astype(np.int64)
    def batch(self,split,indices):
        if self.sampling=="conversation":
            return pad_conversations([self.sequence(split,int(i)) for i in indices], turn_end=self.turn_end)
        a=self.arrays[split]
        width=min(self.context,len(a)-1)
        d=a[np.asarray(indices)[:,None]+np.arange(width+1)[None,:]].astype(np.int64)
        x,y=d[:,:-1],d[:,1:]
        valid=(y!=BOS if getattr(self,"packed_document_isolation",False)
               else np.ones_like(x,dtype=bool))
        return x,y,valid,np.zeros_like(x,dtype=bool)
    def sample(self,split,batch_size,rng):
        n=self.count(split)
        indices=rng.integers(0,n,size=batch_size)
        # A width-one window can consist solely of the synthetic EOS→BOS target.
        # Sample uniformly from the remaining positions by rejecting only those starts.
        if getattr(self,"packed_document_isolation",False) and self.context==1:
            a=self.arrays[split]
            rejected=a[indices+1]==BOS
            while rejected.any():
                indices[rejected]=rng.integers(0,n,size=int(rejected.sum()))
                rejected=a[indices+1]==BOS
        return self.batch(split,indices)
    def validation_batches(self,batch_size,max_batches,seed):
        yield from self.evaluation_batches(batch_size,max_batches,seed,"val")

    def evaluation_batches(self,batch_size,max_batches,seed,split):
        """Mesmo protocolo nos dois conjuntos, sem dropout nem atualização."""
        if split not in ("train", "val"):
            raise ValueError("Partição inválida")
        if not getattr(self,"packed_document_isolation",False):
            yield from self._validation_batches(batch_size,max_batches,seed,split)
            return
        found=False
        for x,y,valid,assistant in self._validation_batches(batch_size,max_batches,seed,split):
            # A cap can select only artificial transitions, e.g. with context=1.
            if valid.any():
                found=True
                yield x,y,valid,assistant
        if not found:
            # The validated stream starts with BOS→text/EOS, never EOS→BOS.
            yield self.batch(split,[0])

    def _validation_batches(self,batch_size,max_batches,seed,split):
        if self.sampling=="packed" and self.packed_eval=="once":
            # Index chunks by the targets they score. Context can overlap;
            # scored targets cannot. The short final chunk borrows left context.
            targets=len(self.arrays[split])-1
            width=min(self.context,targets)
            stride=max(1,width//2)
            n=1+(targets-width+stride-1)//stride
            # No corpus-sized index allocation on an uncapped traversal.
            budget=max_batches*batch_size
            selected=(np.random.default_rng(seed).choice(n,budget,replace=False)
                      if max_batches and budget<n else None)
            count=n if selected is None else len(selected)
            for i in range(0,count,batch_size):
                ids=(np.arange(i,min(i+batch_size,count),dtype=np.int64)
                     if selected is None else selected[i:i+batch_size])
                # lo,hi are zero-based offsets in the target sequence a[1:].
                lo=np.where(ids==0,0,width+(ids-1)*stride)
                hi=np.minimum(targets,width+ids*stride)
                starts=hi-width
                x,y,valid,assistant=self.batch(split,starts)
                valid &= starts[:,None]+np.arange(width)[None,:]>=lo[:,None]
                yield x,y,valid,assistant
            return
        n=self.count(split)
        if max_batches:
            count=min(n,max_batches*batch_size)
            indices=np.random.default_rng(seed).choice(n,count,replace=False)
        else:
            indices=np.arange(n)
        for i in range(0,len(indices),batch_size):
            yield self.batch(split,indices[i:i+batch_size])
