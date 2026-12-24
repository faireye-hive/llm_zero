"""Dataset binário com memory mapping, isolamento de documentos e suporte a chat."""
import json
from pathlib import Path
import numpy as np
import torch
from prepare_dataset import sha256
from tokenizer_v4 import HybridTokenizerV4

PAD, BOS, EOS, USER, ASSISTANT, SYSTEM = 256, 257, 258, 259, 260, 261
ROLES = {USER, ASSISTANT, SYSTEM}


def assistant_targets(sequence):
    """Máscara no alvo: apenas tokens do assistente e EOS final."""
    seq = np.asarray(sequence)
    if len(seq) < 4 or seq[0] != BOS or seq[-1] != EOS:
        raise ValueError("Conversa sem BOS/EOS válidos")
    mask = np.zeros(len(seq), dtype=bool)
    role = None
    expected = USER
    for i, x in enumerate(seq[1:], 1):
        x = int(x)
        if x in ROLES:
            if x == SYSTEM and i == 1:
                role = x
                continue
            if x != expected:
                raise ValueError("Ordem inválida de papéis na conversa")
            role = x
            expected = ASSISTANT if x == USER else USER
        elif x == EOS:
            if i != len(seq) - 1 or role != ASSISTANT:
                raise ValueError("EOS fora do final da resposta")
            mask[i] = True
        elif x in (BOS, PAD):
            raise ValueError("BOS/PAD inesperado dentro de conversa")
        elif role is None:
            raise ValueError("Conteúdo antes do primeiro papel")
        else:
            mask[i] = role == ASSISTANT
    return mask[1:]


def pad_conversations(sequences):
    """Preenche à direita com PAD. Atenção causal não enxerga PAD futuro."""
    if not sequences:
        raise ValueError("Lote vazio")
    width = max(len(s) - 1 for s in sequences)
    x = np.full((len(sequences), width), PAD, dtype=np.int64)
    y = np.full_like(x, PAD)
    valid = np.zeros_like(x, dtype=bool)
    assistant = np.zeros_like(x, dtype=bool)
    for i, seq in enumerate(sequences):
        n = len(seq) - 1
        x[i, :n] = seq[:-1]
        y[i, :n] = seq[1:]
        valid[i, :n] = True
        assistant[i, :n] = assistant_targets(seq)
    return x, y, valid, assistant


def compute_loss_weights(valid, assistant, mode="all", user_weight=0.3):
    if mode == "all":
        return valid.astype(np.float32)
    if mode == "assistant":
        return (valid & assistant).astype(np.float32)
    if mode == "weighted":
        return np.where(valid, np.where(assistant, 1.0, user_weight), 0.0).astype(np.float32)
    raise ValueError("Modo de loss inválido")


def packed_document_count(ids):
    """Valida pares BOS/EOS sem alocar arrays do tamanho do corpus."""
    ids = np.asarray(ids)
    if ids.ndim != 1 or len(ids) < 2 or ids[0] != BOS or ids[-1] != EOS:
        raise ValueError("Pré-treino isolado exige BOS/EOS em todos os documentos")
    count = 1
    block = 1_000_000
    for start in range(1, len(ids), block):
        end = min(start + block, len(ids))
        begins = ids[start:end] == BOS
        if not np.array_equal(begins, ids[start - 1:end - 1] == EOS):
            raise ValueError("Fronteira inválida no pré-treino: EOS deve ser seguido de BOS")
        count += int(begins.sum())
    return count


class TokenDataset:
    def __init__(self, directory, verify=True, *, context=None, sampling="auto",
                 long_conversations="error", packed_document_isolation=False):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text(encoding="utf-8"))
        m = self.manifest
        if m.get("version") != 1 or m.get("dtype") != "<u4":
            raise ValueError("Manifesto incompatível")
        self.token_path = self.directory / "tokenizer_v4.json"
        if sha256(self.token_path) != m["tokenizer_sha256"]:
            raise ValueError("Tokenizador modificado")
        self.chat_format = m.get("format") == "chat_role_ids_v1"
        self.sampling = ("conversation" if self.chat_format else "packed") if sampling == "auto" else sampling
        if self.sampling not in ("conversation", "packed"):
            raise ValueError("sampling deve ser auto, conversation ou packed")
        if self.sampling == "conversation" and not self.chat_format:
            raise ValueError("Conversas exigem prepare_chat_dataset.py")
        if packed_document_isolation and (self.sampling != "packed" or self.chat_format):
            raise ValueError("--packed-document-isolation exige pré-treino packed de texto (TXT/JSONL)")
        self.packed_document_isolation = bool(packed_document_isolation)
        self.packed_documents = {}
        self.arrays = {}
        self.spans = {}
        self.skipped = {}
        for name in ("train", "val"):
            path = self.directory / f"{name}.bin"
            n = int(m[name]["tokens"])
            if n < 2 or path.stat().st_size != 4 * n:
                raise ValueError(f"Tamanho incorreto: {path}")
            if verify and sha256(path) != m[name]["sha256"]:
                raise ValueError(f"Checksum incorreto: {path}")
            a = np.memmap(path, dtype="<u4", mode="r", shape=(n,))
            if verify and int(a.max()) >= m["vocab_size"]:
                raise ValueError(f"ID fora do vocabulário: {path}")
            self.arrays[name] = a
            if self.packed_document_isolation:
                self.packed_documents[name] = packed_document_count(a)
            self.skipped[name] = 0
            if self.sampling == "conversation" and context is not None:
                starts = []
                block = 1_000_000
                for offset in range(0, len(a), block):
                    starts.extend((np.flatnonzero(a[offset:offset + block] == BOS) + offset).tolist())
                if not starts or starts[0] != 0 or len(starts) != m[name]["documents"]:
                    raise ValueError(f"Fronteiras de conversa inválidas em {name}")
                ends = starts[1:] + [len(a)]
                spans = []
                longest = 0
                for lo, hi in zip(starts, ends):
                    assistant_targets(a[lo:hi])
                    longest = max(longest, hi - lo - 1)
                    if hi - lo - 1 > context:
                        self.skipped[name] += 1
                    else:
                        spans.append((lo, hi))
                if self.skipped[name] and long_conversations == "error":
                    raise ValueError(
                        f"{name}: {self.skipped[name]} conversas excedem context={context}; "
                        f"use --context {longest} ou --long-conversations skip")
                if not spans:
                    raise ValueError(f"Nenhuma conversa utilizável em {name}")
                self.spans[name] = np.asarray(spans, dtype=np.int64)
        self._tok = None
        self._byte_lengths = None

    @property
    def vocab_size(self):
        return self.manifest["vocab_size"]

    def load_tokenizer(self):
        if self._tok is None:
            self._tok = HybridTokenizerV4().load(self.token_path)
        return self._tok

    def token_byte_lengths(self):
        if self._byte_lengths is None:
            tok = self.load_tokenizer()
            lengths = np.zeros(tok.vocab_size, dtype=np.int64)
            for idx, piece in tok.vocab.items():
                lengths[idx] = len(piece)
            self._byte_lengths = lengths
        return self._byte_lengths

    def batch(self, split, batch_size, context, generator, device="cpu"):
        """Compatível com o contrato original: retorna (x, y) sem pesos."""
        a = self.arrays[split]
        if len(a) <= context:
            raise ValueError(f"{split}: precisa de pelo menos {context + 1} tokens, mas tem {len(a)}")
        starts = torch.randint(len(a) - context, (batch_size,), generator=generator).numpy()
        offsets = starts[:, None] + np.arange(context + 1, dtype=np.int64)[None, :]
        windows = a[offsets].astype(np.int64)
        x = torch.from_numpy(windows[:, :-1]).contiguous().to(device)
        y_arr = windows[:, 1:].copy()
        if self.packed_document_isolation:
            y_arr[y_arr == BOS] = -100
        y = torch.from_numpy(y_arr).contiguous().to(device)
        return x, y

    def sample_weighted(self, split, batch_size, context, generator, device="cpu",
                        loss_mode="all", user_weight=0.3, packed_eos_weight=1.0):
        """Retorna (x, y, valid, assistant, weights) para pré-treino ou chat."""
        if self.sampling == "conversation":
            spans = self.spans[split]
            idx = torch.randint(len(spans), (batch_size,), generator=generator).numpy()
            seqs = [self.arrays[split][int(lo):int(hi)].astype(np.int64) for lo, hi in spans[idx]]
            x_np, y_np, valid_np, assistant_np = pad_conversations(seqs)
        else:
            a = self.arrays[split]
            width = min(context, len(a) - 1)
            n = len(a) - width
            starts = torch.randint(n, (batch_size,), generator=generator).numpy()
            if self.packed_document_isolation and width == 1:
                rejected = a[starts + 1] == BOS
                while rejected.any():
                    r_n = int(rejected.sum())
                    starts[rejected] = torch.randint(n, (r_n,), generator=generator).numpy()
                    rejected = a[starts + 1] == BOS
            offsets = starts[:, None] + np.arange(width + 1, dtype=np.int64)[None, :]
            windows = a[offsets].astype(np.int64)
            x_np, y_np = windows[:, :-1], windows[:, 1:]
            valid_np = (y_np != BOS) if self.packed_document_isolation else np.ones_like(x_np, dtype=bool)
            assistant_np = np.zeros_like(x_np, dtype=bool)
        w_np = compute_loss_weights(valid_np, assistant_np, loss_mode, user_weight)
        if packed_eos_weight != 1.0:
            if not 0.0 < packed_eos_weight <= 1.0 or loss_mode != "all" or self.sampling != "packed":
                raise ValueError("--packed-eos-weight exige sampling=packed, loss_mode=all e valor em (0, 1]")
            w_np[y_np == EOS] *= packed_eos_weight
        y_torch = y_np.copy()
        y_torch[~valid_np] = -100
        return (
            torch.from_numpy(x_np).contiguous().to(device),
            torch.from_numpy(y_torch).contiguous().to(device),
            torch.from_numpy(valid_np).contiguous().to(device),
            torch.from_numpy(assistant_np).contiguous().to(device),
            torch.from_numpy(w_np).contiguous().to(device),
        )

    def validation_batches(self, context, batch_size, max_batches, seed,
                           packed_eval="once", device="cpu"):
        """Gera lotes de validação sem repetir alvos quando packed_eval='once'."""
        if self.sampling == "conversation":
            spans = self.spans["val"]
            n = len(spans)
            if max_batches:
                count = min(n, max_batches * batch_size)
                indices = np.random.default_rng(seed).choice(n, count, replace=False)
            else:
                indices = np.arange(n)
            for i in range(0, len(indices), batch_size):
                chunk = indices[i:i + batch_size]
                seqs = [self.arrays["val"][int(lo):int(hi)].astype(np.int64) for lo, hi in spans[chunk]]
                x_np, y_np, valid_np, assistant_np = pad_conversations(seqs)
                y_torch = y_np.copy()
                y_torch[~valid_np] = -100
                yield (
                    torch.from_numpy(x_np).contiguous().to(device),
                    torch.from_numpy(y_torch).contiguous().to(device),
                    torch.from_numpy(valid_np).contiguous().to(device),
                    torch.from_numpy(assistant_np).contiguous().to(device),
                )
            return

        a = self.arrays["val"]
        targets = len(a) - 1
        width = min(context, targets)
        if packed_eval == "once":
            stride = max(1, width // 2)
            n = 1 + (targets - width + stride - 1) // stride
            budget = max_batches * batch_size if max_batches else 0
            selected = (np.random.default_rng(seed).choice(n, budget, replace=False)
                        if max_batches and budget < n else None)
            count = n if selected is None else len(selected)
            for i in range(0, count, batch_size):
                ids = (np.arange(i, min(i + batch_size, count), dtype=np.int64)
                       if selected is None else selected[i:i + batch_size])
                lo = np.where(ids == 0, 0, width + (ids - 1) * stride)
                hi = np.minimum(targets, width + ids * stride)
                starts = hi - width
                offsets = starts[:, None] + np.arange(width + 1, dtype=np.int64)[None, :]
                windows = a[offsets].astype(np.int64)
                x_np, y_np = windows[:, :-1], windows[:, 1:]
                valid_np = (starts[:, None] + np.arange(width)[None, :]) >= lo[:, None]
                if self.packed_document_isolation:
                    valid_np &= (y_np != BOS)
                if not valid_np.any():
                    continue
                assistant_np = np.zeros_like(x_np, dtype=bool)
                y_torch = y_np.copy()
                y_torch[~valid_np] = -100
                yield (
                    torch.from_numpy(x_np).contiguous().to(device),
                    torch.from_numpy(y_torch).contiguous().to(device),
                    torch.from_numpy(valid_np).contiguous().to(device),
                    torch.from_numpy(assistant_np).contiguous().to(device),
                )
            return

        # packed_eval == "windows"
        n = len(a) - width
        if max_batches:
            count = min(n, max_batches * batch_size)
            indices = np.random.default_rng(seed).choice(n, count, replace=False)
        else:
            indices = np.arange(n)
        for i in range(0, len(indices), batch_size):
            starts = indices[i:i + batch_size]
            offsets = starts[:, None] + np.arange(width + 1, dtype=np.int64)[None, :]
            windows = a[offsets].astype(np.int64)
            x_np, y_np = windows[:, :-1], windows[:, 1:]
            valid_np = (y_np != BOS) if self.packed_document_isolation else np.ones_like(x_np, dtype=bool)
            if not valid_np.any():
                continue
            assistant_np = np.zeros_like(x_np, dtype=bool)
            y_torch = y_np.copy()
            y_torch[~valid_np] = -100
            yield (
                torch.from_numpy(x_np).contiguous().to(device),
                torch.from_numpy(y_torch).contiguous().to(device),
                torch.from_numpy(valid_np).contiguous().to(device),
                torch.from_numpy(assistant_np).contiguous().to(device),
            )
