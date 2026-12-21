#!/usr/bin/env python3
"""HybridTokenizer V4: lexical candidates + byte trie + optimal segmentation.
Python 3.10+, standard library only.
"""
import argparse
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

from pretrain_documents import read_documents

WORD = re.compile(r"\w+", re.UNICODE)
# A word followed by optional punctuation, between consecutive words.
GAP = re.compile(r"[^\w\r\n]{0,8}\Z")

class HybridTokenizerV4:
    SPECIAL = {"<PAD>":256, "<BOS>":257, "<EOS>":258,
               "<USER>":259, "<ASSISTANT>":260, "<SYSTEM>":261}
    CATEGORIES = ("character", "word", "subword", "expression")

    def __init__(self):
        self.reset()

    def reset(self):
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.categories = {i: "byte" for i in range(256)}
        self.categories.update({i:"special" for i in self.SPECIAL.values()})
        self.frequencies = {}
        self.next_id = 262
        self._reverse = {v:k for k,v in self.vocab.items()}
        self._trie = {}
        for i, data in self.vocab.items():
            self._insert(data, i)

    def _insert(self, data, idx):
        node = self._trie
        for b in data:
            node = node.setdefault(b, {})
        node[-1] = idx

    def _add(self, data, category, freq):
        if data in self._reverse:
            return False
        i = self.next_id
        self.next_id += 1
        self.vocab[i] = data
        self.categories[i] = category
        self.frequencies[i] = freq
        self._reverse[data] = i
        self._insert(data, i)
        return True

    def _segment(self, data):
        # DP from right to left. Minimize token count, then raw-byte
        # fallbacks; tie: prefer longer first token.
        n = len(data)
        cost = [0]*(n+1)
        raw = [0]*(n+1)
        chosen = [0]*n
        end = [0]*n
        trie = self._trie
        for i in range(n-1, -1, -1):
            node = trie
            best = (n+1, n+1, 0)
            for j in range(i, n):
                node = node.get(data[j])
                if node is None:
                    break
                idx = node.get(-1)
                if idx is not None:
                    key = (1+cost[j+1], int(idx<256)+raw[j+1], -(j+1))
                    if key < best:
                        best = key
                        chosen[i] = idx
                        end[i] = j+1
            cost[i], raw[i], _ = best
        ids = []
        i = 0
        while i < n:
            ids.append(chosen[i])
            i = end[i]
        return ids

    def encode(self, text, bos=False, eos=False):
        ids = self._segment(text.encode("utf-8"))
        if bos:
            ids.insert(0, self.SPECIAL["<BOS>"])
        if eos:
            ids.append(self.SPECIAL["<EOS>"])
        return ids

    def decode(self, ids, skip_special=True, errors="strict"):
        special = {i:s for s,i in self.SPECIAL.items()}
        data = bytearray()
        for i in ids:
            if i in special:
                if not skip_special:
                    data.extend(special[i].encode("utf-8"))
            elif i in self.vocab:
                data.extend(self.vocab[i])
            else:
                raise ValueError(f"ID inválido: {i}")
        return data.decode("utf-8", errors=errors)

    @property
    def vocab_size(self):
        return self.next_id

    def train(self, texts, vocab_size=8192, min_freq=2,
              max_token_bytes=128, max_words=5, max_subword_chars=8,
              max_subword_source_words=20000, ratios=None,
              refill=True, verbose=True):
        """texts: iterable of documents (not a single str).
        Counts candidates, then ranks them by estimated marginal savings
        under the current vocabulary. Category budgets are targets, not hard
        caps when refill=True. Training counts are held in RAM.
        """
        if isinstance(texts, str):
            raise TypeError("Passe uma lista ou iterador de textos, não uma string")
        if vocab_size < 262 or min_freq < 1 or max_token_bytes < 1:
            raise ValueError("vocab_size >= 262, min_freq >= 1, max_token_bytes >= 1")
        if max_words < 2 or max_subword_chars < 2 or max_subword_source_words < 1:
            raise ValueError("Limites inválidos")
        ratios = dict(ratios or {"character":.05, "word":.45,
                               "subword":.30, "expression":.20})
        if set(ratios) != set(self.CATEGORIES) or any(
                not math.isfinite(v) or v < 0 for v in ratios.values()
        ) or not math.isclose(sum(ratios.values()), 1):
            raise ValueError("As quatro proporções devem somar 1")
        self.reset()
        chars, words, expressions = Counter(), Counter(), Counter()
        word_forms = Counter()
        total_bytes = documents = 0
        for text in texts:
            total_bytes += len(text.encode("utf-8"))
            documents += 1
            chars.update(c for c in text if ord(c)>127)
            # Learn whole words and word n-grams retaining exact intervening
            # spaces and punctuation; never merge across a line boundary.
            matches = list(WORD.finditer(text))
            for k, match in enumerate(matches):
                word = match.group()
                if len(word.encode("utf-8")) <= max_token_bytes:
                    words[word] += 1
                    word_forms[word] += 1
                    # A frequent leading space can be part of a token.
                    # Keep the bare word as an independent candidate.
                    if match.start()>0 and text[match.start()-1]==" ":
                        word_forms[" "+word] += 1
                for m in range(k+1, min(k+max_words, len(matches))):
                    if not GAP.fullmatch(text[matches[m-1].end():matches[m].start()]):
                        break
                    phrase = text[match.start():matches[m].end()]
                    if len(phrase.encode("utf-8")) > max_token_bytes:
                        break
                    expressions[phrase] += 1
                    leading = match.start()>0 and text[match.start()-1]==" "
                    if leading:
                        expressions[" "+phrase] += 1
                    # Include a single terminal punctuation mark.
                    end = matches[m].end()
                    if end < len(text) and text[end] in ".,!?;:":
                        punct = phrase + text[end]
                        if len(punct.encode("utf-8")) <= max_token_bytes:
                            expressions[punct] += 1
                            if leading:
                                expressions[" "+punct] += 1

        free = vocab_size - 262
        quotas = {k:int(free*ratios[k]) for k in self.CATEGORIES}
        for k in sorted(self.CATEGORIES,
                        key=lambda k:(-(free*ratios[k]-quotas[k]), k))[:free-sum(quotas.values())]:
            quotas[k] += 1

        def candidates(counter):
            # Filter by frequency and maximum UTF-8 byte length.
            return [(s.encode("utf-8"), f) for s,f in counter.items()
                    if f>=min_freq and 1<len(s.encode("utf-8"))<=max_token_bytes]

        def rank(pool):
            scored = []
            for data, f in pool:
                if data in self._reverse:
                    continue
                gain = f*(len(self._segment(data))-1)
                if gain>0:
                    scored.append((gain, f, data))
            scored.sort(key=lambda x:(-x[0], -x[1], x[2]))
            return scored

        def take(pool, category, limit):
            if not limit:
                return 0
            added = 0
            # Scores are estimated at the start of each stage, not exact
            # corpus-wide savings; recheck utility before each insertion.
            for _, f, data in rank(pool):
                if added >= limit:
                    break
                if data not in self._reverse and len(self._segment(data))>1:
                    added += self._add(data, category, f)
            return added

        pools = {"character":candidates(chars), "word":candidates(word_forms)}
        take(pools["character"], "character", quotas["character"])
        take(pools["word"], "word", quotas["word"])

        # Learn reusable substrings from frequent words not yet represented
        # as a whole. Count non-overlapping occurrences within each word.
        subwords = Counter()
        source = sorted(words.items(), key=lambda x:(-x[1], x[0]))
        for word, f in source[:max_subword_source_words]:
            if word.encode("utf-8") in self._reverse:
                continue
            local = set()
            for start in range(len(word)):
                for width in range(2, min(max_subword_chars, len(word)-start)+1):
                    if width != len(word):
                        local.add(word[start:start+width])
            for s in local:
                if len(s.encode("utf-8"))<=max_token_bytes:
                    subwords[s] += f * word.count(s)
        pools["subword"] = candidates(subwords)
        pools["expression"] = candidates(expressions)
        take(pools["subword"], "subword", quotas["subword"])
        take(pools["expression"], "expression", quotas["expression"])

        if refill and self.next_id < vocab_size:
            # Reallocate unused slots by estimated gain across categories.
            # A candidate can belong to multiple categories; prefer words
            # over fragments in the event of an exact duplicate.
            unique = {}
            for category in self.CATEGORIES:
                if ratios[category] == 0:
                    continue
                for data, f in pools[category]:
                    unique.setdefault(data, (category,f))
            pool = [(data,f) for data,(_,f) in unique.items()]
            for _,f,data in rank(pool):
                if self.next_id >= vocab_size:
                    break
                category = unique[data][0]
                if len(self._segment(data))>1:
                    self._add(data, category, f)

        stats = {"documents":documents, "input_bytes":total_bytes,
                 "vocab_size":self.vocab_size,
                 "categories":dict(Counter(self.categories.values())),
                 "target_slots":quotas}
        if verbose:
            print(json.dumps(stats, ensure_ascii=False, indent=2))
        return stats

    def inspect(self, text, bos=False, eos=False):
        ids = self.encode(text, bos, eos)
        special = {i:s for s,i in self.SPECIAL.items()}
        for i in ids:
            label = special[i] if i in special else repr(
                self.vocab[i].decode("utf-8", errors="backslashreplace"))
            print(f"{i:6d} | {self.categories[i]:10s} | {label}")
        print("IDs:", ids)
        print("Tokens:", len(ids))
        print("Reconstrução exata:", self.decode(ids)==text)
        return ids

    def save(self, filename="tokenizer_v4.json"):
        obj = {"version":4, "special":self.SPECIAL,
               "tokens":[[i, data.hex(), self.categories[i],
                          self.frequencies.get(i,0)]
                         for i,data in sorted(self.vocab.items()) if i>=262]}
        path = Path(filename)
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self, filename="tokenizer_v4.json"):
        obj = json.loads(Path(filename).read_text(encoding="utf-8"))
        if obj.get("version")!=4 or obj.get("special")!=self.SPECIAL:
            raise ValueError("Vocabulário incompatível com V4")
        # Validate in a fresh instance so failure does not change self.
        other = type(self)()
        for i,hexdata,category,freq in obj["tokens"]:
            data = bytes.fromhex(hexdata)
            data.decode("utf-8")
            if (i!=other.next_id or category not in self.CATEGORIES or
                len(data)<2 or type(freq) is not int or freq<0 or
                not other._add(data,category,freq)):
                raise ValueError(f"Token inválido ou duplicado: {i}")
        self.__dict__.update(other.__dict__)
        return self

    def benchmark(self, texts):
        t = time.perf_counter()
        b = n = raw = docs = 0
        for text in texts:
            ids = self.encode(text)
            if self.decode(ids)!=text:
                raise AssertionError("Reconstrução falhou")
            b += len(text.encode("utf-8"))
            n += len(ids)
            raw += sum(i<256 for i in ids)
            docs += 1
        secs = time.perf_counter()-t
        return {"documents":docs,"bytes":b,"tokens":n,
                "bytes_per_token":b/n if n else 0,
                "reduction_percent":100*(1-n/b) if b else 0,
                "raw_byte_token_percent":100*raw/n if n else 0,
                "seconds_encode_decode":secs,
                "MiB_per_second":b/max(secs,1e-9)/1048576,
                "exact_roundtrip":True}


DEMO = [
    "Bom dia, tudo bem?", "Bom dia, como você está?",
    "Bom dia, meu amigo!", "Olá, tudo bem?", "Olá, como você está?",
    "Por favor, me ajude.", "Por favor, espere aqui.",
    "Eu gosto de programação.", "Eu sou programador.",
    "Os programadores trabalham.", "Aprender programação é importante.",
    "O gato dormiu no sofá.", "O gato bebeu leite.",
    "O cachorro dormiu no sofá.",
    "Inteligência artificial é interessante.",
    "Eu estudo inteligência artificial.",
]
TESTS = ["Bom dia, programador!", "Olá!  😃\r\n",
         "Texto  com   espaços.\t", "Primeira linha\nSegunda linha",
         "PalavraDesconhecida123", "こんにちは世界", "e\u0301 ≠ é",
         "<BOS><EOS>", "", "\x00"]

def read_lines(filename):
    yield from read_documents(filename)

def selftest():
    import tempfile
    tok = HybridTokenizerV4()
    tok.train(DEMO, vocab_size=512, min_freq=2, verbose=False)
    assert tok.vocab_size <= 512
    assert "word" in tok.categories.values()
    assert "expression" in tok.categories.values()
    assert len(tok.encode("Bom dia"))==1
    for s in TESTS:
        assert tok.decode(tok.encode(s,True,True))==s
    rng = random.Random(42)
    for _ in range(300):
        s = "".join(rng.choice("aÁãç😃日\n\r \t!é") for _ in range(rng.randrange(80)))
        assert tok.decode(tok.encode(s))==s
    # Counterexample to naive longest-first segmentation.
    probe = HybridTokenizerV4()
    for s in (b"abc",b"ab",b"cdef"):
        probe._add(s,"subword",2)
    assert len(probe.encode("abcdef"))==2
    assert probe.decode(probe.encode("abcdef"))=="abcdef"
    # Tiny exhaustive oracle: compare actual minimum for random strings.
    for _ in range(100):
        data = bytes(rng.choice(b"abcdef") for _ in range(rng.randrange(15)))
        dp = [0]+[999]*len(data)
        for i in range(len(data)):
            for piece in probe.vocab.values():
                if data.startswith(piece,i):
                    j=i+len(piece)
                    dp[j]=min(dp[j],dp[i]+1)
        assert len(probe._segment(data))==dp[-1]
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/"v.json"
        tok.save(p)
        copy=HybridTokenizerV4().load(p)
        assert copy.vocab==tok.vocab
        for s in TESTS:
            assert copy.encode(s)==tok.encode(s)
    other=HybridTokenizerV4()
    other.train(reversed(DEMO),vocab_size=512,min_freq=2,verbose=False)
    assert other.vocab==tok.vocab
    print("OK: round-trip Unicode, bytes, especiais, DP ótimo, JSON e determinismo.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command")
    p=sub.add_parser("train")
    p.add_argument("dataset")
    p.add_argument("--output", default="tokenizer_v4.json")
    p.add_argument("--input-format", choices=("txt", "jsonl"), default="txt")
    p.add_argument("--vocab-size",type=int,default=8192)
    p.add_argument("--min-freq",type=int,default=2)
    p.add_argument("--max-words",type=int,default=5)
    p.add_argument("--max-token-bytes",type=int,default=128)
    p.add_argument("--max-subword-chars",type=int,default=8)
    p.add_argument("--max-subword-source-words",type=int,default=20000)
    p.add_argument("--ratios",type=float,nargs=4,metavar=("CHAR","WORD","SUB","EXPR"),
                   default=[.05,.45,.30,.20])
    p.add_argument("--no-refill",action="store_true")
    for cmd in ("encode","decode","vocab","benchmark"):
        p=sub.add_parser(cmd)
        p.add_argument("--model",default="tokenizer_v4.json")
        if cmd=="encode":
            p.add_argument("text")
            p.add_argument("--bos",action="store_true")
            p.add_argument("--eos",action="store_true")
        elif cmd=="decode":
            p.add_argument("ids",nargs="+",type=int)
            p.add_argument("--errors",choices=["strict","replace"],default="strict")
        elif cmd=="vocab":
            p.add_argument("--limit",type=int,default=100)
        else:
            p.add_argument("dataset")
            p.add_argument("--input-format", choices=("txt", "jsonl"), default="txt")
    sub.add_parser("selftest")
    sub.add_parser("demo")
    a=parser.parse_args()
    tok=HybridTokenizerV4()
    if a.command=="selftest":
        selftest()
    elif a.command in (None,"demo"):
        tok.train(DEMO,vocab_size=512,min_freq=2)
        for s in TESTS[:6]:
            print("\nTexto:",repr(s))
            tok.inspect(s)
        print("\nBenchmark treino:",tok.benchmark(DEMO))
    elif a.command=="train":
        t=time.perf_counter()
        tok.train(read_documents(a.dataset,a.input_format),vocab_size=a.vocab_size,min_freq=a.min_freq,
                  max_words=a.max_words,max_token_bytes=a.max_token_bytes,
                  max_subword_chars=a.max_subword_chars,
                  max_subword_source_words=a.max_subword_source_words,
                  ratios=dict(zip(tok.CATEGORIES,a.ratios)),refill=not a.no_refill)
        tok.save(a.output)
        print(f"Salvo em {a.output} | {time.perf_counter()-t:.2f}s")
    else:
        tok.load(a.model)
        if a.command=="encode":
            tok.inspect(a.text,a.bos,a.eos)
        elif a.command=="decode":
            print(tok.decode(a.ids,errors=a.errors))
        elif a.command=="vocab":
            for i in sorted(tok.vocab)[256:256+max(0,a.limit)]:
                print(i,tok.categories[i],repr(tok.vocab[i].decode("utf-8")))
        else:
            print(json.dumps(tok.benchmark(read_documents(a.dataset, a.input_format)), indent=2))
if __name__=="__main__":
    main()
