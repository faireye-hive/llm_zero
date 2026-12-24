"""Fast, exact TXT preparation for the LLM Zero V4 Wikipedia pipeline.

Requires a C++17 compiler. Uses the original tokenizer trie and identical DP
tie-breaking; produces the same little-endian uint32 stream as prepare_dataset.
Input is the already-cleaned, nonblank, LF-separated Wikipedia split.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_dataset import sha256
from split_dataset import document_key, indexed_digest
from tokenizer_v4 import HybridTokenizerV4

CPP = r"""
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
using namespace std;
int main(int argc, char** argv) {
    try {
        if(argc != 7) throw runtime_error("usage trie input start stop output stats");
        ifstream model(argv[1], ios::binary);
        uint32_t nodes=0;
        model.read(reinterpret_cast<char*>(&nodes),4);
        if (!model || !nodes) throw runtime_error("trie invalid");
        vector<int32_t> children(size_t(nodes)*256), terminals(nodes);
        model.read(reinterpret_cast<char*>(children.data()),children.size()*4);
        model.read(reinterpret_cast<char*>(terminals.data()),terminals.size()*4);
        if(!model) throw runtime_error("trie truncated");
        ifstream in(argv[2], ios::binary);
        ofstream out(argv[5], ios::binary);
        uint64_t start=stoull(argv[3]), stop=stoull(argv[4]), pos=start, docs=0, toks=0;
        in.seekg(start);
        if(!in || !out) throw runtime_error("cannot open input/output");
        string line; vector<int> cost, raw, chosen, ends;
        vector<uint32_t> output;
        auto report=chrono::steady_clock::now();
        while(pos<stop && getline(in,line)) {
            if(!in.eof()) line.push_back('\n');
            pos+=line.size();
            if(pos>stop) throw runtime_error("invalid partition boundary");
            if(line.empty()) throw runtime_error("empty document");
            int n=int(line.size());
            cost.resize(n+1); raw.resize(n+1); chosen.resize(n); ends.resize(n);
            cost[n]=raw[n]=0;
            for(int i=n-1;i>=0;--i) {
                int node=0, best_cost=n+1, best_raw=n+1, best_end=0;
                for(int j=i;j<n;++j) {
                    node=children[size_t(node)*256+static_cast<unsigned char>(line[j])];
                    if(node<0) break;
                    int id=terminals[node];
                    if(id<0) continue;
                    int c=1+cost[j+1], r=(id<256)+raw[j+1], e=j+1;
                    if(c<best_cost || (c==best_cost && (r<best_raw || (r==best_raw && e>best_end)))) {
                        best_cost=c; best_raw=r; best_end=e; chosen[i]=id; ends[i]=e;
                    }
                }
                if(best_end<=i) throw runtime_error("no segment");
                cost[i]=best_cost; raw[i]=best_raw;
            }
            output.clear(); output.push_back(257);
            for(int i=0;i<n;i=ends[i]) output.push_back(uint32_t(chosen[i]));
            output.push_back(258);
            out.write(reinterpret_cast<char*>(output.data()),output.size()*4);
            if(!out) throw runtime_error("write failed (disk?)");
            ++docs; toks+=output.size();
            if(chrono::duration<double>(chrono::steady_clock::now()-report).count()>=10) {
                cout<<"[encode "<<start<<"] "<<(pos-start)/1048576.0<<"/"<<(stop-start)/1048576.0<<" MiB | "<<docs<<" docs | "<<toks<<" tokens"<<endl;
                report=chrono::steady_clock::now();
            }
        }
        if(pos!=stop) throw runtime_error("input truncated");
        out.close(); if(!out) throw runtime_error("write failed");
        ofstream stats(argv[6]);
        stats<< "{\"documents\":"<<docs<<",\"tokens\":"<<toks<<",\"text_bytes\":"<<(pos-start)<<"}\n";
        if(!stats) throw runtime_error("stats write failed");
        cout<<"[encode "<<start<<"] concluido: "<<docs<<" docs, "<<toks<<" tokens"<<endl;
        return 0;
    } catch(const exception& e) { cerr<<e.what()<<endl; return 1; }
}
"""

def audit(train, val):
    """Index only validation (small), instead of SQLite for 12M training rows."""
    vv = set()
    for f, name in ((val, "val"), (train, "train")):
        size = f.stat().st_size
        done = 0
        t = time.monotonic()
        with f.open("rb") as stream:
            for line in stream:
                text = line.decode("utf-8")
                if b"\r" in line or not line.endswith(b"\n") or not text.strip():
                    raise ValueError("Esperado TXT limpo, não vazio e LF por documento")
                key = indexed_digest(document_key(text))
                if name == "val":
                    vv.add(key)
                elif key in vv:
                    raise ValueError("Sobreposição normalizada encontrada entre train e val")
                done += len(line)
                now = time.monotonic()
                if now-t >= 10:
                    print(f"Auditoria {name}: {done/2**20:.1f}/{size/2**20:.1f} MiB ({done/max(size,1):.1%})", flush=True)
                    t = now
        print(f"Auditoria {name}: concluída ({size/2**20:.1f} MiB)", flush=True)

def export_trie(tok, path):
    nodes = [tok._trie]
    indices = {id(tok._trie):0}
    for node in nodes:
        for key, child in node.items():
            if key != -1 and id(child) not in indices:
                indices[id(child)] = len(nodes)
                nodes.append(child)
    children = np.full((len(nodes),256),-1,dtype="<i4")
    terminal = np.full(len(nodes),-1,dtype="<i4")
    for idx,node in enumerate(nodes):
        for key, child in node.items():
            if key == -1:
                terminal[idx]=child
            else:
                children[idx,key]=indices[id(child)]
    with path.open("wb") as f:
        np.asarray([len(nodes)],dtype="<u4").tofile(f)
        children.tofile(f)
        terminal.tofile(f)

def boundaries(source, workers):
    size=source.stat().st_size
    points=[0]
    with source.open("rb") as f:
        for n in range(1, workers):
            f.seek(size*n//workers)
            f.readline()
            points.append(f.tell())
    return sorted(set(points+[size]))

def encode(exe, trie, source, dest, work, workers):
    cuts=boundaries(source,workers)
    jobs=[]
    try:
        for i,(lo,hi) in enumerate(zip(cuts,cuts[1:])):
            part=work/f"part-{i}.bin"
            stats=work/f"part-{i}.json"
            jobs.append((subprocess.Popen([str(exe),str(trie),str(source),str(lo),str(hi),str(part),str(stats)]),part,stats))
        for proc,_,_ in jobs:
            if proc.wait()!=0:
                raise RuntimeError("Worker de tokenização falhou")
    finally:
        for proc,_,_ in jobs:
            if proc.poll() is None: proc.terminate()
        for proc,_,_ in jobs:
            if proc.poll() is None: proc.wait()
    total={"tokens":0,"documents":0,"text_bytes":0}
    with dest.open("wb") as out:
        for _,part,stats in jobs:
            s=json.loads(stats.read_text())
            if part.stat().st_size != 4*s["tokens"]:
                raise ValueError("Binário parcial inconsistente")
            for key in total: total[key]+=s[key]
            with part.open("rb") as f: shutil.copyfileobj(f,out,8*2**20)
            part.unlink()
            stats.unlink()
    if total["documents"]==0 or total["text_bytes"]!=source.stat().st_size:
        raise ValueError("Corpus incompleto")
    return {**total,"sha256":sha256(dest),"source_sha256":sha256(source)}

def prepare(train,val,tokenizer,output,workers):
    train,val,tokenizer,output=map(lambda p:Path(p).resolve(),(train,val,tokenizer,output))
    if sys.byteorder!="little": raise RuntimeError("Requer CPU little-endian")
    if output.exists(): raise FileExistsError(output)
    if train==val or sha256(train)==sha256(val): raise ValueError("Treino e validação iguais")
    if workers<1: raise ValueError("workers deve ser positivo")
    output.parent.mkdir(parents=True,exist_ok=True)
    tok=HybridTokenizerV4().load(tokenizer)
    audit(train,val)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        tmp=Path(tmp); stage=tmp/"prepared"; stage.mkdir()
        shutil.copyfile(tokenizer,stage/"tokenizer_v4.json")
        src,exe,trie=tmp/"encode.cpp",tmp/"encode",tmp/"trie.bin"
        src.write_text(CPP,encoding="utf-8")
        cxx=shutil.which("g++") or shutil.which("clang++")
        if not cxx: raise RuntimeError("Compilador C++ não encontrado; use prepare_dataset.py")
        subprocess.run([cxx,"-std=c++17","-O3",str(src),"-o",str(exe)],check=True)
        export_trie(tok,trie)
        manifest={"version":1,"dtype":"<u4","vocab_size":tok.vocab_size,
                  "tokenizer_sha256":sha256(stage/"tokenizer_v4.json"),
                  "document_policy":"nonblank UTF-8 line; exact line ending; BOS/EOS",
                  "overlap_check":{"group_by":"normalized","overlapping_validation_documents":0}}
        for name,source in (("train",train),("val",val)):
            print(f"Tokenizando {name} com {workers} workers: {source.stat().st_size/2**20:.1f} MiB",flush=True)
            manifest[name]=encode(exe,trie,source,stage/f"{name}.bin",tmp,workers)
        (stage/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
        stage.rename(output)
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("train","val","tokenizer","output"):
        p.add_argument("--"+key,required=True)
    p.add_argument("--workers",type=int,default=min(4,len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else os.cpu_count() or 1))
    a=p.parse_args()
    print(json.dumps(prepare(a.train,a.val,a.tokenizer,a.output,a.workers),indent=2),flush=True)
