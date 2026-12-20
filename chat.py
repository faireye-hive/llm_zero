#!/usr/bin/env python3
"""Teste de modelos NumPy V1/V2, sem PyTorch."""
import argparse
import json
import sys
import numpy as np
from educational_numpy.checkpoint_v2 import load_model
from educational_numpy.sampling import generate_utf8
from educational_numpy.data_v2 import DataV2
from educational_numpy.loss_v2 import evaluate

def make_prompt(tok,text,system=None):
    p=[tok.SPECIAL["<BOS>"]]
    if system is not None:
        p+=[tok.SPECIAL["<SYSTEM>"]]+tok.encode(system)
    return p+[tok.SPECIAL["<USER>"]]+tok.encode(text)+[tok.SPECIAL["<ASSISTANT>"]]

def probability_reporter(tok,limit,stream=None):
    """Report probabilities to stderr without changing the generated text."""
    stream=sys.stderr if stream is None else stream
    special={idx:name for name,idx in tok.SPECIAL.items()}
    def label(idx):
        if idx in special:
            return special[idx]
        piece=tok.vocab[idx]
        try:
            return repr(piece.decode("utf-8"))
        except UnicodeDecodeError:
            return repr(piece)
    def report(step,candidates,base,sample,chosen):
        order=np.argsort(-base,kind="stable")[:limit].tolist()
        chosen_pos=int(np.flatnonzero(candidates==chosen)[0])
        if chosen_pos not in order:
            order.append(chosen_pos)
        print(f"\nPasso {step} | {len(candidates)} tokens válidos | "
              f"escolhido: {label(chosen)} (ID {chosen})",file=stream)
        header="       P válida"
        if sample is not None:
            header+="     P amostra"
        print(header+"     ID  Categoria   Token",file=stream)
        for pos in order:
            idx=int(candidates[pos])
            mark="*" if idx==chosen else " "
            line=f"  {mark} {100*base[pos]:10.4f}%"
            if sample is not None:
                line+=f"    {100*sample[pos]:10.4f}%"
            category=tok.categories.get(idx,"?")
            print(f"{line}   {idx:5d}  {category:10s}  {label(idx)}",file=stream)
        if len(order)<len(candidates):
            remaining=max(0.,1.-float(base[order].sum()))
            line=f"    {100*remaining:10.4f}%"
            if sample is not None:
                line+=f"    {100*max(0.,1.-float(sample[order].sum())):10.4f}%"
            print(f"{line}   demais ({len(candidates)-len(order)})",file=stream)
        print("  * token escolhido",file=stream)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True,help="Pasta V1/V2 ou caminho best.npz/last.npz")
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--chat",help="Pergunta com marcadores USER/ASSISTANT")
    mode.add_argument("--prompt",help="Continuação de texto comum (pré-treino)")
    mode.add_argument("--interactive",action="store_true",help="Perguntas independentes pelo terminal")
    mode.add_argument("--eval-data",help="Pasta de tokens: avalia validação sem alterar pesos")
    p.add_argument("--system",help="Mensagem de sistema opcional; apenas se o modelo foi treinado para isso")
    p.add_argument("--max-new-tokens",type=int,default=64)
    p.add_argument("--temperature",type=float,default=0.)
    p.add_argument("--top-k",type=int,default=40)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--show-probs",type=int,nargs="?",const=10,default=0,
                   metavar="N",help="Exibe os N tokens mais prováveis por passo (padrão: 10 quando ativado; 0 desativa)")
    p.add_argument("--eval-batches",type=int,default=32,help="0 avalia todas as janelas/conversas")
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--examples",type=int,default=6,help="Exemplos de validação gerados")
    a=p.parse_args()
    if min(a.max_new_tokens,a.top_k,a.temperature,a.eval_batches,a.examples,a.show_probs)<0 or a.batch_size<1:
        p.error("Argumentos inválidos")
    model,tok,meta,path=load_model(a.model)
    reporter=probability_reporter(tok,a.show_probs) if a.show_probs else None
    def generate(ids):
        return tok.decode(generate_utf8(model,tok,ids,a.max_new_tokens,
                                       a.temperature,a.top_k,a.seed,on_step=reporter))
    if a.eval_data:
        data=DataV2(a.eval_data,model.cfg.context,
                    long_conversations=meta.get("settings",{}).get("long_conversations","error"))
        if data.identity["tokenizer_sha256"]!=meta["data"]["tokenizer_sha256"]:
            raise ValueError("Dataset com tokenizer incompatível")
        scores=evaluate(model,data,a.batch_size,a.eval_batches,a.seed)
        print(json.dumps(scores,ensure_ascii=False,indent=2))
        if data.sampling=="conversation":
            for i in range(min(a.examples,data.count("val"))):
                seq=data.sequence("val",i).tolist()
                pos=len(seq)-1-seq[::-1].index(tok.SPECIAL["<ASSISTANT>"])
                prompt,target=seq[:pos+1],seq[pos+1:-1]
                answer=generate(prompt)
                print("-"*50)
                print("Contexto:",tok.decode(prompt,skip_special=False))
                print("Esperado:",tok.decode(target))
                print("Gerado:",answer)
    elif a.interactive:
        print(f"Modelo: {path} | digite sair para encerrar. Cada pergunta é independente.")
        while True:
            try:
                q=input("Você: ")
            except (EOFError,KeyboardInterrupt):
                break
            if q.strip().lower() in ("sair","exit","quit"):
                break
            if q.strip():
                try:
                    print("IA:",generate(make_prompt(tok,q,a.system)))
                except ValueError as e:
                    print("Erro:",e)
    elif a.chat is not None:
        print(generate(make_prompt(tok,a.chat,a.system)))
    else:
        print(a.prompt+generate(tok.encode(a.prompt,bos=True)))

if __name__=="__main__":
    main()
