#!/usr/bin/env python3
"""Teste de modelos NumPy V1/V2/V3/V4/V5, sem PyTorch."""
import argparse
import json
import sys
import numpy as np
from educational_numpy.checkpoint_v2 import load_model
from educational_numpy.dialogue import prompt_with_history
from educational_numpy.sampling import generate_utf8
from educational_numpy.search import beam_search, predict_words, requires_word_separator, score_path
from educational_numpy.data_v2 import DataV2
from educational_numpy.completion_probes import heldout_completions
from educational_numpy.training_v3 import evaluate_v3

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

def completion_diagnostic(tokens, reason, trimmed=0):
    ngrams=[tuple(tokens[i:i+3]) for i in range(max(0,len(tokens)-2))]
    repeats=len(ngrams)-len(set(ngrams))
    print(f"Diagnóstico: parada={reason}; tokens gerados={len(tokens)}; "
          f"trigramas de tokens repetidos={repeats}/{len(ngrams)}; "
          f"tokens UTF-8 incompletos descartados={trimmed}",file=sys.stderr)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True,help="Pasta V1/V2/V3/V4/V5 ou NPZ de pesos")
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--chat",help="Pergunta com marcadores USER/ASSISTANT")
    mode.add_argument("--prompt",help="Continuação de texto comum (pré-treino)")
    mode.add_argument("--interactive",action="store_true",help="Perguntas independentes pelo terminal")
    mode.add_argument("--dialogue",action="store_true",help="Conversa com histórico em memória. /limpar reinicia")
    mode.add_argument("--score",action="append",metavar="TEXTO",
                      help="Compara textos/continuações; repita para vários candidatos")
    mode.add_argument("--eval-data",help="Pasta de tokens: avalia validação sem alterar pesos")
    p.add_argument("--system",help="Mensagem de sistema opcional; apenas se o modelo foi treinado para isso")
    p.add_argument("--diagnose",action="store_true",help="Explica a parada e a repetição da geração em stderr, sem mudar a decodificação")
    p.add_argument("--max-new-tokens",type=int,default=64)
    p.add_argument("--temperature",type=float,default=0.)
    p.add_argument("--top-k",type=int,default=40)
    p.add_argument("--kv-cache", action=argparse.BooleanOptionalAction, default=True,
                   help="Usa cache KV na geração normal; --no-kv-cache compara o cálculo completo")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--show-probs",type=int,nargs="?",const=10,default=0,
                   metavar="N",help="Exibe os N tokens mais prováveis por passo (padrão: 10 quando ativado; 0 desativa)")
    p.add_argument("--beam-width",type=int,default=1,help="1 mantém geração normal; >1 busca vários caminhos")
    p.add_argument("--show-beams",type=int,nargs="?",const=5,default=0,metavar="N",
                   help="Exibe até N caminhos finais de beam search")
    p.add_argument("--length-penalty",type=float,default=0.,
                   help="Normalização opcional do ranking de beam search (0: log P acumulado)")
    p.add_argument("--predict-words",type=int,nargs="?",const=10,default=0,metavar="N",
                   help="Prevê N próximas palavras completas em vez de gerar")
    p.add_argument("--word-beam-width",type=int,default=32,help="Caminhos ativos na previsão de palavras")
    p.add_argument("--word-max-tokens",type=int,default=8,help="Limite de tokens na previsão de palavras")
    p.add_argument("--score-prefix",help="Prefixo fixo para todas as continuações de --score")
    p.add_argument("--score-eos",action="store_true",help="Inclui a probabilidade de EOS no --score")
    p.add_argument("--eval-batches",type=int,default=32,help="0 avalia todas as janelas/conversas")
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--examples",type=int,help="Exemplos qualitativos: no pré-treino compara prefixo e continuação real da validação (padrão: 0 para texto, 6 para conversa)")
    p.add_argument("--packed-eval",choices=("once","windows"),help="Sobrescreve o protocolo da validação de texto; somente com --eval-data")
    p.add_argument("--packed-document-isolation",action=argparse.BooleanOptionalAction,
                   default=None,help="Sobrescreve o isolamento por documento na validação packed")
    a=p.parse_args()
    if (min(a.max_new_tokens,a.top_k,a.temperature,a.eval_batches,a.examples or 0,
            a.show_probs,a.show_beams,a.predict_words,a.length_penalty)<0
            or min(a.batch_size,a.beam_width,a.word_beam_width,a.word_max_tokens)<1
            or not np.isfinite([a.temperature,a.length_penalty]).all()):
        p.error("Argumentos inválidos")
    if (a.packed_eval or a.packed_document_isolation is not None) and not a.eval_data:
        p.error("Opções de avaliação packed requerem --eval-data")
    if a.diagnose and (a.score or a.predict_words):
        p.error("--diagnose é para geração, não score ou previsão de palavras")
    use_beam=a.beam_width>1 or bool(a.show_beams) or a.length_penalty>0
    if a.predict_words and a.prompt is None and a.chat is None:
        p.error("--predict-words requer --prompt ou --chat")
    if (a.score is not None or a.predict_words or use_beam) and a.temperature!=0:
        p.error("Beam, palavras e score usam distribuição completa (sem amostragem)")
    if use_beam and (a.score is not None or a.predict_words):
        p.error("Escolha beam search, previsão de palavras ou score")
    if a.score is None and (a.score_prefix is not None or a.score_eos):
        p.error("--score-prefix e --score-eos requerem --score")
    if a.predict_words and a.show_probs:
        p.error("--predict-words mostra massas de palavras; não combine com --show-probs")
    model,tok,meta,path=load_model(a.model)
    reporter=probability_reporter(tok,a.show_probs) if a.show_probs else None
    def generate(ids):
        if not use_beam:
            endings=[]
            result=generate_utf8(model,tok,ids,a.max_new_tokens,a.temperature,a.top_k,a.seed,
                                 on_step=reporter,on_finish=(lambda r,n:endings.append((r,n))) if a.diagnose else None,
                                 use_cache=a.kv_cache)
            if a.diagnose:
                completion_diagnostic(result,*endings[0])
            return tok.decode(result)
        beams=beam_search(model,tok,ids,a.max_new_tokens,a.beam_width,a.length_penalty)
        if not beams:
            raise ValueError("Nenhum caminho UTF-8 completo encontrado")
        if a.show_beams:
            print("\nBeam Search | caminhos encontrados (P válida acumulada)",file=sys.stderr)
            for i,b in enumerate(beams[:a.show_beams],1):
                ending="EOS" if b.ended else "sem EOS"
                print(f"{i:3d} | {100*b.probability:12.6g}% | log P {b.log_probability:.5f}"
                      f" | rank {b.rank(a.length_penalty):.5f} | {len(b.ids)} tokens"
                      f" | {ending} | {tok.decode(b.ids)!r}",file=sys.stderr)
        best=beams[0]
        if reporter:
            score_path(model,tok,ids,best.ids,on_step=reporter)
        if a.diagnose:
            emitted=best.ids[:-1] if best.ended else best.ids
            reason="eos" if best.ended else ("token_budget" if len(emitted)==a.max_new_tokens else "beam_utf8_fallback")
            completion_diagnostic(emitted,reason)
        return tok.decode(best.ids)
    if a.score is not None:
        prefix=tok.encode(a.score_prefix or "",bos=True)
        scored=[]
        for candidate in a.score:
            target=tok.encode(candidate,eos=a.score_eos)
            if not target:
                p.error("Candidato vazio sem --score-eos")
            if reporter:
                print(f"\nScore de {candidate!r}",file=sys.stderr)
            result=score_path(model,tok,prefix,target,on_step=reporter)
            scored.append((candidate,result))
        print("Score: P do caminho tokenizado (UTF-8 válido, temperatura 1, sem top-k)")
        print(f"Prefixo: {(a.score_prefix or '')!r} | EOS: {'sim' if a.score_eos else 'não'}")
        print("       P caminho       log P    tokens    NLL/token       PPL  Texto")
        for candidate,result in sorted(scored,key=lambda item:-item[1].log_probability):
            print(f"{100*result.probability:15.6g}%  {result.log_probability:10.5f}"
                  f"  {len(result.ids):8d}  {result.mean_nll:11.5f}  "
                  f"{result.perplexity:8.3g}  {candidate!r}")
        print("Ordem por log P acumulado; não são percentuais normalizados entre textos.")
    elif a.predict_words:
        ids=(tok.encode(a.prompt,bos=True) if a.prompt is not None
             else make_prompt(tok,a.chat,a.system))
        # A continuation directly concatenated to the prompt's last word
        # is not a new word. A trailing space or ASSISTANT allows either.
        require_separator=requires_word_separator(a.prompt) if a.prompt is not None else False
        result=predict_words(model,tok,ids,a.word_beam_width,a.word_max_tokens,require_separator)
        ranked=sorted(result.words.items(),key=lambda item:(-item[1],item[0]))
        print("Próximas palavras | P encontrada (limite inferior)")
        for i,(word,mass) in enumerate(ranked[:a.predict_words],1):
            print(f"{i:3d} | {100*mass:12.6g}% | {word!r}")
        others=sum(mass for _,mass in ranked[a.predict_words:])
        print(f"Demais palavras encontradas: {100*others:.6f}%")
        print(f"Sem nova palavra inicial:    {100*result.no_word_mass:.6f}%")
        print(f"Massa podada (beam):         {100*result.pruned_mass:.6f}%")
        print(f"Massa sem fim de palavra:    {100*result.unfinished_mass:.6f}% (limite de tokens)")
        print(f"Total resolvido:             {100*(result.word_mass+result.no_word_mass):.6f}%")
    elif a.eval_data:
        settings=meta.get("settings",{})
        isolation=(settings.get("packed_document_isolation",False)
                   if a.packed_document_isolation is None else a.packed_document_isolation)
        data=DataV2(a.eval_data,model.cfg.context,
                    sampling=settings.get("sampling","auto"),
                    long_conversations=settings.get("long_conversations","error"),
                    packed_eval=a.packed_eval or settings.get("packed_eval","windows"),
                    packed_document_isolation=isolation)
        if data.identity["tokenizer_sha256"]!=meta["data"]["tokenizer_sha256"]:
            raise ValueError("Dataset com tokenizer incompatível")
        scores=evaluate_v3(model,data,a.batch_size,a.eval_batches,a.seed)
        scores["eval_protocol"]=data.packed_eval if data.sampling=="packed" else data.sampling
        scores["packed_document_isolation"]=data.packed_document_isolation
        if data.sampling=="conversation":
            scores["turn_end"]=data.turn_end
        print(json.dumps(scores,ensure_ascii=False,indent=2))
        if data.sampling=="conversation":
            for i in range(min(6 if a.examples is None else a.examples,data.count("val"))):
                seq=data.sequence("val",i).tolist()
                pos=len(seq)-1-seq[::-1].index(tok.SPECIAL["<ASSISTANT>"])
                prompt,target=seq[:pos+1],seq[pos+1:-1]
                answer=generate(prompt)
                print("-"*50)
                print("Contexto:",tok.decode(prompt,skip_special=False))
                print("Esperado:",tok.decode(target))
                print("Gerado:",answer)
        elif a.examples and data.manifest.get("format")!="chat_role_ids_v1":
            total=0
            for prompt,target in heldout_completions(tok,data.arrays["val"],model.cfg.context,a.examples):
                answer=generate(prompt)
                total+=1
                print("-"*50)
                # repr makes leading spaces, line breaks and empty generations visible.
                print("Prefixo:",repr(tok.decode(prompt)))
                print("Referência:",repr(tok.decode(target)))
                print("Continuação:",repr(answer))
            if not total:
                print("Nenhum documento de validação tem prefixo e continuação elegíveis.",file=sys.stderr)
    elif a.interactive or a.dialogue:
        history = []
        note = "Histórico local. /limpar reinicia." if a.dialogue else "Cada pergunta é independente."
        print(f"Modelo: {path} | digite sair para encerrar. {note}")
        while True:
            try:
                q=input("Você: ")
            except (EOFError,KeyboardInterrupt):
                break
            if q.strip().lower() in ("sair","exit","quit"):
                break
            if q.strip():
                try:
                    if a.dialogue and q.strip() == "/limpar":
                        history.clear()
                        print("Histórico apagado.")
                        continue
                    ids, kept = prompt_with_history(tok, q, history, model.cfg.context, a.system)
                    answer = generate(ids)
                    if a.dialogue:
                        if kept < len(history):
                            print("Os turnos mais antigos saíram do contexto.", file=sys.stderr)
                        history = history[-kept:] if kept else []
                        if answer.strip():
                            history.append((q, answer))
                    print("IA:", answer)
                except ValueError as e:
                    print("Erro:",e)
    elif a.chat is not None:
        print(generate(make_prompt(tok,a.chat,a.system)))
    else:
        print(a.prompt+generate(tok.encode(a.prompt,bos=True)))

if __name__=="__main__":
    main()
