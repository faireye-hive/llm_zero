# Trainer NumPy V5

A V5 usa o autograd do projeto. O comando direto começa com uma passagem,
escala residual 1 e MDL desligado. Cada alteração pode ser avaliada separadamente.
A V4 continua acessível por `python3 -m educational_numpy.train_v4`.

Para treinar perguntas e respostas, chat com histórico, código e raciocínio, siga a [oficina com notebooks para Kaggle e Colab](OFICINA_V5.md).

## 1. Treinar e retomar

Execute na raiz. Se faltarem os tokens, siga a [preparação de texto](PRETREINO_CONTINUACAO.md).
Reserve antes um TXT independente de treino, validação e treino do tokenizador.
Prefira temas, famílias de frases ou fontes inteiras fora do desenvolvimento.

```bash
python3 -m pip install -r requirements-numpy.txt
bash scripts/run_v5.sh tokens/pretrain-v1 checkpoints/pretrain-v5
```

O atalho começa do zero por 5.000 passos. Usa duas camadas físicas, duas
passagens por camada, dimensão 48, quatro cabeças, FFN 96, contexto de 16 a
64 tokens, dropout 0,1, isolamento entre documentos e validação integral.
O calendário de LR usa cosseno. O número de alvos por passo aumenta no currículo.
Um contexto de 64 pode incluir várias frases isoladas, sem atenção entre elas.

Para continuar de onde parou, use a mesma saída e o mesmo dataset.

```bash
bash scripts/run_v5.sh tokens/pretrain-v1 checkpoints/pretrain-v5 --resume
# Se já terminou e quiser chegar a 7.000 passos no total
STEPS=7000 bash scripts/run_v5.sh tokens/pretrain-v1 checkpoints/pretrain-v5 --resume
```

O estado do AdamW, o passo do scheduler, os contadores e a média móvel
do MDL são recuperados de `last.npz`. O horizonte do LR permanece o original.
`best.npz` usa a menor loss de validação nos passos agendados. Evite avaliar
apenas no fim de uma execução curta. O campo `best_step` indica o passo
selecionado. Se continuar em zero, o melhor arquivo ainda contém os pesos
iniciais. Inspecione a validação e compare com `last.npz`. Em corpus muito
repetitivo, confira se o tokenizador aprendeu expressões longas que não
aparecem como tokens quando você digita só o começo da frase. Para um ensaio de poucos passos, use
`--eval-every 1` diretamente no módulo.

## 2. Comparar com a V4

Para copiar apenas as dimensões de um modelo antigo e iniciar pesos
aleatórios, use `--arch-from`. Para importar os pesos use `--init-from` com o
mesmo tokenizador e os mesmos blocos físicos. Só `--resume` retoma o otimizador.

```bash
python3 -m educational_numpy.train_v5 \
  --data tokens/pretrain-v1 --arch-from checkpoints/pretrain-v3-zero/best.npz \
  --output checkpoints/v5-variational --steps 5000 --schedule-steps 5000 \
  --repeats 2 --residual-scale 0.70710678 --batch-size 4 --grad-accum-steps 2 \
  --mdl-mode variational --mdl-weight 0.005 --mdl-warmup-steps 500 --adaptive-mdl \
  --packed-document-isolation --eval-batches 0 --eval-every 200 --monitor-every 200
```

Este é um experimento adicional. Para estudar uma mudança por vez, faça um
controle com `--repeats 1 --residual-scale 1 --mdl-mode none`, sem
`--adaptive-mdl`, em uma saída nova. Compare com duas passagens, depois
varie o MDL. Mantenha o contexto e os dados iguais. Compare também tempo,
`seen_targets`, `seen_bytes`, perplexidade e bits por byte. Se alterar a
tokenização, compare os mesmos textos por byte. A profundidade virtual
determina o número de caches KV e o trabalho de atenção.

| Opção | Efeito |
|---|---|
| `--layers L --repeats R` | Existem L blocos diferentes. O modelo aplica a pilha R vezes, somando os gradientes de todos os usos. |
| `--residual-scale S` | Multiplica as saídas da atenção e da FFN antes da soma residual. O valor 0,707 é uma hipótese para duas passagens. |
| `--halt-threshold T` | Após cada passagem, congela tokens cuja mudança RMS relativa seja até T. O valor zero desliga o recurso. |
| `--curriculum-start X --curriculum-steps N` | Crescimento linear de X até o contexto máximo no passo N. Em chat, seleciona conversas inteiras que caibam no limite. |
| `--adaptive-mdl` | Multiplica o peso após warmup por um fator entre 0,1 e 1 conforme a queda da loss de treino. |
| `--sparsity-l1 A` | Após AdamW reduz o módulo de cada peso das matrizes dos blocos em LR × A, até zero. Preserva embeddings e normas. |
| `--monitor-every N` | Evento `layers` em `metrics.jsonl` a cada N passos, com RMS, fração ativa e tempo por passagem e microbatch, além da norma do gradiente antes do clipping por bloco físico. |

A parada usa uma máscara local, sem gradiente na decisão. A FFN omite os
tokens inativos, mas a atenção permanece densa para manter chaves e valores
disponíveis. Há custo de selecionar linhas. Não há garantia de aceleração.
O limiar compara a mudança quadrática média com T² vezes a média quadrática
da entrada acrescida de norm_eps. A regra é heurística, sem roteador treinável.
A esparsidade também usa matrizes densas e não entra na loss reportada.

O MDL adaptativo usa a primeira loss como referência e EMA com coeficiente
0,02. O fator é 0,1 + 0,9 × max(0, 1 − EMA / max(loss inicial, 1e-12)).
É uma heurística de treino. A validação mantém o contexto integral, sem
dropout ou ruído nos pesos, e mede a previsão separadamente do custo MDL.

## 3. Avaliar texto

```bash
python3 chat.py --model checkpoints/pretrain-v5 --prompt "A criança brinca" --max-new-tokens 24
python3 chat.py --model checkpoints/pretrain-v5 --eval-data tokens/pretrain-v1 \
  --packed-eval once --packed-document-isolation --eval-batches 0
python3 -m educational_numpy.test_text --model checkpoints/pretrain-v5 \
  --data tokens/pretrain-v1 --test dataset/teste-inedito.txt --examples 30
```

O último comando requer o checkpoint original com identificação dos dois
conjuntos. Lê um documento por linha e exclui linhas vazias. Recusa repetições
no teste e documentos inteiros presentes no treino ou na validação após NFC,
uniformização de espaços e caixa. Pontua cada alvo uma vez, isolando documentos.
`generated_train_document_matches` conta quantas gerações não vazias, junto com
seus prefixos, reproduzem um documento inteiro do treino. O indicador pode
incluir coincidências banais e não detecta paráfrases, cópias parciais nem
sobreposição com fases anteriores de pré-treino. O teste externo deve caber em RAM.
Use a validação para escolher hiperparâmetros e reserve o teste para o fim.

## 4. Paridade sem sequências compartilhadas

O teste abaixo independe do corpus em português. Compara duas camadas
independentes com uma camada usada duas vezes.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for layers in 2 1; do
  python3 -m educational_numpy.parity_benchmark \
    --modes none variational --seeds 42 43 44 --steps 1000 \
    --max-train-length 4 --max-test-length 8 --train-examples 4096 \
    --holdout-fraction 0.2 --exhaustive-ood --mdl-weight 0.005 --adaptive-mdl \
    --layers "$layers" --repeats "$((2/layers))" --residual-scale 0.707 \
    --curriculum-start 2 --curriculum-steps 400 --log-every 500 \
    | tee "paridade-v5-$layers.log"
done
grep '"event": "parity_summary"' paridade-v5-*.log
```

Com a reserva ativada, cada tamanho de 2 a 4 contribui com pelo menos um
exemplo de cada rótulo. Os dois casos de 1 bit ficam no treino. Assim, 22
sequências distintas alimentaram o treino e 8 ficaram reservadas por seed.
A enumeração exaustiva cobre as 480 sequências de 5 a 8 bits e tem limite
de 16 bits. Sem reserva, o protocolo antigo continua disponível. Quando
todos os exemplos já ocorreram, `same_length_unseen` é nulo.

A métrica `ood` dá um voto por exemplo. `ood_length_macro_accuracy` dá um
voto por comprimento avaliado. Consulte `ood_by_length` para saber onde errou.
O resumo usa desvio padrão amostral entre seeds. Cada seed varia a inicialização,
a ordem dos lotes e a reserva. As condições de mesma seed usam a mesma divisão.

### Ensaio local em CPU, NumPy 2.3.5

Médias de acurácia binária de três seeds com os comandos acima.

| Blocos × passagens | MDL | Parâmetros da rede | Inéditas 1–4 | OOD por exemplo | OOD por comprimento |
|---|---|---:|---:|---:|---:|
| 2 × 1 | Desligado | 29.024 | 83,33% | 48,40% | 50,81% |
| 2 × 1 | Variacional adaptativo | 29.024 | 83,33% | 45,83% | 50,16% |
| 1 × 2 | Desligado | 18.720 | 87,50% | 46,60% | 53,35% |
| 1 × 2 | Variacional adaptativo | 18.720 | 62,50% | 52,15% | 51,53% |

Uma das três execuções recursivas variacionais também teve dificuldade no
treino. A média de treino dessa condição ficou em 83,04%. A inicialização
residual depende do número de blocos físicos. Poucos exemplos reservados,
três seeds e a variação entre execuções limitam a interpretação. Os números
ainda não demonstram solução geral da paridade ou melhoria em português.

## 5. Verificar a instalação

```bash
python3 -m unittest discover -s tests -p 'test_numpy_v5.py' -v
python3 -m unittest discover -s tests -v
```

A suíte V5 inclui teste de gradiente por diferença finita, causalidade,
cache KV, reinício exato, compatibilidade com V4, quantização e teste externo.
Os testes específicos do PyTorch são ignorados quando a biblioteca está ausente.
