# Pré-treino para completar texto em português

Use **`chat.py --prompt`** para um modelo de pré-treino. `--chat` coloca tokens
de usuário e assistente, que só fazem sentido depois de treino conversacional.

> **Novo:** [receita de 283 mil parâmetros com treino misto 50/50, avaliação e retomada](#0a-receita-recomendada-após-os-ensaios-de-capacidade-e-replay).

## 0. Passo a passo: do `pre.txt` a um checkpoint de 5.000 passos

Este caminho usa NumPy na CPU. Comece na raiz do repositório, com o ambiente
Python já configurado (`python3 -m pip install -r requirements-numpy.txt` se
faltar NumPy).

**Se o treino já terminou:** pule direto para “Testar o checkpoint”.  
**Se `tokens/pre-limpo-v1/manifest.json` já existe e foi criado com sucesso:**
pule a preparação e rode só o treino.

### Preparar o texto uma vez

Use um arquivo UTF-8, uma frase ou documento por linha. Se ainda não tiver
uma cópia limpa, rode:

```bash
python3 scripts/deduplicar_frases.py dataset/pre.txt --dry-run
python3 scripts/deduplicar_frases.py dataset/pre.txt --output dataset/pre-limpo.txt
```

A simulação não grava; o segundo comando mantém a primeira ocorrência de cada
frase repetida e não altera o original. Se você já tiver `dataset/pre-limpo.txt`,
comece pelo comando abaixo. Se não quiser limpar, passe `dataset/pre.txt`:

```bash
python3 split_dataset.py dataset/pre-limpo.txt --output dataset/split-pre-novo --val-fraction 0.10 --seed 42 &&
python3 tokenizer_v4.py train dataset/split-pre-novo/train.txt --vocab-size 1024 --min-freq 2 --max-words 5 --output dataset/split-pre-novo/tokenizer_v4.json &&
python3 prepare_dataset.py --train dataset/split-pre-novo/train.txt --val dataset/split-pre-novo/val.txt --tokenizer dataset/split-pre-novo/tokenizer_v4.json --output tokens/pre-limpo-v1 --check-overlap
```

Cada etapa deve terminar antes da próxima. Se o split já existe e é o que
você quer usar, não o recrie: siga para a primeira etapa que ainda falta. Se
o erro disser que o tokenizer não existe, passe o arquivo que acabou de ser
gerado. O tokenizer é treinado só em `train.txt`. Um tokenizer novo serve para
treinar do zero, não para reutilizar os pesos de outro tokenizer.

### Treinar do zero

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python3 -m educational_numpy.train_v4 --data tokens/pre-limpo-v1 --output checkpoints/pre-limpo-v4 --steps 5000 --dim 48 --layers 2 --heads 4 --hidden-dim 96 --context 64 --batch-size 4 --grad-accum-steps 2 --lr 0.003 --min-lr 0.0003 --warmup-steps 100 --loss-mode all --mdl-mode none --packed-document-isolation --eval-every 500 --save-every 500
```

Ao final, `last.npz` é o checkpoint mais recente, e `best.npz` é o escolhido
pela métrica de validação. Use `last.npz` para retomar; compare também
`best.npz` quando for testar a qualidade.

### Retomar ou treinar mais passos

Mantenha a mesma pasta de saída e os mesmos tokens. Se o treino parou antes
de terminar, rode:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python3 -m educational_numpy.train_v4 --data tokens/pre-limpo-v1 --output checkpoints/pre-limpo-v4 --resume --steps 5000 --save-every 500
```

Se os 5.000 passos já terminaram e você quer **mais 3.000**, troque
`--steps 5000` por **`--steps 8000`**. O número é o objetivo total, não o
número de passos extras. A retomada carrega `last.npz` e preserva o otimizador
e o agendamento original da taxa de aprendizado. No exemplo acima, depois
do passo 5.000 ela permanece em `0.0003`. Não tente mudar esse agendamento
com `--resume`.

O mesmo vale para o ajuste de conversas: se o treino da próxima seção já tem
300 passos, este comando vai até 600 sem iniciar outro modelo:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python3 -m educational_numpy.train_v4 --data tokens/conversas-pre-limpo-v1 --output checkpoints/conversas-pre-limpo-v1 --resume --steps 600 --save-every 50
```

Se mudar os dados, gere outra pasta de tokens: editar o TXT não altera os
binários já criados. Para iniciar outra fase com dados novos ou uma nova
taxa de aprendizado, use uma pasta de saída nova e `--init-from` apontando
para o checkpoint anterior, **sem** `--resume`. Isso reaproveita os pesos
(quando arquitetura e tokenizer são iguais), mas reinicia o otimizador.

### Testar o checkpoint

```bash
python3 chat.py --model checkpoints/pre-limpo-v4/best.npz --prompt 'A padaria fica' --max-new-tokens 24
python3 chat.py --model checkpoints/pre-limpo-v4/best.npz --eval-data tokens/pre-limpo-v1 --packed-eval once --packed-document-isolation --eval-batches 0 --examples 8 --max-new-tokens 24 --diagnose
```

No pré-treino, use `--prompt`: o modelo tenta continuar o texto, não responder
como assistente. Compare `best.npz` e `last.npz` em vários prefixos que nenhum
dos dois viu. Uma continuação diferente da referência pode estar certa.
Julgue se as **duas primeiras palavras já fazem sentido** e se a frase segue
coerente. A loss da validação é um sinal complementar, não uma nota de
qualidade da frase.

### Ajustar o checkpoint para responder perguntas

Este passo é separado do pré-treino. Salve as conversas em
`dataset/conversas.jsonl`, com um objeto JSON por linha:

```jsonl
{"messages":[{"role":"user","content":"O que é uma lista?"},{"role":"assistant","content":"É uma coleção ordenada de elementos."}]}
```

Use o tokenizer já salvo pelo pré-treino. As pastas abaixo são novas;
não misture checkpoints ou tokens de execuções diferentes.

```bash
python3 prepare_chat_dataset.py dataset/conversas.jsonl --existing-tokenizer tokens/pre-limpo-v1/tokenizer_v4.json --output tokens/conversas-pre-limpo-v1 &&
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python3 -m educational_numpy.train_v4 --data tokens/conversas-pre-limpo-v1 --init-from checkpoints/pre-limpo-v4/best.npz --output checkpoints/conversas-pre-limpo-v1 --loss-mode assistant --mdl-mode none --steps 300 --lr 0.0005 --eval-every 50 --save-every 50 --long-conversations skip
```

`--init-from` importa os pesos e começa com um otimizador novo, sem alterar
o checkpoint original. `--loss-mode assistant` calcula o erro nos tokens das
respostas; as perguntas continuam no contexto. Para o primeiro teste,
`--mdl-mode none` desativa a penalidade MDL e isola o ajuste de conversas. Com `--long-conversations skip`,
conversas longas demais para a janela do checkpoint são descartadas.
Confira os totais do treino: se muitas foram puladas, encurte os exemplos.

Depois que o ajuste terminar, faça uma pergunta isolada ou abra o modo
interativo pelo terminal:

```bash
python3 chat.py --model checkpoints/conversas-pre-limpo-v1/best.npz --chat 'O que é uma lista?'
python3 chat.py --model checkpoints/conversas-pre-limpo-v1/best.npz --interactive
```

O modo interativo recebe perguntas independentes, sem memória entre elas.
Teste uma pergunta que o modelo viu no treino e outra com a mesma ideia,
escrita de um jeito novo. Acertar só a primeira pode ser memorização.
Consulte também [Dados de conversas em JSONL](../README.md#5a-dados-de-conversas-em-jsonl-perguntas-e-respostas).


## 0a. Receita recomendada após os ensaios de capacidade e replay

O modelo de texto e o de conversas são duas fases, não dois tokenizadores.
Nos ensaios, variar a formulação das perguntas melhorou a tarefa limitada
de selecionar oito comandos Linux; não demonstrou conversação geral.
Ajustar só conversas reduziu muito a acurácia textual. O método de revisão
(replay) reduz essa perda, mas não garante respostas corretas.

### A. Do zero: pré-treino de 283.104 parâmetros

Execute a limpeza, divisão, tokenização e preparação da seção 0 **uma
única vez**. As dimensões abaixo são diferentes do modelo de 95.472
parâmetros: não é possível carregar os pesos do menor diretamente.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python3 -m educational_numpy.train_v4 \
  --data tokens/pre-limpo-v1 --output checkpoints/pre-283k-v1 \
  --dim 96 --layers 2 --heads 4 --hidden-dim 192 --context 64 \
  --steps 5000 --batch-size 4 --grad-accum-steps 2 --seed 42 \
  --lr 0.003 --min-lr 0.0003 --warmup-steps 100 \
  --loss-mode all --mdl-mode none --packed-document-isolation \
  --eval-every 500 --save-every 500 --keep-every 500 --patience 0
```

Se já tem um pré-treino compatível, use seu checkpoint diretamente na
fase B/C. Não retreine um tokenizer para um checkpoint existente.
Para avaliar:

```bash
python3 chat.py --model checkpoints/pre-283k-v1/best.npz --prompt 'A padaria fica' --max-new-tokens 24
python3 chat.py --model checkpoints/pre-283k-v1/best.npz --eval-data tokens/pre-limpo-v1 --packed-eval once --packed-document-isolation --eval-batches 0 --examples 8 --diagnose
```

### B. Dataset de conversas: várias perguntas para a mesma intenção

Crie `dataset/conversas-v2.jsonl`. Cada linha é uma conversa independente.
Comece com intenções claras, respostas curtas e corretas, e varie a
pergunta naturalmente (por exemplo, seis formulações para cada intenção).
A mesma palavra não deve sempre conduzir à mesma resposta: crie contrastes
como memória RAM versus espaço livre no disco. Estes são exemplos de
formato, não um corpus suficiente para treinamento:

```jsonl
{"messages":[{"role":"user","content":"Qual comando exibe a memória RAM?"},{"role":"assistant","content":"free -h"}]}
{"messages":[{"role":"user","content":"Como consulto o uso de swap?"},{"role":"assistant","content":"free -h"}]}
{"messages":[{"role":"user","content":"Como vejo o espaço livre no disco?"},{"role":"assistant","content":"df -h"}]}
{"messages":[{"role":"user","content":"Como verifico a capacidade das partições montadas?"},{"role":"assistant","content":"df -h"}]}
```

Se quiser que o modelo responda em frases explicativas, escreva respostas
completas e coerentes no campo assistant; não misture formatos contraditórios.
Reserve, **antes de treinar**, reformulações independentes para teste
externo. Não as inclua no JSONL de treino. Separe também perguntas de
assuntos não ensinados, para não confundir generalização de redação com
aprendizado de fatos inéditos. O preparador agrupa perguntas iniciais após
normalizar caixa, espaços e Unicode. Separe paráfrases manualmente por família
e origem antes de preparar o teste externo.

```bash
python3 prepare_chat_dataset.py dataset/conversas-v2.jsonl \
  --existing-tokenizer checkpoints/pre-283k-v1/tokenizer_v4.json \
  --output tokens/conversas-283k-v2 --seed 42 --keep-splits
```

Se usar seu pré-treino de 95 mil, troque o caminho do tokenizer e mantenha
a arquitetura e os IDs daquele checkpoint. Confira `manifest.json`,
`train.jsonl`, `val.jsonl`. O preparo para conversas não precisa ser
repetido se a pasta já estiver completa. Para dados editados, use uma nova
pasta. Use contexto compatível; o runner recusa conversas longas por padrão.
Inspecione os exemplos antes de decidir usar `--long-conversations skip`.

### C. Ajustar conversas sem esquecer tanto: 50/50

O módulo experimental [train_replay.py](../educational_numpy/train_replay.py)
é uma entrada separada do trainer V4. Ele mantém **100 alvos
supervisionados por atualização**: 50 tokens reais de texto do conjunto
de pré-treino e 50 tokens das respostas do assistente (EOS incluído). A
pergunta inteira permanece disponível para a atenção, sem loss nos tokens
da pergunta. Não há concatenação artificial entre documentos, nem MDL.
A proporção se refere aos alvos, não à contagem de linhas; é configurável
entre 50% e 100% de conversas.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python3 -m educational_numpy.train_replay \
  --raw tokens/pre-limpo-v1 --chat tokens/conversas-283k-v2 \
  --init-from checkpoints/pre-283k-v1/best.npz \
  --output checkpoints/chat-283k-replay50-v1 \
  --steps 500 --targets-per-step 100 --chat-percent 50 \
  --seed 42 --lr 0.0005 --min-lr 0.00005 --warmup-steps 50 \
  --eval-every 50 --save-every 50
```

Para comparar contra o ajuste puro sob o mesmo orçamento, rode exatamente
o mesmo comando mudando somente `--chat-percent 100` e
`--output checkpoints/chat-283k-puro-v1`. Para o terceiro tratamento, use
`--chat-percent 80` e outra pasta. Todos partem do mesmo pré-treino.
O runner salva `last.npz`, `step-000050.npz` etc. e `metrics.jsonl`
com validações separadas para texto e assistente, inclusive antes do ajuste.
Não seleciona best automaticamente: compare checkpoints nas duas métricas.
`--eval-batches 0` (padrão) avalia a validação inteira; pode usar um limite
positivo se o corpus for enorme, mas mantenha o limite igual na comparação.

### D. Teste os pesos nas duas tarefas

```bash
python3 chat.py --model checkpoints/chat-283k-replay50-v1/last.npz --chat 'Qual comando exibe o uso de memória?'
python3 chat.py --model checkpoints/chat-283k-replay50-v1/last.npz --interactive
python3 chat.py --model checkpoints/chat-283k-replay50-v1/last.npz --prompt 'A casa é' --max-new-tokens 24
python3 chat.py --model checkpoints/chat-283k-replay50-v1/last.npz --eval-data tokens/pre-limpo-v1 --packed-eval once --packed-document-isolation --eval-batches 0 --examples 8
python3 chat.py --model checkpoints/chat-283k-replay50-v1/last.npz --eval-data tokens/conversas-283k-v2 --eval-batches 0 --examples 0
```

Teste a pergunta original, uma paráfrase nunca vista e uma pergunta
contraste cujo detalhe mudou. Conte acertos de resposta livre (sem
correção ou busca de comandos fora do modelo). A acurácia da validação
de tokens não é acurácia de perguntas. Para texto, avalie se as primeiras
duas palavras e a frase fazem sentido; não conte só correspondência
literal com uma referência. Não execute comandos gerados automaticamente.

### E. Retomar os dois tipos de treino

Pré-treino V4: use o mesmo output e dados; `--resume --steps 8000` é o
objetivo total para adicionar 3000 passos a um checkpoint de 5000.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python3 -m educational_numpy.train_v4 \
  --data tokens/pre-limpo-v1 --output checkpoints/pre-283k-v1 \
  --resume --steps 8000 --save-every 500
```

Replay: se parou aos 300 passos, retome até 500 com os mesmos dados,
proporção, seed, alvos e taxas:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python3 -m educational_numpy.train_replay \
  --raw tokens/pre-limpo-v1 --chat tokens/conversas-283k-v2 \
  --output checkpoints/chat-283k-replay50-v1 --resume \
  --steps 500 --targets-per-step 100 --chat-percent 50 \
  --seed 42 --lr 0.0005 --min-lr 0.00005 --warmup-steps 50 \
  --eval-every 50 --save-every 50
```

Para acrescentar 300 passos após os 500, use `--steps 800`. O horizonte
original é preservado e a LR permanece no piso após ele. Se quiser outra
mistura, novos dados ou novo agendamento, inicie outra fase com
`--init-from .../last.npz` e nova pasta. Isso reinicia o AdamW; não use
`--resume` para mudar o contrato do treino, nem o resume do trainer V4
para retomar replay. Inclua sempre `tokenizer_v4.json` junto dos NPZ.

### F. Resultados dos ensaios e limitações

Com a cópia anterior do corpus e o mesmo tokenizer, 5.000 passos deram
45,30% (95.472 parâmetros), 49,59% (233.904), 50,18% (283.104) e
52,62% (787.584) de acurácia de próximo token; a geração livre continuou
fraca. Em ajustes de 95 mil, 100% conversas reduziu a acurácia textual
de 45,30% para 26,10%; 80/20 reteve 39,58% e 50/50, 42,81%.
Nenhum resolveu o chat geral. Em dois ensaios especializados com 8
intenções, variar 1 para 6 perguntas por intenção elevou o acerto em
24 perguntas novas de 5 para 14 e de 7 para 17. Fora dessas intenções:
0/4. Não é uma promessa de performance do modelo de 283 mil ou do
corpus atualizado.

A projeção seletiva de logits, o embaralhamento sem reposição e o cache
de RoPE foram ensaiados separadamente; **não são flags deste runner**.
A projeção seletiva produziu o mesmo texto em 20 gerações e cerca de 8%
menos tempo por passo no SFT na CPU de teste; não foi medida no Ryzen.
A fila sem reposição garantiu cobertura inicial mas não melhorou as
respostas gerais. Mantenha o tokenizer de 1.024 IDs para este ensaio;
mudá-lo exige novo treino. O batch 8 sem acumulação pode ser testado
separadamente no trainer V4, comparando em condições iguais com 4×2.


## 1. Prepare uma divisão que preserve o texto

Rode no diretório do repositório e use pastas de saída novas:

```bash
python split_dataset.py dataset/pre.txt --output dataset/split-completion-v1 --deduplicate
python tokenizer_v4.py train dataset/split-completion-v1/train.txt --output dataset/split-completion-v1/tokenizer_v4.json --vocab-size 1024
python prepare_dataset.py --train dataset/split-completion-v1/train.txt --val dataset/split-completion-v1/val.txt --tokenizer dataset/split-completion-v1/tokenizer_v4.json --output tokens/pretrain-completion-v1 --check-overlap
```

A normalização só decide a qual grupo cada linha pertence. Não altera a
grafia, os espaços nem os finais de linha do texto gravado. Por padrão, as
variantes ficam juntas; `--deduplicate` mantém só a primeira. O resumo de
contagem fica em `split.json`. Paráfrases e exemplos derivados de um mesmo
modelo de frase ainda podem atravessar a divisão. Quando tiver identificação
da origem, reserve fontes ou famílias de exemplos inteiras para testar.

Uma linha é um documento, com marcador de início e fim. Um corpus de frases
curtas é útil para aprender a terminar uma frase, mas não ensina, por si só, a
manter um parágrafo coerente. Acrescente exemplos de trechos coerentes, com
comprimentos e assuntos variados e origem conhecida. Não junte frases
independentes só para alongar as linhas.

## 2. Treine um controle curto sem MDL

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m educational_numpy.train_v4 \
  --data tokens/pretrain-completion-v1 --output checkpoints/continuacao-controle \
  --dim 48 --layers 2 --heads 4 --hidden-dim 96 --context 64 \
  --steps 1500 --batch-size 4 --grad-accum-steps 2 \
  --lr 0.003 --min-lr 0.0003 --warmup-steps 100 --mdl-mode none \
  --eval-every 250 --eval-batches 32 --patience 0 \
  --save-every 250 --keep-every 500
```

Esse modelo é um controle barato, não uma arquitetura definitiva. Para
comparar opções, mantenha os mesmos dados, tokenizer, seed, arquitetura e
número de passos. Mude um fator por execução. O peso do fim de linha
(`--packed-eos-weight`) é experimental, exclusivo do pré-treino packed, e
continua em 1 por padrão. Dar menos peso ao EOS pode aumentar repetições, não
melhorar conteúdo. A validação continua medindo o EOS com peso normal.

`--resume` conserva a configuração, dados, tokenizer e critério de validação
originais. Use outra pasta para um experimento novo. `--init-from` permite
reaproveitar pesos se arquitetura e IDs do tokenizer forem idênticos, mas
reinicia o otimizador. Retreinar o tokenizer pode mudar o significado dos
IDs: nesse caso, não importe pesos antigos.

## 3. Avalie a continuação, não só a loss

```bash
python chat.py --model checkpoints/continuacao-controle/best.npz \
  --eval-data tokens/pretrain-completion-v1 --packed-eval once \
  --eval-batches 0 --examples 8 --max-new-tokens 24 --diagnose

python chat.py --model checkpoints/continuacao-controle/best.npz \
  --prompt "Quando cheguei em casa, encontrei" --max-new-tokens 24 --diagnose
```

A primeira saída mostra prefixo, trecho de referência e continuação gerada.
Há várias respostas corretas para o mesmo prefixo; leia a coerência,
pontuação, repetição e se o modelo para cedo. `--diagnose` informa limite de
tokens ou EOS, repetição de trigramas e bytes incompletos descartados. Não
muda as escolhas da geração.

O modo experimental `--packed-document-isolation` (V3/V4) corta a atenção
entre documentos e exclui o alvo artificial EOS → BOS do treino e da
validação. O EOS verdadeiro ainda é supervisionado; quebras de linha dentro
do campo JSONL `text` não cortam o contexto. O padrão continua desativado.
Não mude o modo ao retomar um checkpoint: compare duas novas execuções
a partir dos mesmos pesos com `--init-from` (veja o
[guia do teste de isolamento](TESTE_ISOLAMENTO.md)).

Em novos treinos, a validação packed usa o protocolo `once` por padrão.
Com `--eval-batches 0`, cada alvo é pontuado uma vez; uma parte da janela
anterior fornece contexto sem entrar de novo na média. Um limite positivo
mede um subconjunto fixo. Compare apenas métricas do mesmo protocolo. Para
comparar checkpoints antigos, reavalie todos sobre a mesma validação que não
tenha sido vista por nenhum deles. Uma divisão nova **do mesmo arquivo** não
prova que o checkpoint anterior nunca viu aquelas frases.

## 4. Pré-treinar com parágrafos reais (JSONL)

O TXT continua adequado para frases independentes. Para manter parágrafos
inteiros, crie `dataset/paragrafos.jsonl`: uma linha JSON por documento ou
trecho coerente. Um `\n` no campo `text` é uma quebra de linha **dentro**
do mesmo documento, não o fim do exemplo.

```jsonl
{"source_id":"caderno-01","text":"De manhã, Júlia separou as sementes.\nDepois, marcou os canteiros com pequenas estacas."}
{"source_id":"caderno-01","text":"À tarde, ela voltou com o regador. A terra já estava seca na superfície."}
{"text":"No caminho de volta, o mecânico ouviu um ruído diferente. Ele parou para conferir o pneu dianteiro."}
```

O ID é opcional e não vira token. Use o mesmo `source_id` para trechos da mesma
origem (por exemplo, o mesmo artigo). Se cada registro já é independente, omita
a chave. Não reaproveite o mesmo ID para todos os textos só porque estão no
mesmo arquivo. Separe as fontes antes de treinar o tokenizador, e não una
frases aleatórias para fingir que são um parágrafo.

```bash
python split_dataset.py dataset/paragrafos.jsonl --input-format jsonl \
  --output dataset/split-paragrafos --deduplicate

# Para comparar com seu checkpoint existente: reutilize o tokenizer dele.
python prepare_dataset.py --input-format jsonl \
  --train dataset/split-paragrafos/train.jsonl --val dataset/split-paragrafos/val.jsonl \
  --tokenizer checkpoints/continuacao-controle/tokenizer_v4.json --output tokens/paragrafos
```

Se a ideia é **começar do zero** sem reutilizar um checkpoint, use
`python tokenizer_v4.py train dataset/split-paragrafos/train.jsonl --input-format jsonl --output dataset/split-paragrafos/tokenizer_v4.json --vocab-size 1024`
e passe esse tokenizer à preparação. Não misture IDs de tokenizadores diferentes.

O trainer recebe `--data tokens/paragrafos` normalmente. Para comparar uma
continuação do checkpoint antigo com dois tipos de dados, rode o mesmo comando
duas vezes: uma com `--data tokens/pretrain-completion-v1` e outra com
`--data tokens/paragrafos`. Use duas pastas de saída novas, o mesmo
`--init-from checkpoints/continuacao-controle/last.npz`, a mesma seed, as
mesmas dimensões (herdadas do checkpoint), o mesmo contexto, batch e número
de passos. `--init-from` reinicia o otimizador em ambos os lados; não é
`--resume`. Se é importante manter a proporção entre frases e parágrafos,
monte essa mistura no conjunto de entrada, mantendo cada exemplo coerente
e mantendo a validação separada por origem.

## 5. Comparar duas versões nos mesmos prefixos

Use um conjunto de avaliação com textos inéditos para **ambos** os modelos.
Uma divisão nova de textos que um dos modelos já viu não é uma avaliação
independente. O ideal é não usar aqui as fontes que escolheram o
`best.npz` de nenhum lado. Prepare um conjunto separado com o mesmo
tokenizer; no exemplo abaixo, ele está em `tokens/teste-comum`.

```bash
mkdir -p reports
python benchmark_completion.py --eval-data tokens/teste-comum \
  --model checkpoints/continuacao-controle/best.npz \
  --model checkpoints/continuacao-paragrafos/best.npz \
  --examples 30 --seed 42 --max-new-tokens 32 \
  --output reports/continuacao-ab.json
```

Cada prefixo entra pela mesma tokenização de `chat.py --prompt`. Compare
os textos lado a lado. As saídas são rotuladas A/B; abra
`reports/continuacao-ab.key.json` só depois de julgar os textos. Se a
validação tiver menos de 30 prefixos distintos, o relatório usa os disponíveis. “EOS cedo”, repetição e limite de tokens são sinais
mecânicos, não notas de gramática. Não marque uma resposta como errada só
porque escolheu palavras diferentes da referência. O relatório contém
trechos da validação e deve ficar no seu computador se o corpus for privado.
