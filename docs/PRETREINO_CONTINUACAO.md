# Pré-treino para completar texto em português

Use **`chat.py --prompt`** para um modelo de pré-treino. `--chat` coloca tokens
de usuário e assistente, que só fazem sentido depois de treino conversacional.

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
