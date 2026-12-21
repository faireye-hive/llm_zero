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

Em novos treinos, a validação packed usa o protocolo `once` por padrão.
Com `--eval-batches 0`, cada alvo é pontuado uma vez; uma parte da janela
anterior fornece contexto sem entrar de novo na média. Um limite positivo
mede um subconjunto fixo. Compare apenas métricas do mesmo protocolo. Para
comparar checkpoints antigos, reavalie todos sobre a mesma validação que não
tenha sido vista por nenhum deles. Uma divisão nova **do mesmo arquivo** não
prova que o checkpoint anterior nunca viu aquelas frases.
