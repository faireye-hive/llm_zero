# Roteiro de treino NumPy V4 no Ryzen 5 4600G

## 1. Preparar o dataset (uma vez)

Use um corpus local, como `dataset/pre-limpo.txt`, separado do código no Git.

```bash
python3 split_dataset.py dataset/pre-limpo.txt --output dataset/split-pre-novo --val-fraction 0.10 --seed 42
python3 tokenizer_v4.py train dataset/split-pre-novo/train.txt --vocab-size 1024 --min-freq 2 --max-words 5 --output dataset/split-pre-novo/tokenizer_v4.json
python3 prepare_dataset.py --train dataset/split-pre-novo/train.txt --val dataset/split-pre-novo/val.txt --tokenizer dataset/split-pre-novo/tokenizer_v4.json --output tokens/pre-limpo-v1 --check-overlap
```

## 2. Treinar do zero

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python3 -m educational_numpy.train_v4 --data tokens/pre-limpo-v1 --output checkpoints/pre-limpo-v4 --steps 5000 --schedule-steps 5000 --dim 48 --layers 2 --heads 4 --hidden-dim 96 --context 64 --batch-size 4 --grad-accum-steps 2 --lr 0.003 --min-lr 0.0003 --warmup-steps 100 --loss-mode all --mdl-mode none --packed-document-isolation --packed-eos-weight 0.5 --packed-eval once --eval-every 500 --eval-batches 64 --patience 6 --save-every 500
```

## 3. Retomar depois de parar

O trainer restaura arquitetura, configuração, scheduler e estado do otimizador.
O horizonte original do scheduler é preservado; o LR permanece no mínimo ao
estender o treino além dele.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python3 -m educational_numpy.train_v4 --data tokens/pre-limpo-v1 --output checkpoints/pre-limpo-v4 --steps 10000 --resume
```

## 4. Ver a curva de loss e velocidade

```bash
python3 scripts/plot_metrics.py checkpoints/pre-limpo-v4/metrics.jsonl
```

## 5. Testar a geração de texto

```bash
python3 chat.py --model checkpoints/pre-limpo-v4 --prompt "O dia está" --max-new-tokens 40
```

A quantidade ideal de threads depende da sua máquina e deve ser medida:
compare 1, 2, 4 e 6 threads com os mesmos parâmetros, corpus e seed.
