#!/usr/bin/env bash
set -euo pipefail

# Pipeline recomendado para AMD Ryzen 5 4600G (6 cores / 12 threads Zen 2, 16 GB RAM).
# Fixar 6 threads físicas evita contenção de cache L3 / SMT nas matmuls BLAS.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-6}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-6}"

INPUT="${1:-dataset/pre-limpo.txt}"
SPLIT_DIR="${SPLIT_DIR:-dataset/split-v1}"
TOK_PATH="${TOK_PATH:-$SPLIT_DIR/tokenizer_v4.json}"
TOKENS_DIR="${TOKENS_DIR:-tokens/ptbr-v1}"
OUT_DIR="${OUT_DIR:-checkpoints/ptbr-ryzen4600g}"
VOCAB_SIZE="${VOCAB_SIZE:-4096}"
STEPS="${STEPS:-2000}"
BACKEND="${BACKEND:-numpy}"
if [[ "$BACKEND" != numpy && "$BACKEND" != torch ]]; then
  echo "BACKEND deve ser numpy ou torch" >&2
  exit 2
fi

if [[ ! -f "$SPLIT_DIR/train.txt" || ! -f "$SPLIT_DIR/val.txt" ]]; then
  echo "[1/4] Dividindo corpus: $INPUT -> $SPLIT_DIR"
  python3 split_dataset.py "$INPUT" --output "$SPLIT_DIR" --val-fraction 0.10 --seed 42
fi

if [[ ! -f "$TOK_PATH" ]]; then
  echo "[2/4] Treinando tokenizer V4 (vocab=$VOCAB_SIZE)"
  python3 tokenizer_v4.py train "$SPLIT_DIR/train.txt" \
    --vocab-size "$VOCAB_SIZE" --min-freq 2 --max-words 4 \
    --output "$TOK_PATH"
fi

if [[ ! -f "$TOKENS_DIR/manifest.json" ]]; then
  echo "[3/4] Gerando binários de tokens -> $TOKENS_DIR"
  python3 prepare_dataset.py \
    --train "$SPLIT_DIR/train.txt" \
    --val "$SPLIT_DIR/val.txt" \
    --tokenizer "$TOK_PATH" \
    --output "$TOKENS_DIR" --check-overlap
fi

echo "[4/4] Iniciando treino em CPU (Ryzen 5 4600G, $OMP_NUM_THREADS threads) -> $OUT_DIR"
if [[ "$BACKEND" == torch ]]; then
  python3 train.py \
    --data "$TOKENS_DIR" \
    --out "$OUT_DIR" \
    --steps "$STEPS" --decay-steps "$STEPS" \
    --dim 128 --layers 4 --heads 4 --hidden-dim 384 --context 128 \
    --batch-size 8 --grad-accum 2 --dropout 0.1 \
    --packed-document-isolation --packed-eval once --packed-eos-weight 0.5 \
    --lr 6e-4 --warmup 100 --eval-every 100 --eval-batches 32 \
    --patience 8 --save-every 100 --generate-every 250 \
    --device cpu --threads "$OMP_NUM_THREADS"
else
  python3 -m educational_numpy.train_v4 \
    --data "$TOKENS_DIR" \
    --output "$OUT_DIR" \
    --steps "$STEPS" --schedule-steps "$STEPS" \
    --dim 64 --layers 3 --heads 4 --hidden-dim 192 --context 64 \
    --batch-size 4 --grad-accum-steps 2 --dropout 0.1 \
    --packed-document-isolation --packed-eval once --packed-eos-weight 0.5 --mdl-mode none \
    --lr 3e-3 --warmup-steps 100 --eval-every 100 --eval-batches 32 \
    --patience 8 --save-every 100 --generate-every 250
fi
