#!/usr/bin/env bash
set -euo pipefail

# Pipeline recomendado para AMD Ryzen 5 4600G (6 cores / 12 threads Zen 2, 16 GB RAM).
# Fixar 6 threads físicas evita contenção de cache L3 / SMT nas matmuls BLAS.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-6}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-6}"

INPUT="${1:-dataset/pre-limpo.txt}"
if [[ -n "${RUN_ID:-}" && ! "$RUN_ID" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
  echo "Use letras, números, ponto, hífen ou sublinhado em RUN_ID" >&2
  exit 2
fi
SPLIT_DIR="${SPLIT_DIR:-dataset/split-${RUN_ID:-v1}}"
TOK_PATH="${TOK_PATH:-$SPLIT_DIR/tokenizer_v4.json}"
TOKENS_DIR="${TOKENS_DIR:-tokens/ptbr-${RUN_ID:-v1}}"
OUT_DIR="${OUT_DIR:-checkpoints/ptbr-ryzen4600g${RUN_ID:+-$RUN_ID}}"
VOCAB_SIZE="${VOCAB_SIZE:-4096}"
STEPS="${STEPS:-2000}"
BACKEND="${BACKEND:-numpy}"
if [[ "$BACKEND" != numpy && "$BACKEND" != torch ]]; then
  echo "BACKEND deve ser numpy ou torch" >&2
  exit 2
fi

python3 -m scripts.prepare_ryzen "$INPUT" "$SPLIT_DIR" "$TOK_PATH" "$TOKENS_DIR" "$VOCAB_SIZE"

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
