#!/usr/bin/env bash
# Execute na raiz do projeto. O treino cria uma pasta nova ou retoma explicitamente.
set -euo pipefail
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
data="${1:-tokens/pretrain-v1}"
output="${2:-checkpoints/pretrain-v5}"
steps="${STEPS:-5000}"
if [[ ! "$steps" =~ ^[1-9][0-9]*$ || $# -gt 3 ]]; then
  echo "Informe STEPS positivo e até três argumentos" >&2
  exit 2
fi
if [[ "${3:-}" == "--resume" ]]; then
  exec python3 -m educational_numpy.train_v5 --data "$data" --output "$output" \
    --steps "$steps" --resume --save-every 200 --keep-every 1000
fi
if [[ $# -gt 2 ]]; then
  echo "Uso: bash scripts/run_v5.sh [dados] [saída] [--resume]" >&2
  exit 2
fi
interval=$((steps < 200 ? steps : 200))
curriculum=$((steps < 1000 ? steps : 1000))
options=()
if (( curriculum >= 2 )); then
  options=(--curriculum-start 16 --curriculum-steps "$curriculum")
fi
exec python3 -m educational_numpy.train_v5 --data "$data" --output "$output" \
    --steps "$steps" --schedule-steps "$steps" --dim 48 --layers 2 --heads 4 \
    --hidden-dim 96 --context 64 --repeats 2 --residual-scale 0.70710678 \
    --batch-size 4 --grad-accum-steps 2 --dropout 0.1 \
    --lr 0.003 --min-lr 0.0003 --lr-schedule cosine \
    "${options[@]}" \
    --loss-mode all --mdl-mode none --packed-document-isolation \
    --eval-every "$interval" --eval-batches 0 --save-every 200 --keep-every 1000 \
    --monitor-every 200 --generate-every 500
